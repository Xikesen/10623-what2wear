"""Outfit prior: a generative model of FashionCLIP image embeddings, one per outfit slot.

Given a request and the planned slots (optionally with the planner's short
description of each slot), it generates the image embedding of every item of
the outfit *jointly*, so the generated items can attend to each other. It is
the "prior" of DALL-E 2 / unCLIP, moved to FashionCLIP space and to sets of items:
text embedding -> image embedding, then the image embedding is used to retrieve
real catalog items (cosine to the item image embeddings, Catalog.rank).

Why: the pipeline so far retrieves image embeddings with a *text* query (the slot
description). Text and image embeddings of CLIP models sit in different regions
(the modality gap), and a short description says nothing about the rest of the
outfit. The prior is trained to land on the image embedding of the item a real
outfit used for that request, conditioned on the other slots.

Two objectives (the second is the ablation):
  flow     conditional flow matching / rectified flow (stochastic: several samples
           per plan give different outfits); Euler sampling, optional classifier-free
           guidance on the request.
  regress  same network, deterministic, predicts the embedding directly (cosine loss);
           this is what a non-generative mapping would do.

Inputs per example (S = number of planned slots, <= 11):
  req        [B, 512]     FashionCLIP text embedding of the request (normalised)
  desc       [B, S, 512]  text embedding of each slot description (any value where has_desc = False)
  has_desc   [B, S]       False = no description (oracle slots, --desc request, dropout)
  slot_ids   [B, S]       index into SLOTS
  pad        [B, S]       True = padding slot
"""
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

SLOTS = ['all-body', 'tops', 'bottoms', 'outerwear', 'shoes', 'bags',
         'hats', 'scarves', 'sunglasses', 'jewellery', 'accessories']
SLOT_ID = {s: i for i, s in enumerate(SLOTS)}
EMB_DIM = 512


@dataclass
class PriorConfig:
    objective: str = 'flow'        # flow | regress
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    dropout: float = 0.1
    sigma: float = 1.0             # noise std relative to a unit vector's per-dim std (1/sqrt(512))


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


class OutfitPrior(nn.Module):
    def __init__(self, cfg: PriorConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.in_x = nn.Linear(EMB_DIM, d)
        self.in_desc = nn.Linear(EMB_DIM, d)
        self.in_req = nn.Linear(EMB_DIM, d)
        self.slot_emb = nn.Embedding(len(SLOTS), d)
        self.no_desc = nn.Parameter(torch.zeros(d))
        self.null_req = nn.Parameter(torch.zeros(EMB_DIM))      # classifier-free guidance
        self.req_type = nn.Parameter(torch.zeros(d))
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, 4 * d, cfg.dropout, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, EMB_DIM))
        nn.init.normal_(self.null_req, std=0.02)
        nn.init.normal_(self.req_type, std=0.02)

    @property
    def noise_std(self):
        return self.cfg.sigma / math.sqrt(EMB_DIM)

    def forward(self, x_t, t, req, desc, has_desc, slot_ids, pad):
        B, S, _ = x_t.shape
        te = self.time(timestep_embedding(t, self.cfg.d_model))                     # [B, d]
        h_req = (self.in_req(req) + te + self.req_type).unsqueeze(1)                 # [B, 1, d]
        dsc = torch.where(has_desc.unsqueeze(-1), self.in_desc(desc), self.no_desc.view(1, 1, -1))
        h = self.in_x(x_t) + dsc + self.slot_emb(slot_ids.clamp(min=0)) + te.unsqueeze(1)
        seq = torch.cat([h_req, h], dim=1)
        mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], dim=1)
        return self.out(self.enc(seq, src_key_padding_mask=mask)[:, 1:])

    # ------------------------------------------------------------------ training
    def loss(self, x1, req, desc, has_desc, slot_ids, pad):
        """x1: [B, S, 512] target image embeddings (normalised). Returns scalar loss."""
        valid = (~pad).float()
        if self.cfg.objective == 'regress':
            zeros = torch.zeros_like(x1)
            t = torch.zeros(x1.shape[0], device=x1.device)
            pred = F.normalize(self(zeros, t, req, desc, has_desc, slot_ids, pad), dim=-1)
            per = 1.0 - (pred * x1).sum(-1)
        else:
            x0 = torch.randn_like(x1) * self.noise_std
            t = torch.rand(x1.shape[0], device=x1.device)
            xt = (1 - t.view(-1, 1, 1)) * x0 + t.view(-1, 1, 1) * x1
            v = self(xt, t, req, desc, has_desc, slot_ids, pad)
            per = ((v - (x1 - x0)) ** 2).sum(-1)                  # sum over dims: O(1) per slot
        return (per * valid).sum() / valid.sum().clamp(min=1)

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, req, desc, has_desc, slot_ids, pad, n_steps: int = 25, guidance: float = 1.0,
               generator: Optional[torch.Generator] = None, temperature: float = 1.0):
        """Returns [B, S, 512] normalised generated image embeddings.
        temperature scales the initial noise (< 1: samples closer to the conditional mean, less diverse)."""
        B, S = slot_ids.shape
        shape = (B, S, EMB_DIM)
        if self.cfg.objective == 'regress':
            t = torch.zeros(B, device=req.device)
            return F.normalize(self(torch.zeros(shape, device=req.device), t, req, desc, has_desc, slot_ids, pad), dim=-1)
        x = torch.randn(shape, device=req.device, generator=generator) * self.noise_std * temperature
        null = self.null_req.view(1, -1).expand(B, -1)
        for i in range(n_steps):
            t = torch.full((B,), i / n_steps, device=req.device)
            v = self(x, t, req, desc, has_desc, slot_ids, pad)
            if guidance != 1.0:
                vu = self(x, t, null, desc, has_desc, slot_ids, pad)
                v = vu + guidance * (v - vu)
            x = x + v / n_steps
        return F.normalize(x, dim=-1)


# ---------------------------------------------------------------------- I/O
def save_prior(model: OutfitPrior, path, **extra):
    torch.save({'config': asdict(model.cfg), 'model': model.state_dict(), **extra}, path)


def load_prior(path, device='cpu') -> OutfitPrior:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = OutfitPrior(PriorConfig(**ck['config']))
    model.load_state_dict(ck['model'])
    return model.to(device).eval()


# ---------------------------------------------------------------------- pipeline helper
@torch.no_grad()
def generate_plan_queries(prior: OutfitPrior, req: torch.Tensor, plans: List[Dict[str, Optional[torch.Tensor]]],
                          n_samples: int = 1, n_steps: int = 25, guidance: float = 1.0,
                          seed: int = 0, temperature: float = 1.0) -> List[List[Dict[str, torch.Tensor]]]:
    """For one request: plans = [{slot: description embedding or None}], slots outside SLOTS are dropped.
    Returns, per plan, n_samples dicts {slot: generated image embedding [512]}."""
    device = req.device
    kept = [[s for s in p if s in SLOT_ID] for p in plans]
    S = max([len(k) for k in kept] + [1])
    rows = [(pi, si) for pi in range(len(plans)) for si in range(n_samples)]
    B = len(rows)
    slot_ids = torch.zeros(B, S, dtype=torch.long, device=device)
    pad = torch.ones(B, S, dtype=torch.bool, device=device)
    has = torch.zeros(B, S, dtype=torch.bool, device=device)
    desc = torch.zeros(B, S, EMB_DIM, device=device)
    for b, (pi, _) in enumerate(rows):
        for j, s in enumerate(kept[pi]):
            slot_ids[b, j] = SLOT_ID[s]
            pad[b, j] = False
            d = plans[pi][s]
            if d is not None:
                desc[b, j] = d
                has[b, j] = True
    g = torch.Generator(device=device).manual_seed(int(seed))
    x = prior.sample(req.view(1, -1).expand(B, -1), desc, has, slot_ids, pad, n_steps, guidance, g, temperature)
    out = [[None] * n_samples for _ in plans]
    for b, (pi, si) in enumerate(rows):
        out[pi][si] = {s: x[b, j] for j, s in enumerate(kept[pi])}
    return out
