"""Shared helpers for the text-conditioned selector, B3 and the rerank evaluation.

All item embeddings are stacked once into a single tensor (ItemTable) so that
outfits can be passed around as rows of indices; scoring then runs entirely on
the GPU without building FashionItem objects.
"""
import json
import re
from collections import defaultdict
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..data.datasets import polyvore

GENERIC_TITLE = re.compile(
    r'^(untitled|set|outfit|look|polyvore|style|fashion|my style|no title)?\s*#?\s*\d*$', re.I)

# Order in which slots are filled by beam search (core garments first).
SLOT_ORDER = ['all-body', 'tops', 'bottoms', 'outerwear', 'shoes', 'bags',
              'hats', 'scarves', 'sunglasses', 'jewellery', 'accessories']
SMALL_SLOTS = {'hats', 'scarves', 'sunglasses', 'jewellery', 'accessories'}


# ---------------------------------------------------------------- titles / outfits
def get_title(entry) -> str:
    if isinstance(entry, dict):
        return (entry.get('title') or entry.get('url_name') or '').strip()
    return str(entry or '').strip()


def usable(title: str) -> bool:
    t = title.strip()
    return len(t) >= 3 and not GENERIC_TITLE.match(t) and re.search(r'[a-zA-Z]{3,}', t) is not None


def is_valid(slots) -> bool:
    s = set(slots)
    if len(s) != len(slots):
        return False
    core = ({'tops', 'bottoms'} <= s) or ('all-body' in s)
    return core and 'shoes' in s


def load_titles(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def slot_sort_key(cat: str):
    return SLOT_ORDER.index(cat) if cat in SLOT_ORDER else len(SLOT_ORDER)


# ---------------------------------------------------------------- item table
class ItemTable:
    """Every precomputed item embedding (1024-d: 512 image + 512 name) in one tensor."""

    def __init__(self, emb_dict, device):
        keys = list(dict.keys(emb_dict))           # already normalised by polyvore.emb_key
        arr = np.stack(list(dict.values(emb_dict))).astype(np.float32)
        self.keys = keys
        self.row = {k: i for i, k in enumerate(keys)}
        self.emb = torch.from_numpy(arr).to(device)  # [N, 1024]
        self.img = F.normalize(self.emb[:, :512], dim=-1)  # image half, for retrieval / CLIP score

        cats = item_categories()
        names = sorted({c for c in cats.values()})
        self.cat_names = names
        cat_id = {c: i for i, c in enumerate(names)}
        self.cat = np.array([cat_id.get(cats.get(k), -1) for k in keys], dtype=np.int64)

    def idx(self, item_id) -> int:
        return self.row.get(polyvore.emb_key(item_id), -1)

    def item_id(self, row: int):
        k = self.keys[row]
        return int(k) if k.isdigit() else k

    def cat_name(self, row: int) -> str:
        c = self.cat[row]
        return self.cat_names[c] if c >= 0 else ''


def item_categories() -> dict:
    md = polyvore.metadata_noimg
    return {polyvore.emb_key(i): c for i, c in zip(md['item_id'], md['category'])}


def load_outfits(split: str, polyvore_type: str, table: ItemTable):
    """[(set_id, np.array of table rows)] for one split; items without an embedding are dropped."""
    from datasets import load_dataset
    ds = load_dataset('owj0421/polyvore-outfits', f'{polyvore_type}_default',
                      split=polyvore._hf_split(split))
    out = []
    for set_id, items in zip(ds['set_id'], ds['items']):
        rows = [table.idx(it['item_id']) for it in items]
        rows = np.array([r for r in rows if r >= 0], dtype=np.int64)
        if len(rows):
            out.append((set_id, rows))
    return out


# ---------------------------------------------------------------- text
@torch.no_grad()
def encode_texts(texts: List[str], clip_name: str, device, batch_size: int = 512) -> torch.Tensor:
    """L2-normalised FashionCLIP text embeddings [len(texts), 512] (on device)."""
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(clip_name)
    model = CLIPTextModelWithProjection.from_pretrained(clip_name).to(device).eval()
    out = []
    for s in range(0, len(texts), batch_size):
        inp = tok(texts[s:s + batch_size], padding=True, truncation=True, max_length=77,
                  return_tensors='pt').to(device)
        out.append(F.normalize(model(**inp).text_embeds.float(), dim=-1))
    del model
    return torch.cat(out) if out else torch.empty(0, 512, device=device)


# ---------------------------------------------------------------- scoring
def pad_rows(list_of_rows, max_items: int = 16) -> torch.Tensor:
    """List of row arrays -> LongTensor [B, L] padded with -1."""
    L = min(max_items, max(len(r) for r in list_of_rows))
    out = np.full((len(list_of_rows), L), -1, dtype=np.int64)
    for i, r in enumerate(list_of_rows):
        r = r[:L]
        out[i, :len(r)] = r
    return torch.from_numpy(out)


def _score_chunk(model, table_emb, idx, req):
    device = table_emb.device
    idx = idx.to(device)
    mask = idx < 0                                             # True = padding
    embs = table_emb[idx.clamp(min=0)]                         # [B, L, D]
    embs = torch.where(mask.unsqueeze(-1), model.pad_emb.view(1, 1, -1), embs)
    B = idx.shape[0]
    task = torch.cat([model.task_emb, model.predict_emb]).view(1, 1, -1).expand(B, 1, -1)
    toks = [task]
    masks = [torch.zeros(B, 1, dtype=torch.bool, device=device)]
    if req is not None:
        toks.append(model.request_token(req.to(device)).unsqueeze(1))
        masks.append(torch.zeros(B, 1, dtype=torch.bool, device=device))
    x = torch.cat(toks + [embs], dim=1)
    m = torch.cat(masks + [mask], dim=1)
    h = model._style_enc_forward(x, src_key_padding_mask=m)
    return model.predict_ffn(h[:, 0, :]).squeeze(-1)


def score_sets(model, table_emb, idx, req: Optional[torch.Tensor] = None, chunk: int = 4096):
    """Score outfits given as rows of table indices.

    model : OutfitCLIPTransformer (CP model, req must be None) or
            TextCondOutfitTransformer (req = [B, 512] request embeddings)
    idx   : LongTensor [B, L], -1 = padding
    Same computation as OutfitTransformer.predict_score with precomputed embeddings,
    plus the request token when req is given. Returns [B] scores in (0, 1).
    """
    out = []
    for s in range(0, idx.shape[0], chunk):
        out.append(_score_chunk(model, table_emb, idx[s:s + chunk],
                                None if req is None else req[s:s + chunk]))
    return torch.cat(out) if out else torch.empty(0, device=table_emb.device)


@torch.no_grad()
def score_embedding_lists(model, outfits: List[List[np.ndarray]], request_emb=None):
    """Convenience API for the full pipeline: outfits as lists of 1024-d item
    embeddings, request_emb a single 512-d normalised text embedding (or None)."""
    device = model.pad_emb.device
    flat = [e for o in outfits for e in o]
    table = torch.tensor(np.stack(flat), dtype=torch.float32, device=device)
    rows, s = [], 0
    for o in outfits:
        rows.append(np.arange(s, s + len(o)))
        s += len(o)
    idx = pad_rows(rows, max_items=64)
    req = None
    if request_emb is not None:
        q = torch.as_tensor(np.asarray(request_emb), dtype=torch.float32, device=device).view(1, -1)
        req = F.normalize(q, dim=-1).expand(len(outfits), -1)
    return score_sets(model, table, idx, req).cpu().numpy()


def binary_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    if len(np.unique(labels)) < 2:
        return float('nan')
    return float(roc_auc_score(labels, scores))
