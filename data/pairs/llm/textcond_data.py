"""Training data for the text-conditioned OutfitTransformer, built from the LLM request -> outfit pairs.

Each example is (request embedding q, outfit item embeddings, label):
  positive              : the request with its own outfit                                  label 1
  compatibility negative: the request with its outfit after 1-2 same-slot items are swapped label 0
  relevance negative    : the request with ANOTHER outfit whose request is not similar      label 0

Usage
-----
1) Encode the requests once (FashionCLIP text encoder, needs a GPU for speed):

    python textcond_data.py encode --pairs data/pairs/llm/pairs_llm_train.jsonl.gz --out req_train.pt
    python textcond_data.py encode --pairs data/pairs/llm/pairs_llm_valid.jsonl.gz --out req_valid.pt

2) In the training script:

    from textcond_data import load_pairs, ItemEmbeddings, TextCondOutfitDataset, collate
    pairs = load_pairs("data/pairs/llm/pairs_llm_train.jsonl.gz")
    items = ItemEmbeddings("<polyvore_dir>/precomputed_clip_embeddings")
    q = torch.load("req_train.pt")
    ds = TextCondOutfitDataset(pairs, items, q)
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True, collate_fn=collate)
    for b in dl:
        b["q"]       # (B, 512)   FashionCLIP text embedding of the request -> W -> request token
        b["items"]   # (B, L, 1024) item embeddings (FashionCLIP image 512 + text 512), zero-padded
        b["mask"]    # (B, L) True where padded (same convention as OutfitTransformer's src_key_padding_mask)
        b["label"]   # (B,) 1.0 / 0.0
        b["kind"]    # list: "pos" / "compat" / "relevance"

Notes
-----
- Pair item ids are strings; the precomputed embedding pickles store ints. ItemEmbeddings handles both.
- Swap candidates come only from items in the given pairs (train outfits), never from test outfits.
- Negatives are re-drawn every time an index is read, so each epoch sees fresh negatives.
"""
import argparse
import gzip
import json
import os
import pickle
import random

import numpy as np
import torch
from torch.utils.data import Dataset

TEXT_MODEL = "patrickjohncyh/fashion-clip"


def load_pairs(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


class ItemEmbeddings:
    """Precomputed 1024-d item embeddings (polyvore_*.pkl from 1_generate_clip_embeddings), indexed by item id."""

    def __init__(self, emb_dir):
        files = sorted(f for f in os.listdir(emb_dir) if f.endswith(".pkl"))
        ids, embs = [], []
        for fn in files:
            with open(os.path.join(emb_dir, fn), "rb") as f:
                d = pickle.load(f)
            ids += [str(i) for i in d["ids"]]
            embs.append(np.asarray(d["embeddings"], dtype=np.float32))
        self.E = torch.from_numpy(np.concatenate(embs))
        self.row = {i: k for k, i in enumerate(ids)}

    def __call__(self, item_ids):
        return self.E[[self.row[str(i)] for i in item_ids]]


@torch.no_grad()
def encode_requests(texts, device="cuda", batch_size=512):
    """FashionCLIP text features, L2-normalised: (N, 512)."""
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(TEXT_MODEL).to(device).eval()
    proc = CLIPProcessor.from_pretrained(TEXT_MODEL)
    out = []
    for i in range(0, len(texts), batch_size):
        t = proc(text=texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                 max_length=77).to(device)
        out.append(torch.nn.functional.normalize(model.get_text_features(**t), dim=-1).cpu())
    return torch.cat(out)


class TextCondOutfitDataset(Dataset):
    """Mixes positives, compatibility negatives and relevance negatives.

    p_pos, p_compat: shares of positives and compatibility negatives; the rest are relevance negatives.
    max_sim: a relevance negative's own request must have cosine < max_sim to this request, so vague requests
             ("something cute") are less often paired with another outfit that would also answer them.
    These defaults are starting points, not tuned values.
    """

    def __init__(self, pairs, items, q, p_pos=0.5, p_compat=0.25, max_sim=0.75, seed=0):
        assert len(pairs) == len(q), "request embeddings must be in the same order as the pairs"
        self.pairs, self.items, self.q = pairs, items, q
        self.p_pos, self.p_compat, self.max_sim = p_pos, p_compat, max_sim
        self.rng = random.Random(seed)
        pool = {}
        for p in pairs:
            for slot, item_id in p["items"].items():
                pool.setdefault(slot, set()).add(item_id)
        self.slot_pool = {s: sorted(v) for s, v in pool.items()}

    def __len__(self):
        return len(self.pairs)

    def compat_negative(self, items):
        items = dict(items)
        for slot in self.rng.sample(list(items), min(len(items), self.rng.choice([1, 2]))):
            choices = self.slot_pool[slot]
            new = self.rng.choice(choices)
            while new == items[slot] and len(choices) > 1:
                new = self.rng.choice(choices)
            items[slot] = new
        return items

    def relevance_negative(self, k, tries=20):
        j = k
        for _ in range(tries):
            j = self.rng.randrange(len(self.pairs))
            if self.pairs[j]["set_id"] != self.pairs[k]["set_id"] and float(self.q[k] @ self.q[j]) < self.max_sim:
                break
        return self.pairs[j]["items"]

    def __getitem__(self, k):
        p = self.pairs[k]
        r = self.rng.random()
        if r < self.p_pos:
            items, label, kind = p["items"], 1.0, "pos"
        elif r < self.p_pos + self.p_compat:
            items, label, kind = self.compat_negative(p["items"]), 0.0, "compat"
        else:
            items, label, kind = self.relevance_negative(k), 0.0, "relevance"
        return {"q": self.q[k], "items": self.items(items.values()), "label": label, "kind": kind,
                "request": p["request"], "set_id": p["set_id"]}


def collate(batch):
    L = max(b["items"].shape[0] for b in batch)
    D = batch[0]["items"].shape[1]
    items = torch.zeros(len(batch), L, D)
    mask = torch.ones(len(batch), L, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["items"].shape[0]
        items[i, :n] = b["items"]
        mask[i, :n] = False
    return {"q": torch.stack([b["q"] for b in batch]), "items": items, "mask": mask,
            "label": torch.tensor([b["label"] for b in batch]), "kind": [b["kind"] for b in batch],
            "request": [b["request"] for b in batch], "set_id": [b["set_id"] for b in batch]}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    enc = sub.add_parser("encode", help="encode the requests of a pairs file with FashionCLIP")
    enc.add_argument("--pairs", required=True)
    enc.add_argument("--out", required=True)
    enc.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.cmd == "encode":
        pairs = load_pairs(args.pairs)
        q = encode_requests([p["request"] for p in pairs], device=args.device)
        torch.save(q, args.out)
        print(f"saved {tuple(q.shape)} request embeddings to {args.out}")


if __name__ == "__main__":
    main()
