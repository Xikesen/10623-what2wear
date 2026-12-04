"""Training data of the outfit prior: Xinyu's request -> outfit pairs (data/pairs/*/pairs_*.jsonl.gz).

Every pair gives a request, the outfit's items (one Polyvore item id per slot) and
the same items as short cleaned names ('plan': 'slot: name' lines), i.e. exactly
the format the LoRA planner writes. Targets are the items' FashionCLIP image
embeddings (ItemTable.img). Test pairs are never used for training.
"""
import gzip
import json
from typing import List

import numpy as np
import torch

from .flow_prior import SLOT_ID, SLOTS

DEFAULT_TRAIN = ['data/pairs/llm/pairs_llm_train.jsonl.gz',
                 'data/pairs/template/pairs_template_train.jsonl.gz',
                 'data/pairs/title/pairs_title_train.jsonl.gz']
DEFAULT_VALID = ['data/pairs/llm/pairs_llm_valid.jsonl.gz',
                 'data/pairs/title/pairs_title_valid.jsonl.gz']


def read_pairs(paths: List[str]) -> List[dict]:
    out = []
    for p in paths:
        op = gzip.open if p.endswith('.gz') else open
        with op(p, 'rt', encoding='utf-8') as f:
            out.extend(json.loads(l) for l in f if l.strip())
    return out


def plan_lines(plan: str) -> dict:
    d = {}
    for line in (plan or '').splitlines():
        if ':' in line:
            s, txt = line.split(':', 1)
            s, txt = s.strip().lower(), txt.strip()
            if s in SLOT_ID and txt:
                d[s] = txt
    return d


class PriorData:
    """Padded tensors (S = 11 slots, in SLOTS order) for all usable pairs.

    req      [P]         index into texts
    slot     [P, 11]     slot id (-1 = pad)
    row      [P, 11]     ItemTable row of the target item (-1 = pad)
    desc     [P, 11]     index into texts of the slot description (-1 = none)
    """

    def __init__(self, pairs: List[dict], table, max_pairs: int = None, seed: int = 0):
        if max_pairs and len(pairs) > max_pairs:
            rng = np.random.default_rng(seed)
            pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), max_pairs, replace=False))]
        text_id, texts = {}, []

        def tid(t):
            if t not in text_id:
                text_id[t] = len(texts)
                texts.append(t)
            return text_id[t]

        S = len(SLOTS)
        req, slot, row, desc, meta = [], [], [], [], []
        n_drop_items = 0
        for p in pairs:
            names = plan_lines(p.get('plan', ''))
            items = [(s, i) for s, i in p['items'].items() if s in SLOT_ID]
            items.sort(key=lambda x: SLOT_ID[x[0]])
            r_slot, r_row, r_desc = [-1] * S, [-1] * S, [-1] * S
            j = 0
            for s, iid in items:
                r = table.idx(iid)
                if r < 0:
                    n_drop_items += 1
                    continue
                r_slot[j], r_row[j] = SLOT_ID[s], r
                r_desc[j] = tid(names[s]) if s in names else -1
                j += 1
            if j == 0 or not p.get('request'):
                continue
            req.append(tid(p['request']))
            slot.append(r_slot)
            row.append(r_row)
            desc.append(r_desc)
            meta.append({'set_id': p.get('set_id'), 'source': p.get('source'), 'request': p['request']})
        self.texts = texts
        self.req = torch.tensor(req, dtype=torch.long)
        self.slot = torch.tensor(slot, dtype=torch.long)
        self.row = torch.tensor(row, dtype=torch.long)
        self.desc = torch.tensor(desc, dtype=torch.long)
        self.meta = meta
        self.n_drop_items = n_drop_items

    def __len__(self):
        return len(self.req)

    def batch(self, idx, text_emb, table_img, p_drop_req=0.0, p_drop_desc_all=0.0, p_drop_desc=0.0,
              generator=None):
        """Tensors for a batch of pair indices (on the device of text_emb).
        Condition dropout trains the request-free branch (guidance) and the description-free branch."""
        dev = text_emb.device
        idx = torch.as_tensor(idx, dtype=torch.long)
        slot, row, desc = self.slot[idx].to(dev), self.row[idx].to(dev), self.desc[idx].to(dev)
        pad = slot < 0
        L = int((~pad).sum(1).max())
        slot, row, desc, pad = slot[:, :L], row[:, :L], desc[:, :L], pad[:, :L]
        x1 = table_img[row.clamp(min=0)]
        req = text_emb[self.req[idx].to(dev)]
        has = desc >= 0
        d = text_emb[desc.clamp(min=0)]
        B = len(idx)
        drop_req = torch.zeros(B, dtype=torch.bool, device=dev)
        if p_drop_desc_all > 0 or p_drop_desc > 0 or p_drop_req > 0:
            u = torch.rand(B, 2, device=dev, generator=generator)
            drop_req = u[:, 0] < p_drop_req
            has = has & ~(u[:, 1:2] < p_drop_desc_all)
            has = has & ~(torch.rand(has.shape, device=dev, generator=generator) < p_drop_desc)
        return x1, req, d, has, slot.clamp(min=0), pad, drop_req
