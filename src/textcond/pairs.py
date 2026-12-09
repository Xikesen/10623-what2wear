"""Request-outfit training pairs for the text-conditioned selector.

Three kinds of examples (Section 4 of the midway summary):
  kind 0  (q, true outfit)                      label 1
  kind 1  (q, true outfit with random swaps)    label 0   compatibility negative
  kind 2  (q, another request's outfit)          label 0   relevance negative
Requests are outfit titles (filtered by `usable`), optionally plus extra
requests per outfit from a JSON file {set_id: [request, ...]} (e.g. template
queries); extra requests are used for training only.
"""
import json
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

from .common import ItemTable, get_title, load_outfits, pad_rows, usable

KIND_NAMES = ['pos', 'compat_neg', 'rel_neg']


@dataclass
class PairSet:
    texts: List[str]            # request strings
    outfits: List[np.ndarray]   # table rows of each outfit
    set_ids: List[str]
    pair_text: np.ndarray       # [P] index into texts
    pair_outfit: np.ndarray     # [P] index into outfits
    cat_pool: dict              # category id -> np.array of rows seen in this split
    pair_kind: Optional[np.ndarray] = None   # [P] request kind (llm: occasion/style/anchor; title; template)


def build_pairs(split: str, polyvore_type: str, table: ItemTable, titles: dict,
                extra_requests: Optional[dict] = None, min_items: int = 2) -> PairSet:
    outfits_all = load_outfits(split, polyvore_type, table)
    texts, outfits, set_ids, pt, po = [], [], [], [], []
    text_id = {}
    cat_pool = defaultdict(set)

    def add_text(t):
        if t not in text_id:
            text_id[t] = len(texts)
            texts.append(t)
        return text_id[t]

    for set_id, rows in outfits_all:
        for r in rows:
            cat_pool[int(table.cat[r])].add(int(r))
        if len(rows) < min_items:
            continue
        reqs = []
        t = get_title(titles.get(set_id, titles.get(str(set_id), '')))
        if usable(t):
            reqs.append(t)
        if extra_requests:
            reqs += [r for r in extra_requests.get(str(set_id), []) if isinstance(r, str) and r.strip()]
        if not reqs:
            continue
        oi = len(outfits)
        outfits.append(rows)
        set_ids.append(set_id)
        for r in reqs:
            pt.append(add_text(r.strip()))
            po.append(oi)

    cat_pool = {c: np.array(sorted(v), dtype=np.int64) for c, v in cat_pool.items()}
    return PairSet(texts, outfits, set_ids, np.array(pt, dtype=np.int64),
                   np.array(po, dtype=np.int64), cat_pool)


def swap_items(rows: np.ndarray, rng: np.random.Generator, table: ItemTable, cat_pool: dict,
               max_swap: Optional[int] = None):
    """Replace k random items with random items of the same category;
    k is uniform in [1, len] (max_swap=None) or in [1, min(len, max_swap)]."""
    rows = rows.copy()
    hi = len(rows) if max_swap is None else min(len(rows), max_swap)
    k = int(rng.integers(1, hi + 1))
    for p in rng.choice(len(rows), size=k, replace=False):
        pool = cat_pool.get(int(table.cat[rows[p]]))
        if pool is None or len(pool) < 2:
            continue
        new = rows[p]
        for _ in range(5):
            new = pool[rng.integers(len(pool))]
            if new != rows[p]:
                break
        rows[p] = new
    return rows


def relevance_outfit(ps: PairSet, pid: int, rng: np.random.Generator,
                     q: Optional[np.ndarray] = None, max_sim: float = 1.0, tries: int = 20) -> int:
    """Outfit of another pair whose request has cosine < max_sim to this pair's request
    (q: [n_texts, 512] normalised request embeddings). Falls back to the last draw."""
    oi = ps.pair_outfit[pid]
    P = len(ps.pair_text)
    j = pid
    for _ in range(tries):
        j = int(rng.integers(P))
        if ps.pair_outfit[j] == oi:
            continue
        if q is None or max_sim >= 1.0:
            break
        if float(q[ps.pair_text[pid]] @ q[ps.pair_text[j]]) < max_sim:
            break
    if ps.pair_outfit[j] == oi:            # degenerate case: pick any other outfit
        oj = int(rng.integers(len(ps.outfits) - 1))
        return oj + 1 if oj >= oi else oj
    return int(ps.pair_outfit[j])


def make_examples(ps: PairSet, pair_ids: np.ndarray, kinds: np.ndarray,
                  rng: np.random.Generator, table: ItemTable, max_items: int = 16,
                  max_swap: Optional[int] = None, q: Optional[np.ndarray] = None,
                  max_sim: float = 1.0):
    """Build (text index, outfit rows, label) for the given pairs and kinds."""
    rows_list, text_ids, labels = [], [], []
    for pid, kind in zip(pair_ids, kinds):
        oi = ps.pair_outfit[pid]
        if kind == 0:
            rows = ps.outfits[oi]
        elif kind == 1:
            rows = swap_items(ps.outfits[oi], rng, table, ps.cat_pool, max_swap)
        else:
            rows = ps.outfits[relevance_outfit(ps, pid, rng, q, max_sim)]
        rows_list.append(rows)
        text_ids.append(ps.pair_text[pid])
        labels.append(1.0 if kind == 0 else 0.0)
    return (torch.as_tensor(np.array(text_ids), dtype=torch.long),
            pad_rows(rows_list, max_items),
            torch.tensor(labels, dtype=torch.float32))


def fixed_eval_set(ps: PairSet, table: ItemTable, seed: int = 0, max_items: int = 16,
                   max_outfits: Optional[int] = None, all_pairs: bool = False,
                   max_swap: Optional[int] = None, q: Optional[np.ndarray] = None,
                   max_sim: float = 1.0):
    """One positive, one compatibility negative and one relevance negative per pair,
    with a fixed seed. all_pairs=False keeps the first request of each outfit.
    Returns (text ids, item rows, labels, example kinds, pair ids)."""
    rng = np.random.default_rng(seed)
    if all_pairs:
        pids = np.arange(len(ps.pair_text), dtype=np.int64)
    else:
        first = {}
        for pid, oi in enumerate(ps.pair_outfit):
            first.setdefault(int(oi), pid)
        pids = np.array(sorted(first.values()), dtype=np.int64)
    if max_outfits is not None and len(pids) > max_outfits:
        pids = np.sort(rng.choice(pids, size=max_outfits, replace=False))
    pair_ids = np.repeat(pids, 3)
    kinds = np.tile(np.array([0, 1, 2]), len(pids))
    t, idx, y = make_examples(ps, pair_ids, kinds, rng, table, max_items, max_swap, q, max_sim)
    return t, idx, y, torch.as_tensor(kinds), pair_ids


def pair_metrics_by_kind(scores: np.ndarray, kinds: np.ndarray, req_kinds) -> dict:
    """pair_metrics overall and per request kind (e.g. occasion / style / anchor)."""
    out = {'all': pair_metrics(scores, kinds)}
    if req_kinds is not None:
        req_kinds = np.asarray(req_kinds)
        for k in sorted(set(req_kinds.tolist())):
            m = req_kinds == k
            out[k] = pair_metrics(scores[m], kinds[m])
    return out


def load_jsonl_pairs(path: str, table: ItemTable, max_items: int = 16) -> PairSet:
    """Read a request-outfit pair file from data/pairs (gzipped JSONL with
    set_id, request, kind, items {slot: item id}). Pairs of one outfit share it."""
    import gzip
    opener = gzip.open if path.endswith('.gz') else open
    texts, outfits, set_ids, pt, po, pk = [], [], [], [], [], []
    text_id, outfit_id = {}, {}
    cat_pool = defaultdict(set)
    n_skip = 0
    with opener(path, 'rt') as f:
        for line in f:
            p = json.loads(line)
            rows = [table.idx(i) for i in p['items'].values()]
            rows = np.array([r for r in rows if r >= 0], dtype=np.int64)[:max_items]
            if len(rows) < 2 or not str(p.get('request', '')).strip():
                n_skip += 1
                continue
            sid = str(p['set_id'])
            if sid not in outfit_id:
                outfit_id[sid] = len(outfits)
                outfits.append(rows)
                set_ids.append(sid)
                for r in rows:
                    cat_pool[int(table.cat[r])].add(int(r))
            t = p['request'].strip()
            if t not in text_id:
                text_id[t] = len(texts)
                texts.append(t)
            pt.append(text_id[t])
            po.append(outfit_id[sid])
            pk.append(p.get('kind', ''))
    if n_skip:
        print(f'{path}: skipped {n_skip} pairs (fewer than 2 known items or empty request)')
    cat_pool = {c: np.array(sorted(v), dtype=np.int64) for c, v in cat_pool.items()}
    return PairSet(texts, outfits, set_ids, np.array(pt, dtype=np.int64),
                   np.array(po, dtype=np.int64), cat_pool, np.array(pk))


def pair_metrics(scores: np.ndarray, kinds: np.ndarray) -> dict:
    """AUC of positives vs all negatives, vs compatibility negatives only and vs
    relevance negatives only; `score` = mean of the two specific AUCs (model selection)."""
    from .common import binary_auc
    pos = kinds == 0
    out = {
        'auc_all': binary_auc(scores, pos.astype(int)),
        'auc_compat': binary_auc(scores[kinds != 2], pos[kinds != 2].astype(int)),
        'auc_rel': binary_auc(scores[kinds != 1], pos[kinds != 1].astype(int)),
        'acc@0.5': float(((scores > 0.5) == pos).mean()),
        'n_pairs': int(pos.sum()),
    }
    out['score'] = (out['auc_compat'] + out['auc_rel']) / 2
    return out


def load_extra_requests(path: Optional[str]):
    if not path:
        return None
    with open(path) as f:
        d = json.load(f)
    return {str(k): (v if isinstance(v, list) else [v]) for k, v in d.items()}
