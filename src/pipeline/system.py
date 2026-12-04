"""What2Wear end to end: plan(s) -> FashionCLIP pools per slot -> outfit selection.

Reuses the text-conditioned selector code (src/textcond, src/run/5_rerank_eval.py):
the same ItemTable, per-category catalog, pools (N items per slot, N_small for
small accessories) and selection (exhaustive up to max_combos, else beam search).

With several sampled plans per request, every plan gets its own pools and
selection, and the M returned outfits are taken round-robin over the plans
(best outfit of plan 1, best of plan 2, ..., then second-best ...). This is how
sampling the planner adds diversity across the M outfits.
"""
import importlib
import math
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch

from ..textcond.common import SMALL_SLOTS, is_valid, pad_rows, score_sets, slot_sort_key

_select = importlib.import_module('src.run.5_rerank_eval').select


class Catalog:
    """Items of one split grouped by category: rows of the ItemTable + image embeddings."""

    def __init__(self, table, item_ids, device):
        rows, seen = defaultdict(list), set()
        for iid in item_ids:
            r = table.idx(iid)
            if r < 0 or r in seen:
                continue
            seen.add(r)
            rows[table.cat_name(r)].append(r)
        self.rows = {c: torch.tensor(v, dtype=torch.long) for c, v in rows.items()}
        self.img = {c: table.img[v.to(device)] for c, v in self.rows.items()}
        self.members = seen

    def sizes(self):
        return {c: len(v) for c, v in self.rows.items()}

    def rank(self, cat: str, q: torch.Tensor, k: int):
        """Top-k catalog rows of category cat by cos(q, image)."""
        sims = self.img[cat] @ q
        top = torch.topk(sims, min(k, len(sims)))
        return self.rows[cat][top.indices.cpu()], top.values


def compose(plans: List[Dict[str, torch.Tensor]], req: torch.Tensor, catalog: Catalog, table,
            selector_kind: str = 'none', selector=None, M: int = 3, N: int = 10, N_small: int = 3,
            K: int = 10, max_combos: int = 2000, beam: int = 20):
    """plans: one dict per sampled plan, slot -> 512-d normalised query embedding
    (the slot's description, or the request itself).
    Returns (outfits [dict slot -> row], selector scores [float], rankings [dict slot -> top-K rows] per plan)."""
    per_plan, rankings = [], []
    for plan in plans:
        slots = sorted([s for s in plan if s in catalog.rows], key=slot_sort_key)
        if not slots:
            rankings.append({})
            per_plan.append([])
            continue
        ranked = {s: catalog.rank(s, plan[s], max(K, M, N))[0] for s in slots}
        rankings.append({s: ranked[s][:K] for s in slots})
        if selector_kind == 'none':
            m = min(M, min(len(ranked[s]) for s in slots))
            per_plan.append([({s: int(ranked[s][i]) for s in slots}, None) for i in range(m)])
        else:
            pools = [ranked[s][:(N_small if s in SMALL_SLOTS else N)] for s in slots]
            m = min(M, math.prod(len(p) for p in pools))
            r = req if selector_kind == 'textcond' else None
            rows, vals = _select(selector, table, pools, r, m, max_combos, beam)
            per_plan.append([({s: int(rows[i, j]) for j, s in enumerate(slots)}, float(vals[i]))
                             for i in range(len(rows))])

    outfits, scores, seen = [], [], set()
    depth = max((len(p) for p in per_plan), default=0)
    for i in range(depth):                                   # round-robin over plans
        for p in per_plan:
            if i < len(p) and len(outfits) < M:
                o, v = p[i]
                key = tuple(sorted(o.items()))
                if key in seen:
                    continue
                seen.add(key)
                outfits.append(o)
                scores.append(v)
    return outfits, scores, rankings


@torch.no_grad()
def outfit_metrics(outfits: List[Dict[str, int]], rankings, gt_rows: Dict[str, List[int]],
                   q: torch.Tensor, table, judge, K: int) -> dict:
    """Metrics of one query. gt_rows: category -> GT rows (empty dict = no ground truth)."""
    m = {}
    if not outfits:
        return {'empty': 1.0}
    m['empty'] = 0.0
    ret_rows = [list(o.values()) for o in outfits]
    m['judge_compat'] = float(score_sets(judge, table.emb, pad_rows([np.array(r) for r in ret_rows])).mean())
    m['clip_score'] = float(np.mean([float(table.img[r] @ q) for rr in ret_rows for r in rr]))
    m['valid_pct'] = 100.0 * float(np.mean([is_valid(list(o.keys())) for o in outfits]))
    m['n_slots'] = float(np.mean([len(o) for o in outfits]))
    if len(outfits) > 1:
        d = []
        for a in range(len(outfits)):
            for b in range(a + 1, len(outfits)):
                shared = [s for s in outfits[a] if s in outfits[b]]
                if shared:
                    va = table.img[torch.tensor([outfits[a][s] for s in shared], device=table.img.device)]
                    vb = table.img[torch.tensor([outfits[b][s] for s in shared], device=table.img.device)]
                    d.append(float((1 - (va * vb).sum(-1)).mean()))
        if d:
            m['diversity'] = float(np.mean(d))
    if gt_rows:
        gt = [(c, g) for c, gs in gt_rows.items() for g in gs]
        planned = set().union(*[set(r) for r in rankings]) if rankings else set()
        topk = defaultdict(set)
        for r in rankings:
            for s, rows in r.items():
                topk[s].update(rows.tolist())
        m[f'recall@{K}'] = float(np.mean([g in topk[c] for c, g in gt]))
        m['returned_recall'] = float(np.mean([any(o.get(c) == g for o in outfits) for c, g in gt]))
        m['slot_hit'] = float(np.mean([outfits[0].get(c) == g for c, g in gt]))
        m['slot_recall'] = float(np.mean([c in planned for c in gt_rows]))    # GT categories planned
        m['slot_precision'] = float(np.mean([np.mean([s in gt_rows for s in r]) for r in rankings if r]))
    return m
