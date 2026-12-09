"""Main comparison on the test split: B1, B3 and the text-conditioned selector.

Queries: --queries_jsonl (e.g. data/pairs/title/pairs_title_test.jsonl.gz, the
team's shared test queries: one request and its cleaned ground-truth outfit per
line) or, without it, the usable Polyvore titles of the test split as in
4_baseline_b1.py. n_queries of them are sampled with a fixed seed, so every
selector sees the same queries. Every system is graded by an independent judge
(--judge_checkpoint, e.g. the seed-7 CP model) that none of them uses.

  --selector none      B1: the rank-m item of every slot's FashionCLIP ranking
  --selector cp        B3: top-N pools per slot, the unconditioned CP model picks
                           the M highest-scoring combinations
  --selector textcond  top-N pools per slot, the text-conditioned selector picks
                           the M highest-scoring combinations (request token = title)

Combinations are scored exhaustively if there are at most --max_combos of them,
otherwise by beam search over slots (width --beam). Pools hold N items per slot
(--N, default 10; --N_small, default 3, for hats, scarves, sunglasses,
jewellery and accessories).

Metrics
  recall@K        GT items in the top-K FashionCLIP ranking of their slot (pool, same for all systems)
  returned_recall GT items that appear in any of the M returned outfits
  slot_hit        GT items that appear in returned outfit 1
  clip_score      mean cos(text(q), image(item)) over returned items
  judge_compat    mean judge CP score of the M returned outfits
  valid_pct       % queries whose (oracle) slot set is a complete outfit
  diversity       mean pairwise (1 - cos) between the M outfits' items, per slot
  selector_score  mean selector score of the returned outfits (cp / textcond)
  sec_per_query   retrieval + selection time (judge excluded)

Usage:
  python -m src.run.5_rerank_eval --selector cp --selector_checkpoint <CP epoch_44.pth> \
      --judge_checkpoint <judge epoch_46.pth> --titles_json polyvore_outfit_titles.json --out_name b3
"""
import json
import math
import os
import pathlib
import random
import time
from argparse import ArgumentParser
from collections import defaultdict

import numpy as np
import torch

from ..data.datasets import polyvore
from ..models.load import load_model
from ..models.text_cond_outfit_transformer import load_textcond
from ..textcond.common import (SMALL_SLOTS, ItemTable, encode_texts, get_title, is_valid,
                               load_titles, pad_rows, score_sets, slot_sort_key, usable)

SRC_DIR = pathlib.Path(__file__).parent.parent.parent.absolute()
RESULT_DIR = SRC_DIR / 'results'


def parse_args():
    p = ArgumentParser()
    p.add_argument('--selector', choices=['none', 'cp', 'textcond'], required=True)
    p.add_argument('--selector_checkpoint', type=str, default=None)
    p.add_argument('--judge_checkpoint', type=str, required=True)
    p.add_argument('--titles_json', type=str, default=None)
    p.add_argument('--queries_jsonl', type=str, default=None)
    p.add_argument('--polyvore_dir', type=str, default='./datasets/polyvore')
    p.add_argument('--polyvore_type', type=str, default='nondisjoint')
    p.add_argument('--clip_name', type=str, default='patrickjohncyh/fashion-clip')
    p.add_argument('--n_queries', type=int, default=2000)
    p.add_argument('--M', type=int, default=3)
    p.add_argument('--K', type=int, default=10)
    p.add_argument('--N', type=int, default=10)
    p.add_argument('--N_small', type=int, default=3)
    p.add_argument('--max_combos', type=int, default=2000)
    p.add_argument('--beam', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_name', type=str, default=None)
    return p.parse_args()


@torch.no_grad()
def select(model, table, pools, req, M, max_combos, beam):
    """pools: list of LongTensors (table rows), one per slot. Returns ([M, S] rows, [M] scores)."""
    total = math.prod(len(p) for p in pools)

    def score(cand):
        r = None if req is None else req.view(1, -1).expand(len(cand), -1)
        return score_sets(model, table.emb, cand, r)

    if total <= max_combos:
        cand = torch.cartesian_prod(*pools) if len(pools) > 1 else pools[0].view(-1, 1)
        cand = cand.view(-1, len(pools))
        s = score(cand)
        top = torch.topk(s, min(M, len(s)))
        return cand[top.indices.cpu()], top.values
    beams = pools[0].view(-1, 1)
    vals = None
    for p in pools[1:]:
        cand = torch.cat([beams.repeat_interleave(len(p), 0), p.repeat(len(beams)).view(-1, 1)], dim=1)
        s = score(cand)
        top = torch.topk(s, min(beam, len(s)))
        beams, vals = cand[top.indices.cpu()], top.values
    return beams[:M], vals[:M]


@torch.no_grad()
def main(args):
    random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_name = args.out_name or {'none': 'b1_zero_shot', 'cp': 'b3_cp_rerank', 'textcond': 'textcond_rerank'}[args.selector]

    # Test outfits with a usable title (same order and sampling as 4_baseline_b1.py)
    from datasets import load_dataset
    test = load_dataset('owj0421/polyvore-outfits', f'{args.polyvore_type}_default', split='test')
    outfits = []
    if args.queries_jsonl:
        import gzip
        opener = gzip.open if args.queries_jsonl.endswith('.gz') else open
        with opener(args.queries_jsonl, 'rt') as f:
            for line in f:
                p = json.loads(line)
                outfits.append((str(p['set_id']), p['request'].strip(), list(p['items'].values())))
        print(f'{len(outfits)} queries from {args.queries_jsonl}')
    else:
        titles = load_titles(args.titles_json)
        for row in test:
            t = get_title(titles.get(row['set_id'], ''))
            if usable(t):
                outfits.append((row['set_id'], t, [it['item_id'] for it in row['items']]))
        print(f'{len(outfits)}/{len(test)} test outfits have a usable title')

    # Catalog: all test items, grouped by category
    table = ItemTable(polyvore.load_embedding_dict(args.polyvore_dir), device)
    cat_rows, seen = defaultdict(list), set()
    for row in test:
        for it in row['items']:
            r = table.idx(it['item_id'])
            if r < 0 or r in seen:
                continue
            seen.add(r)
            cat_rows[table.cat_name(r)].append(r)
    cat_rows = {c: torch.tensor(v, dtype=torch.long) for c, v in cat_rows.items()}
    cat_img = {c: table.img[v.to(device)] for c, v in cat_rows.items()}
    print('catalog:', {c: len(v) for c, v in cat_rows.items()})

    random.shuffle(outfits)
    outfits = outfits[:args.n_queries]

    t0 = time.time()
    Q = encode_texts([o[1] for o in outfits], args.clip_name, device)
    enc_per_query = (time.time() - t0) / max(1, len(outfits))

    judge = load_model(model_type='clip', checkpoint=args.judge_checkpoint).eval()
    selector = None
    if args.selector == 'cp':
        selector = load_model(model_type='clip', checkpoint=args.selector_checkpoint).eval()
    elif args.selector == 'textcond':
        selector = load_textcond(checkpoint=args.selector_checkpoint, device=device).eval()

    agg = defaultdict(list)
    examples = []
    for qi, (set_id, title, gt_ids) in enumerate(outfits):
        if qi % 200 == 0:
            print(f'{args.selector}: {qi}/{len(outfits)}', flush=True)
        q = Q[qi]
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()

        gt_by_slot = defaultdict(list)
        for g in gt_ids:
            r = table.idx(g)
            if r >= 0 and r in seen:
                gt_by_slot[table.cat_name(r)].append(r)
        slots = list(gt_by_slot.keys())
        if not slots:
            continue

        ranked, sims_of = {}, {}
        for s in slots:
            sims = cat_img[s] @ q
            k = min(max(args.K, args.M, args.N), len(sims))
            top = torch.topk(sims, k)
            ranked[s] = cat_rows[s][top.indices.cpu()]
            sims_of[s] = dict(zip(ranked[s].tolist(), top.values.tolist()))

        if args.selector == 'none':
            M = min(args.M, min(len(ranked[s]) for s in slots))
            returned = [{s: int(ranked[s][m]) for s in slots} for m in range(M)]
            sel_scores = []
        else:
            order = sorted(slots, key=slot_sort_key)
            pools = [ranked[s][:(args.N_small if s in SMALL_SLOTS else args.N)] for s in order]
            M = min(args.M, math.prod(len(p) for p in pools))
            req = q if args.selector == 'textcond' else None
            rows, vals = select(selector, table, pools, req, M, args.max_combos, args.beam)
            returned = [{s: int(rows[m, j]) for j, s in enumerate(order)} for m in range(len(rows))]
            sel_scores = vals.tolist()
        if device == 'cuda':
            torch.cuda.synchronize()
        latency = time.time() - t0 + enc_per_query

        ret_rows = [[o[s] for s in slots] for o in returned]
        judge_scores = score_sets(judge, table.emb, pad_rows([np.array(r) for r in ret_rows])).tolist()

        n_gt = sum(len(v) for v in gt_by_slot.values())
        agg[f'recall@{args.K}'].append(
            sum(g in ranked[s][:args.K].tolist() for s, gs in gt_by_slot.items() for g in gs) / n_gt)
        agg['returned_recall'].append(
            sum(any(o[s] == g for o in returned) for s, gs in gt_by_slot.items() for g in gs) / n_gt)
        agg['slot_hit'].append(sum(returned[0][s] == g for s, gs in gt_by_slot.items() for g in gs) / n_gt)
        clip = [float(table.img[o[s]] @ q) for o in returned for s in slots]
        agg['clip_score'].append(float(np.mean(clip)))
        agg['judge_compat'].append(float(np.mean(judge_scores)))
        agg['valid_pct'].append(100.0 * is_valid(slots))
        if len(returned) > 1:
            d = []
            for s in slots:
                v = table.img[torch.tensor([o[s] for o in returned], device=device)]
                sim = v @ v.T
                iu = torch.triu_indices(len(returned), len(returned), 1)
                d.append((1 - sim[iu[0], iu[1]]).mean().item())
            agg['diversity'].append(float(np.mean(d)))
        if sel_scores:
            agg['selector_score'].append(float(np.mean(sel_scores)))
        agg['sec_per_query'].append(latency)
        if len(examples) < 20:
            examples.append({'set_id': set_id, 'title': title, 'slots': slots, 'gt': gt_ids,
                             'returned': [[table.item_id(r) for r in rr] for rr in ret_rows],
                             'judge': judge_scores, 'selector': sel_scores})

    result = {k: float(np.mean(v)) for k, v in agg.items()}
    result.update({'n_queries': len(agg['sec_per_query']), 'selector': args.selector,
                   'selector_checkpoint': args.selector_checkpoint,
                   'judge_checkpoint': args.judge_checkpoint,
                   'M': args.M, 'K': args.K, 'N': args.N, 'N_small': args.N_small,
                   'max_combos': args.max_combos, 'beam': args.beam, 'seed': args.seed,
                   'queries': args.queries_jsonl or 'polyvore test titles'})
    print(json.dumps(result, indent=2))
    out = RESULT_DIR / out_name
    os.makedirs(out, exist_ok=True)
    with open(out / 'metrics.json', 'w') as f:
        json.dump(result, f, indent=2)
    with open(out / 'examples.json', 'w') as f:
        json.dump(examples, f, indent=2)
    print('saved to', out)


if __name__ == '__main__':
    main(parse_args())
