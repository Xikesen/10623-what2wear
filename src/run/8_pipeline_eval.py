"""Step 2 of the full pipeline: plans -> FashionCLIP pools -> selector -> metrics.

Every system is graded on the same queries, catalog (test-split items) and
judge (--judge_checkpoint, the seed-7 CP model that no system uses).

Slots and FashionCLIP queries:
  --plans <file.jsonl>   slots from the planner (7_plan.py). With --desc plan (default)
                         each slot is retrieved with its description; with --desc request
                         every slot is retrieved with the whole request (isolates what
                         the descriptions add over the planner's slot choice).
  --slots oracle         no planner: the ground-truth outfit's categories, each retrieved
                         with the request. With --selector none/cp/textcond this reproduces
                         5_rerank_eval.py (B1 / B3 / selector rows), a sanity check.

Selectors: none (rank-m item of every slot), cp (B3), textcond (ours).
With several plans per query (--n_plans), the M outfits are taken round-robin over plans.
A plan with no usable slot falls back to tops + bottoms + shoes retrieved with the request.

Metrics (ground-truth ones only for test titles):
  recall@K, returned_recall, slot_hit   as in 5_rerank_eval.py, but a GT item whose
                                        category the plan did not include counts as a miss
  slot_recall / slot_precision          GT categories that were planned / planned slots that are GT categories
  clip_score, judge_compat, valid_pct, diversity, n_slots, sec_per_query (retrieval + selection;
  planner time is in the plan summary)

Usage:
  python -m src.run.8_pipeline_eval --plans results/plans/lora_t07_s3.jsonl --selector textcond \
      --selector_checkpoint <textcond best.pth> --judge_checkpoint <judge epoch_46.pth> --out_name full_lora_textcond
"""
import json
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
from ..pipeline.system import Catalog, compose, outfit_metrics
from ..textcond.common import ItemTable, encode_texts

SRC_DIR = pathlib.Path(__file__).parent.parent.parent.absolute()
RESULT_DIR = SRC_DIR / 'results'
FALLBACK_SLOTS = ['tops', 'bottoms', 'shoes']


def parse_args():
    p = ArgumentParser()
    p.add_argument('--plans', type=str, default=None, help='jsonl from 7_plan.py')
    p.add_argument('--slots', choices=['plan', 'oracle'], default='plan')
    p.add_argument('--desc', choices=['plan', 'request'], default='plan')
    p.add_argument('--n_plans', type=int, default=None, help='use the first n plans per query (default: all)')
    p.add_argument('--titles_json', type=str, default=None, help='only for --slots oracle')
    p.add_argument('--n_queries', type=int, default=2000)
    p.add_argument('--selector', choices=['none', 'cp', 'textcond'], required=True)
    p.add_argument('--selector_checkpoint', type=str, default=None)
    p.add_argument('--judge_checkpoint', type=str, required=True)
    p.add_argument('--polyvore_dir', type=str, default='./datasets/polyvore')
    p.add_argument('--polyvore_type', type=str, default='nondisjoint')
    p.add_argument('--clip_name', type=str, default='patrickjohncyh/fashion-clip')
    p.add_argument('--M', type=int, default=3)
    p.add_argument('--K', type=int, default=10)
    p.add_argument('--N', type=int, default=10)
    p.add_argument('--N_small', type=int, default=3)
    p.add_argument('--max_combos', type=int, default=2000, help='0 = always beam search')
    p.add_argument('--beam', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_name', type=str, required=True)
    p.add_argument('--demo', action='store_true', help='smoke test: 20 queries')
    return p.parse_args()


def load_queries(args):
    if args.slots == 'oracle':
        from importlib import import_module
        qs = import_module('src.run.7_plan').test_title_queries(
            args.titles_json, args.polyvore_type, args.n_queries, args.seed)
        for q in qs:
            q['plans'] = [None]                     # filled with GT categories below
        return qs
    with open(args.plans) as f:
        qs = [json.loads(l) for l in f]
    for q in qs:
        q['plans'] = q['plans'][:args.n_plans] if args.n_plans else q['plans']
    return qs


@torch.no_grad()
def main(args):
    random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    queries = load_queries(args)
    if args.demo:
        queries = queries[:20]
    print(f'{len(queries)} queries, slots from {args.slots}, descriptions: {args.desc}')

    from datasets import load_dataset
    test = load_dataset('owj0421/polyvore-outfits', f'{args.polyvore_type}_default', split='test')
    table = ItemTable(polyvore.load_embedding_dict(args.polyvore_dir), device)
    catalog = Catalog(table, (it['item_id'] for row in test for it in row['items']), device)
    print('catalog:', catalog.sizes())

    # Encode every request and slot description once
    texts = sorted({q['request'] for q in queries} |
                   {d for q in queries for p in q['plans'] if p for d in p.values()})
    t0 = time.time()
    E = encode_texts(texts, args.clip_name, device)
    enc_per_query = (time.time() - t0) / max(1, len(queries))
    emb = {t: E[i] for i, t in enumerate(texts)}

    judge = load_model(model_type='clip', checkpoint=args.judge_checkpoint).eval()
    selector = None
    if args.selector == 'cp':
        selector = load_model(model_type='clip', checkpoint=args.selector_checkpoint).eval()
    elif args.selector == 'textcond':
        selector = load_textcond(checkpoint=args.selector_checkpoint, device=device).eval()

    agg, examples, n_fallback = defaultdict(list), [], 0
    for qi, q in enumerate(queries):
        if qi % 200 == 0:
            print(f'{args.selector}: {qi}/{len(queries)}', flush=True)
        req = emb[q['request']]
        gt_rows = defaultdict(list)
        for g in q.get('gt_item_ids') or []:
            r = table.idx(g)
            if r >= 0 and r in catalog.members:
                gt_rows[table.cat_name(r)].append(r)

        plans = []
        for p in q['plans']:
            if p is None:                                   # oracle slots
                plans.append({c: req for c in gt_rows})
            elif p:
                plans.append({s: (emb[d] if args.desc == 'plan' else req) for s, d in p.items()})
        if not any(plans):
            n_fallback += 1
            plans = [{s: req for s in FALLBACK_SLOTS}]

        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        outfits, scores, rankings = compose(plans, req, catalog, table, args.selector, selector,
                                            M=args.M, N=args.N, N_small=args.N_small, K=args.K,
                                            max_combos=args.max_combos, beam=args.beam)
        if device == 'cuda':
            torch.cuda.synchronize()
        latency = time.time() - t0 + enc_per_query

        m = outfit_metrics(outfits, rankings, dict(gt_rows), req, table, judge, args.K)
        for k, v in m.items():
            agg[k].append(v)
        if any(s is not None for s in scores):
            agg['selector_score'].append(float(np.mean([s for s in scores if s is not None])))
        agg['sec_per_query'].append(latency)
        if len(examples) < 30:
            examples.append({'request': q['request'], 'set_id': q.get('set_id'), 'type': q.get('type'),
                             'plans': q['plans'], 'gt': q.get('gt_item_ids'),
                             'outfits': [{s: table.item_id(r) for s, r in o.items()} for o in outfits],
                             'selector': scores})

    result = {k: float(np.mean(v)) for k, v in agg.items()}
    result.update({'n_queries': len(queries), 'fallback_queries': n_fallback, 'slots': args.slots,
                   'desc': args.desc, 'plans_file': args.plans, 'n_plans': args.n_plans,
                   'selector': args.selector, 'selector_checkpoint': args.selector_checkpoint,
                   'judge_checkpoint': args.judge_checkpoint, 'M': args.M, 'K': args.K, 'N': args.N,
                   'N_small': args.N_small, 'max_combos': args.max_combos, 'beam': args.beam,
                   'seed': args.seed})
    print(json.dumps(result, indent=2))
    out = RESULT_DIR / args.out_name
    os.makedirs(out, exist_ok=True)
    with open(out / 'metrics.json', 'w') as f:
        json.dump(result, f, indent=2)
    with open(out / 'examples.json', 'w') as f:
        json.dump(examples, f, indent=2)
    print('saved to', out)


if __name__ == '__main__':
    main(parse_args())
