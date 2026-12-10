"""Final comparison on the 2,000-request test set (150 hand-written + 1,850 LLM-written requests).

Each system = (slots, retrieval text, selector). --name is the results folder
(results/final_<name>; add the suffix _clean for runs with --exclude_items):
  B1       --slots fixed --text request                         --selector none
  B2       --slots fixed --text plan --plans_jsonl <plans>      --selector none
  B3       --slots fixed --text plan --plans_jsonl <plans>      --selector cp       --selector_checkpoint <CP>
  Full     --slots fixed --text plan --plans_jsonl <plans>      --selector textcond --selector_checkpoint <selector>
  B1_CP    --slots fixed --text request                         --selector cp       --selector_checkpoint <CP>
           (earlier B3: B1 pools reranked by the CP model; only shown to the human raters)

--slots fixed     every query fills --fixed_slots (default tops,bottoms,shoes,bags)
--slots plan      the slots the planner wrote (first line per valid slot; at most one
                  item per slot); a query without a usable plan falls back to --fixed_slots
--text request    every slot is retrieved with the whole request
--text plan       each slot is retrieved with the planner's description for that slot

Pools: top-N items per slot by FashionCLIP text-image similarity in the test-split
catalog (N = --N, --N_small for small accessories). Selection: --selector none takes
the rank-m item of every slot for outfit m; cp / textcond score combinations (all if
<= --max_combos, else beam search) and keep the top M. The text-conditioned selector
always reads the original request, whatever text was used for retrieval.

Metrics per query (aggregated overall, by source, by kind, by title level):
  judge_compat   mean judge CP score of the M outfits (all queries)
  clip_score     mean cos(FashionCLIP(request), item image) over returned items (all queries)
  valid_pct      slot set is (top + bottom) or all-body, plus shoes (all queries)
  clash_pct      all-body together with a top or bottom (all queries)
  diversity      mean pairwise (1 - cos) between the M outfits' items, per slot (all queries)
  n_slots        items per outfit
  recall@K / gt_in_outfit1 / gt_in_any   share of ground-truth items found in the pools /
                 in outfit 1 / in any outfit (title queries only; GT items whose slot is
                 not filled count as missed)
  plan_text_pct  share of slots retrieved with the planner's description (rest: whole request)
  sec_per_query  retrieval + selection (+ request encoding), judge excluded
A per-query file (returned item ids and scores) is written for figures.

Usage:
  python -m src.run.12_eval_systems --name B3_clean --queries_jsonl data/test/test_2000_v2.jsonl.gz \
      --slots fixed --text plan --plans_jsonl data/test/plans_b2_v2.jsonl \
      --selector cp --selector_checkpoint <CP epoch_44.pth> --judge_checkpoint <judge epoch_46.pth> \
      --exclude_items data/catalog_audit/exclude_items.json
"""
import gzip
import json
import math
import os
import pathlib
import time
from argparse import ArgumentParser
from collections import OrderedDict, defaultdict

import numpy as np
import torch

from ..data.datasets import polyvore
from ..models.load import load_model
from ..models.text_cond_outfit_transformer import load_textcond
from ..textcond.common import (SLOT_ORDER, SMALL_SLOTS, ItemTable, encode_texts, is_valid, pad_rows,
                               score_sets, slot_sort_key)

SRC_DIR = pathlib.Path(__file__).parent.parent.parent.absolute()
RESULT_DIR = SRC_DIR / 'results'
VALID_SLOTS = set(SLOT_ORDER)


def parse_args():
    p = ArgumentParser()
    p.add_argument('--name', type=str, required=True, help='system name, also the results folder')
    p.add_argument('--queries_jsonl', type=str, required=True)
    p.add_argument('--slots', choices=['fixed', 'plan'], default='fixed')
    p.add_argument('--fixed_slots', type=str, default='tops,bottoms,shoes,bags')
    p.add_argument('--text', choices=['request', 'plan'], default='request')
    p.add_argument('--plans_jsonl', type=str, default=None, help='lines {"id", "plan"}; plan = "slot: description" lines')
    p.add_argument('--selector', choices=['none', 'cp', 'textcond'], default='none')
    p.add_argument('--selector_checkpoint', type=str, default=None)
    p.add_argument('--judge_checkpoint', type=str, required=True)
    p.add_argument('--polyvore_dir', type=str, default='./datasets/polyvore')
    p.add_argument('--polyvore_type', type=str, default='nondisjoint')
    p.add_argument('--clip_name', type=str, default='patrickjohncyh/fashion-clip')
    p.add_argument('--M', type=int, default=3)
    p.add_argument('--K', type=int, default=10)
    p.add_argument('--N', type=int, default=10)
    p.add_argument('--N_small', type=int, default=3)
    p.add_argument('--max_combos', type=int, default=2000)
    p.add_argument('--exclude_items', type=str, default=None,
                   help='exclude_items.json from 11_audit_catalog.py; these items are removed from the catalog')
    p.add_argument('--beam', type=int, default=20)
    p.add_argument('--limit', type=int, default=None, help='only the first N queries (smoke test)')
    return p.parse_args()


def read_jsonl(path):
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def parse_plan(text):
    """'slot: description' lines -> OrderedDict(slot -> description), valid slots only, first wins."""
    out = OrderedDict()
    for line in str(text or '').splitlines():
        if ':' not in line:
            continue
        slot, desc = line.split(':', 1)
        slot = slot.strip().strip('-*').strip().lower()
        desc = desc.strip()
        if slot in VALID_SLOTS and desc and slot not in out:
            out[slot] = desc
    return out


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


def mean_dict(rows, keys):
    out = {}
    for k in keys:
        v = [r[k] for r in rows if r.get(k) is not None]
        if v:
            out[k] = round(float(np.mean(v)), 4)
    out['n'] = len(rows)
    return out


def load_exclude(path, table):
    """Item ids to drop from the catalog: a .txt with one id per line, or a json that is a list of ids,
    a list of {"item_id": ...}, or a dict holding such a list under "items" / "item_ids" / "exclude"."""
    if str(path).endswith('.txt'):
        ids = [l.strip() for l in open(path) if l.strip()]
    else:
        d = json.load(open(path))
        if isinstance(d, dict):
            d = next((d[k] for k in ('items', 'item_ids', 'exclude', 'ids') if k in d), [])
        ids = [x['item_id'] if isinstance(x, dict) else x for x in d]
    rows = {table.idx(i) for i in ids}
    rows.discard(-1)
    print(f'exclude list: {len(ids)} ids read from {path}, {len(rows)} found in the embedding table')
    return rows


@torch.no_grad()
def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fixed = [s.strip() for s in args.fixed_slots.split(',') if s.strip()]
    assert all(s in VALID_SLOTS for s in fixed), fixed
    if 'plan' in (args.slots, args.text):
        assert args.plans_jsonl, '--plans_jsonl is needed for --slots plan or --text plan'

    queries = read_jsonl(args.queries_jsonl)
    if args.limit:
        queries = queries[:args.limit]
    plans = {}
    if args.plans_jsonl:
        plans = {str(p['id']): parse_plan(p.get('plan')) for p in read_jsonl(args.plans_jsonl)}
        missing = sum(1 for q in queries if not plans.get(str(q['id'])))
        print(f'plans: {len(plans)} read; {missing} queries without a usable plan (fixed slots used)')

    # Catalog: all test-split items with an embedding, grouped by category
    from datasets import load_dataset
    table = ItemTable(polyvore.load_embedding_dict(args.polyvore_dir), device)
    test = load_dataset('owj0421/polyvore-outfits', f'{args.polyvore_type}_default', split='test')
    excluded = set()
    if args.exclude_items:
        excluded = load_exclude(args.exclude_items, table)
    cat_rows, seen = defaultdict(list), set()
    for items in test['items']:
        for it in items:
            r = table.idx(it['item_id'])
            if r < 0 or r in seen or r in excluded:
                continue
            seen.add(r)
            cat_rows[table.cat_name(r)].append(r)
    cat_rows = {c: torch.tensor(v, dtype=torch.long) for c, v in cat_rows.items()}
    cat_img = {c: table.img[v.to(device)] for c, v in cat_rows.items()}
    print('catalog:', {c: len(v) for c, v in cat_rows.items()}, f'({len(excluded)} excluded items)' if excluded else '')

    t0 = time.time()
    Q = encode_texts([q['request'] for q in queries], args.clip_name, device)
    enc_per_query = (time.time() - t0) / max(1, len(queries))
    D = {}
    if args.text == 'plan':
        descs = sorted({d for p in plans.values() for d in p.values()})
        if descs:
            E = encode_texts(descs, args.clip_name, device)
            D = {d: E[i] for i, d in enumerate(descs)}

    judge = load_model(model_type='clip', checkpoint=args.judge_checkpoint).eval()
    selector = None
    if args.selector == 'cp':
        selector = load_model(model_type='clip', checkpoint=args.selector_checkpoint).eval()
    elif args.selector == 'textcond':
        selector = load_textcond(checkpoint=args.selector_checkpoint, device=device).eval()

    per_query = []
    for qi, q in enumerate(queries):
        if qi % 200 == 0:
            print(f'{args.name}: {qi}/{len(queries)}', flush=True)
        qv = Q[qi]
        plan = plans.get(str(q['id'])) or OrderedDict()
        if device == 'cuda':
            torch.cuda.synchronize()
        t1 = time.time()

        slots = list(plan.keys()) if (args.slots == 'plan' and plan) else list(fixed)
        slots = [s for s in slots if s in cat_rows]
        ranked = {}
        n_plan_text = 0
        for s in slots:
            use_plan = args.text == 'plan' and plan.get(s) in D
            n_plan_text += use_plan
            tv = D[plan[s]] if use_plan else qv
            sims = cat_img[s] @ tv
            k = min(max(args.K, args.M, args.N), len(sims))
            ranked[s] = cat_rows[s][torch.topk(sims, k).indices.cpu()]

        if args.selector == 'none':
            M = min(args.M, min(len(ranked[s]) for s in slots))
            returned = [{s: int(ranked[s][m]) for s in slots} for m in range(M)]
            sel_scores = []
        else:
            order = sorted(slots, key=slot_sort_key)
            pools = [ranked[s][:(args.N_small if s in SMALL_SLOTS else args.N)] for s in order]
            M = min(args.M, math.prod(len(p) for p in pools))
            req = qv if args.selector == 'textcond' else None
            rows, vals = select(selector, table, pools, req, M, args.max_combos, args.beam)
            returned = [{s: int(rows[m, j]) for j, s in enumerate(order)} for m in range(len(rows))]
            sel_scores = [round(v, 4) for v in vals.tolist()]
        if device == 'cuda':
            torch.cuda.synchronize()
        latency = time.time() - t1 + enc_per_query

        ret_rows = [[o[s] for s in slots] for o in returned]
        judge_scores = score_sets(judge, table.emb, pad_rows([np.array(r) for r in ret_rows])).tolist()
        clip = [float(table.img[o[s]] @ qv) for o in returned for s in slots]
        rec = {'id': q['id'], 'source': q.get('source'), 'kind': q.get('kind'), 'level': q.get('level'),
               'request': q['request'], 'slots': slots,
               'outfits': [[table.item_id(r) for r in rr] for rr in ret_rows],
               'judge': [round(x, 4) for x in judge_scores], 'selector': sel_scores,
               'judge_compat': float(np.mean(judge_scores)), 'clip_score': float(np.mean(clip)),
               'valid_pct': 100.0 * is_valid(slots),
               'clash_pct': 100.0 * ('all-body' in slots and bool({'tops', 'bottoms'} & set(slots))),
               'n_slots': len(slots), 'sec_per_query': latency,
               'plan_text_pct': 100.0 * n_plan_text / max(1, len(slots)) if args.text == 'plan' else None}
        if len(returned) > 1:
            d = []
            for s in slots:
                v = table.img[torch.tensor([o[s] for o in returned], device=device)]
                sim = v @ v.T
                iu = torch.triu_indices(len(returned), len(returned), 1)
                d.append((1 - sim[iu[0], iu[1]]).mean().item())
            rec['diversity'] = float(np.mean(d))
        if q.get('items'):
            gt = [(s, table.idx(i)) for s, i in q['items'].items()]
            gt = [(s, r) for s, r in gt if r >= 0]
            if gt:
                rec[f'recall@{args.K}'] = sum(s in ranked and r in ranked[s][:args.K].tolist() for s, r in gt) / len(gt)
                rec['gt_in_outfit1'] = sum(s in returned[0] and returned[0][s] == r for s, r in gt) / len(gt)
                rec['gt_in_any'] = sum(any(s in o and o[s] == r for o in returned) for s, r in gt) / len(gt)
        if q.get('anchor_slot'):
            rec['anchor_slot_filled'] = 100.0 * (q['anchor_slot'] in slots)
        per_query.append(rec)

    keys = ['judge_compat', 'clip_score', 'valid_pct', 'clash_pct', 'diversity', 'n_slots', f'recall@{args.K}',
            'gt_in_outfit1', 'gt_in_any', 'anchor_slot_filled', 'plan_text_pct', 'sec_per_query']
    groups = {'all': per_query}
    for field in ('source', 'kind', 'level'):
        for v in sorted({r[field] for r in per_query if r.get(field)}):
            groups[f'{field}={v}'] = [r for r in per_query if r.get(field) == v]
    result = {'system': args.name, 'metrics': {g: mean_dict(rs, keys) for g, rs in groups.items()},
              'config': {k: v for k, v in vars(args).items()}}

    out = RESULT_DIR / f'final_{args.name}'
    os.makedirs(out, exist_ok=True)
    with open(out / 'metrics.json', 'w') as f:
        json.dump(result, f, indent=2)
    with open(out / 'per_query.jsonl', 'w') as f:
        for r in per_query:
            f.write(json.dumps(r) + '\n')
    for g in ('all', 'source=human', 'source=title', 'source=llm'):
        if g in result['metrics']:
            print('RESULT', args.name, g, json.dumps(result['metrics'][g]))
    print('saved to', out)


if __name__ == '__main__':
    main(parse_args())
