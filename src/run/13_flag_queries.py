"""Flag queries whose returned outfits contain a bad item, and recompute the metrics without them.

A bad item is one that 12_audit_catalog.py would flag (same prompts and thresholds):
  non_product     looks like a person / street-style photo / money / text / ... rather than a product
  wrong_category  looks clearly like another category than its Polyvore label
A query is flagged if any outfit of any of the --systems contains a bad item
(--outfits first: only each system's first outfit).

The metrics in results/final_<system>/per_query.jsonl are then averaged again over the
queries that are not flagged (no re-run needed).

Outputs (in --out): bad_items.json, flagged_queries.json, metrics_clean_subset.json,
bad_items.html (random bad items, to check by eye)

Example (Colab):
  python -m src.run.13_flag_queries --results_dir <RES> --out <RES>/flagged \
      --systems B1,B2,B3,B2_CP,Full,B2_f4,B2_CP_f4,Full_f4
"""
import argparse
import base64
import importlib
import io
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

KEYS = ['judge_compat', 'clip_score', 'diversity', 'plan_text_pct', 'anchor_slot_filled']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--results_dir', required=True)
    p.add_argument('--systems', default='B1,B2,B3,B2_CP,Full,B2_f4,B2_CP_f4,Full_f4')
    p.add_argument('--outfits', choices=['all', 'first'], default='all')
    p.add_argument('--out', default='results/flagged')
    p.add_argument('--polyvore_dir', default='./datasets/polyvore')
    p.add_argument('--clip_name', default='patrickjohncyh/fashion-clip')
    p.add_argument('--logit_scale', type=float, default=100.0)
    p.add_argument('--t_nonproduct', type=float, default=0.5)
    p.add_argument('--t_label', type=float, default=0.02)
    p.add_argument('--t_other', type=float, default=0.6)
    p.add_argument('--n_examples', type=int, default=60)
    p.add_argument('--no_html', action='store_true')
    return p.parse_args()


def mean_metrics(recs):
    out = {}
    for k in KEYS:
        v = [r[k] for r in recs if r.get(k) is not None]
        if v:
            out[k] = round(float(np.mean(v)), 4)
    out['n'] = len(recs)
    return out


def main(args):
    audit = importlib.import_module('.12_audit_catalog', package=__package__)
    from ..data.datasets import polyvore
    from ..textcond.common import ItemTable, encode_texts
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    systems = [s.strip() for s in args.systems.split(',') if s.strip()]

    per_sys = {}
    for s in systems:
        path = Path(args.results_dir) / f'final_{s}' / 'per_query.jsonl'
        assert path.exists(), f'missing {path}'
        per_sys[s] = [json.loads(l) for l in open(path)]
    qids = [r['id'] for r in per_sys[systems[0]]]

    # every item returned by any system
    table = ItemTable(polyvore.load_embedding_dict(args.polyvore_dir), device)
    used = set()
    for recs in per_sys.values():
        for r in recs:
            for o in (r['outfits'] if args.outfits == 'all' else r['outfits'][:1]):
                used.update(table.idx(i) for i in o)
    used.discard(-1)
    rows = sorted(used)
    labels = [table.cat_name(r) for r in rows]
    product_names = list(audit.PRODUCT_PROMPTS)
    non_names = list(audit.NON_PRODUCT_PROMPTS)
    T = encode_texts(list(audit.PRODUCT_PROMPTS.values()) + list(audit.NON_PRODUCT_PROMPTS.values()),
                     args.clip_name, device)
    res = audit.classify(table.img[torch.tensor(rows, device=device)], labels, T, len(product_names), product_names,
                         args.logit_scale, args.t_nonproduct, args.t_label, args.t_other)
    bad = {}
    for r, lab, x in zip(rows, labels, res):
        if x['flags']:
            bad[r] = {'item_id': table.item_id(r), 'category': lab, 'flag': x['flags'][0],
                      'looks_like': x['pred'] if x['flags'][0] == 'wrong_category' else non_names[x['nonproduct_top']]}
    print(f'distinct returned items: {len(rows)}, bad: {len(bad)} ({100 * len(bad) / max(1, len(rows)):.1f}%)',
          dict(Counter(b['flag'] for b in bad.values())))

    # which queries / systems hit a bad item
    flagged = defaultdict(list)                       # qid -> [(system, item_id, flag)]
    sys_hits = Counter()
    for s, recs in per_sys.items():
        for r in recs:
            hit = False
            for o in (r['outfits'] if args.outfits == 'all' else r['outfits'][:1]):
                for i in o:
                    b = bad.get(table.idx(i))
                    if b:
                        flagged[r['id']].append((s, b['item_id'], b['flag']))
                        hit = True
            sys_hits[s] += hit
    keep = [q for q in qids if q not in flagged]
    print(f'\nqueries with a bad item in at least one system: {len(flagged)} / {len(qids)}; kept: {len(keep)}')
    print('share of queries where this system returned a bad item:')
    for s in systems:
        print(f'  {s:10s} {100 * sys_hits[s] / len(qids):5.1f}%')

    # metrics before / after
    keep_set = set(keep)
    summary = {}
    print(f'\n{"system":10s} {"judge all":>10s} {"judge kept":>11s} {"clip all":>9s} {"clip kept":>10s} {"div kept":>9s}')
    for s in systems:
        recs = per_sys[s]
        kept = [r for r in recs if r['id'] in keep_set]
        groups = {'all': kept}
        for src in sorted({r.get('source') for r in kept if r.get('source')}):
            groups[f'source={src}'] = [r for r in kept if r.get('source') == src]
        summary[s] = {'before': mean_metrics(recs), 'after': {g: mean_metrics(v) for g, v in groups.items()}}
        b, a = summary[s]['before'], summary[s]['after']['all']
        print(f'{s:10s} {b["judge_compat"]:10.3f} {a["judge_compat"]:11.3f} {b["clip_score"]:9.3f} '
              f'{a["clip_score"]:10.3f} {a.get("diversity", float("nan")):9.3f}')

    out = Path(args.out)
    os.makedirs(out, exist_ok=True)
    json.dump(list(bad.values()), open(out / 'bad_items.json', 'w'), indent=1)
    json.dump({'n_queries': len(qids), 'n_flagged': len(flagged), 'systems': systems, 'outfits': args.outfits,
               'per_system_hit_pct': {s: 100 * sys_hits[s] / len(qids) for s in systems},
               'flagged': {q: [{'system': s, 'item_id': i, 'flag': f} for s, i, f in v] for q, v in flagged.items()}},
              open(out / 'flagged_queries.json', 'w'), indent=1)
    json.dump({'kept_queries': len(keep), 'metrics': summary}, open(out / 'metrics_clean_subset.json', 'w'), indent=1)
    print('\nsaved to', out)

    if args.no_html or not bad:
        return
    from datasets import load_dataset
    md = load_dataset('owj0421/polyvore')['data']
    norm = lambda x: str(int(x)) if str(x).strip().isdigit() else str(x).strip()
    md_idx = {norm(i): k for k, i in enumerate(md['item_id'])}
    sample = random.Random(0).sample(list(bad.values()), min(args.n_examples, len(bad)))
    parts = ['<!DOCTYPE html><html><head><meta charset="utf-8"><title>Bad items</title><style>'
             'body{font-family:Arial,sans-serif;margin:20px}.g{display:flex;flex-wrap:wrap;gap:8px}'
             '.c{width:170px;font-size:11px;border:1px solid #ddd;padding:4px}.c img{width:160px;height:160px;object-fit:contain}'
             f'</style></head><body><h1>Flagged items ({len(bad)}, showing {len(sample)})</h1><div class="g">']
    for b in sample:
        m = md[md_idx[norm(b['item_id'])]]
        im = m['image'].convert('RGB')
        im.thumbnail((160, 160))
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=75)
        parts.append(f'<div class="c"><img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"><br>'
                     f'label: {b["category"]} | {b["flag"]}: {b["looks_like"]}<br>'
                     f'<span style="color:#666">{(m.get("url_name") or "")[:60]}</span></div>')
    parts.append('</div></body></html>')
    (out / 'bad_items.html').write_text('\n'.join(parts), encoding='utf-8')
    print('saved', out / 'bad_items.html')


if __name__ == '__main__':
    main(parse_args())
