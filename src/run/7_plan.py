"""Step 1 of the full pipeline: write outfit plans for the test queries.

Queries are the same 2,000 test titles as 4_baseline_b1.py / 5_rerank_eval.py
(same filter, seed and order), or a file of hand-written requests
(--requests_file: .txt with one request per line, or .json list of strings or of
{"request": ..., "type": ...}); hand-written requests have no ground truth.

  --planner lora      Qwen2.5-3B-Instruct + LoRA adapter (--adapter_dir)
  --planner prompted  the same model without the adapter (B2)

Output: results/plans/<out_name>.jsonl (one line per query, raw text and parsed
plans) and <out_name>_summary.json (valid plans, slots per plan, seconds per plan).
Plans are generated once and reused by 8_pipeline_eval.py for every selector.

Usage:
  python -m src.run.7_plan --planner lora --titles_json polyvore_outfit_titles.json \
      --n_samples 3 --temperature 0.7 --out_name lora_t07_s3
"""
import json
import os
import pathlib
import random
from argparse import ArgumentParser

import numpy as np
import torch

from ..pipeline.planner import SYSTEM, Planner, parse_plan, timed_generate

SRC_DIR = pathlib.Path(__file__).parent.parent.parent.absolute()
RESULT_DIR = SRC_DIR / 'results' / 'plans'


def parse_args():
    p = ArgumentParser()
    p.add_argument('--planner', choices=['lora', 'prompted'], required=True)
    p.add_argument('--adapter_dir', type=str, default='models/planner_lora_llm')
    p.add_argument('--system_prompt_file', type=str, default=None,
                   help='text file with the system prompt, if training used a different one')
    p.add_argument('--titles_json', type=str, default=None)
    p.add_argument('--requests_file', type=str, default=None, help='hand-written requests (no ground truth)')
    p.add_argument('--polyvore_type', type=str, default='nondisjoint')
    p.add_argument('--n_queries', type=int, default=2000)
    p.add_argument('--n_samples', type=int, default=1, help='plans per query')
    p.add_argument('--temperature', type=float, default=0.7, help='<= 0: greedy')
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_name', type=str, required=True)
    p.add_argument('--demo', action='store_true', help='smoke test: 8 queries')
    return p.parse_args()


def test_title_queries(titles_json, polyvore_type, n_queries, seed):
    """Same queries, in the same order, as 5_rerank_eval.py."""
    from datasets import load_dataset
    from ..textcond.common import get_title, load_titles, usable
    random.seed(seed)
    titles = load_titles(titles_json)
    test = load_dataset('owj0421/polyvore-outfits', f'{polyvore_type}_default', split='test')
    outfits = []
    for row in test:
        t = get_title(titles.get(row['set_id'], ''))
        if usable(t):
            outfits.append((row['set_id'], t, [it['item_id'] for it in row['items']]))
    random.shuffle(outfits)
    return [{'set_id': s, 'request': t, 'gt_item_ids': g} for s, t, g in outfits[:n_queries]]


def file_queries(path):
    if path.endswith('.json'):
        data = json.load(open(path))
        out = []
        for d in data:
            if isinstance(d, str):
                out.append({'request': d})
            else:
                out.append({'request': d['request'], 'type': d.get('type')})
        return out
    return [{'request': l.strip()} for l in open(path, encoding='utf-8') if l.strip()]


def main(args):
    if args.requests_file:
        queries = file_queries(args.requests_file)
    elif args.titles_json:
        queries = test_title_queries(args.titles_json, args.polyvore_type, args.n_queries, args.seed)
    else:
        raise ValueError('give --titles_json or --requests_file')
    if args.demo:
        queries = queries[:8]
    print(f'{len(queries)} queries')

    system = open(args.system_prompt_file).read().strip() if args.system_prompt_file else SYSTEM
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    planner = Planner(adapter_dir=args.adapter_dir if args.planner == 'lora' else None,
                      system_prompt=system, device=device)
    raw, sec = timed_generate(planner, [q['request'] for q in queries], n_samples=args.n_samples,
                              temperature=args.temperature, batch_size=args.batch_size, seed=args.seed)

    os.makedirs(RESULT_DIR, exist_ok=True)
    checks = []
    with open(RESULT_DIR / f'{args.out_name}.jsonl', 'w') as f:
        for qi, (q, texts) in enumerate(zip(queries, raw)):
            parsed = [parse_plan(t) for t in texts]
            checks += [c for _, c in parsed]
            f.write(json.dumps({'qid': qi, **q, 'raw': texts, 'plans': [p for p, _ in parsed],
                                'checks': [c for _, c in parsed]}) + '\n')
    summary = {'planner': args.planner, 'n_queries': len(queries), 'n_samples': args.n_samples,
               'temperature': args.temperature,
               'valid_plans': float(np.mean([c['valid'] for c in checks])),
               'slots_per_plan': float(np.mean([c['n_slots'] for c in checks])),
               'all_body_clash': float(np.mean([c['all-body clash'] for c in checks])),
               'sec_per_query': sec, 'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}
    print(json.dumps(summary, indent=2))
    with open(RESULT_DIR / f'{args.out_name}_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print('saved to', RESULT_DIR / f'{args.out_name}.jsonl')


if __name__ == '__main__':
    main(parse_args())
