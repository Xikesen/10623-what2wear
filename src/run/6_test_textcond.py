"""Pairwise test of text-conditioned selectors on held-out test outfits.

For every test pair: one positive (request, outfit), one compatibility negative
(items swapped) and one relevance negative (the request with another test
outfit), with a fixed seed. Reports AUC vs all negatives, vs compatibility
negatives and vs relevance negatives, for
  - the unconditioned CP model (--cp_checkpoint), which ignores the request, and
  - one or more text-conditioned models (--checkpoint name=path ...).
All models are scored on exactly the same examples.

Test pairs: --test_jsonl (e.g. data/pairs/title/pairs_title_test.jsonl.gz, the
team's shared test queries) or, without it, Polyvore titles of the test split.

Usage:
  python -m src.run.6_test_textcond --test_jsonl data/pairs/title/pairs_title_test.jsonl.gz \
      --cp_checkpoint <epoch_44.pth> --checkpoint v1=<textcond_v1/best.pth> v2=<textcond_v2_llm/best.pth> \
      --max_swap 2 --max_sim 0.75 --out_name pairs_title_test
"""
import json
import os
import pathlib
from argparse import ArgumentParser

import torch

from ..data.datasets import polyvore
from ..models.load import load_model
from ..models.text_cond_outfit_transformer import load_textcond
from ..textcond.common import ItemTable, encode_texts, load_titles, score_sets
from ..textcond.pairs import build_pairs, fixed_eval_set, load_jsonl_pairs, pair_metrics_by_kind

SRC_DIR = pathlib.Path(__file__).parent.parent.parent.absolute()
RESULT_DIR = SRC_DIR / 'results'


def parse_args():
    p = ArgumentParser()
    p.add_argument('--checkpoint', type=str, nargs='*', default=[],
                   help='text-conditioned models as name=path (a bare path is named "textcond")')
    p.add_argument('--cp_checkpoint', type=str, default=None, help='unconditioned CP model (baseline)')
    p.add_argument('--test_jsonl', type=str, default=None)
    p.add_argument('--titles_json', type=str, default=None, help='used only without --test_jsonl')
    p.add_argument('--split', type=str, default='test')
    p.add_argument('--polyvore_dir', type=str, default='./datasets/polyvore')
    p.add_argument('--polyvore_type', type=str, default='nondisjoint')
    p.add_argument('--clip_name', type=str, default='patrickjohncyh/fashion-clip')
    p.add_argument('--max_items', type=int, default=16)
    p.add_argument('--max_swap', type=int, default=None)
    p.add_argument('--max_sim', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_name', type=str, default='textcond_test')
    return p.parse_args()


def short(m):
    return {k: round(v, 4) for k, v in m.items() if k in ('auc_rel', 'auc_compat', 'auc_all', 'n_pairs')}


@torch.no_grad()
def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    table = ItemTable(polyvore.load_embedding_dict(args.polyvore_dir), device)
    if args.test_jsonl:
        ps = load_jsonl_pairs(args.test_jsonl, table, args.max_items)
    else:
        ps = build_pairs(args.split, args.polyvore_type, table, load_titles(args.titles_json))
    text = encode_texts(ps.texts, args.clip_name, device)
    t, idx, y, kinds, pids = fixed_eval_set(
        ps, table, seed=args.seed, max_items=args.max_items, all_pairs=args.test_jsonl is not None,
        max_swap=args.max_swap, q=text.float().cpu().numpy(), max_sim=args.max_sim)
    req_kinds = ps.pair_kind[pids] if ps.pair_kind is not None else None
    print(f'test: {len(set(ps.pair_outfit.tolist()))} outfits, {len(y)} examples '
          f'(max_swap={args.max_swap}, max_sim={args.max_sim})')

    result = {'test': args.test_jsonl or args.split, 'n_examples': len(y),
              'max_swap': args.max_swap, 'max_sim': args.max_sim, 'models': {}}
    if args.cp_checkpoint:
        cp = load_model(model_type='clip', checkpoint=args.cp_checkpoint).eval()
        s = score_sets(cp, table.emb, idx, None).float().cpu().numpy()
        result['models']['cp_no_request'] = pair_metrics_by_kind(s, kinds.numpy(), req_kinds)
        print('RESULT cp_no_request', short(result['models']['cp_no_request']['all']))
        del cp
    for spec in args.checkpoint:
        name, path = spec.split('=', 1) if '=' in spec else ('textcond', spec)
        tc = load_textcond(checkpoint=path, device=device).eval()
        s = score_sets(tc, table.emb, idx, text[t.to(device)]).float().cpu().numpy()
        result['models'][name] = pair_metrics_by_kind(s, kinds.numpy(), req_kinds)
        result['models'][name]['checkpoint'] = path
        print('RESULT', name, short(result['models'][name]['all']))
        del tc

    out = RESULT_DIR / args.out_name
    os.makedirs(out, exist_ok=True)
    with open(out / 'pairs_test.json', 'w') as f:
        json.dump(result, f, indent=2)
    print('saved to', out / 'pairs_test.json')


if __name__ == '__main__':
    main(parse_args())
