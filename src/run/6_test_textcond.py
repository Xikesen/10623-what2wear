"""Pairwise test of the text-conditioned selector on held-out (test) outfits.

For every test outfit with a usable title: one positive (title, outfit), one
compatibility negative (same title, items swapped) and one relevance negative
(title, another outfit), with a fixed seed. Reports AUC vs all negatives, vs
compatibility negatives and vs relevance negatives, for
  - the text-conditioned model (--checkpoint), and
  - the unconditioned CP model (--cp_checkpoint), which ignores the request.

Usage:
  python -m src.run.6_test_textcond --checkpoint checkpoints/textcond_v1/best.pth \
      --cp_checkpoint checkpoints/compatibility_clip_seed42/epoch_44.pth \
      --titles_json polyvore_outfit_titles.json --out_name textcond_v1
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
from ..textcond.pairs import build_pairs, fixed_eval_set, pair_metrics

SRC_DIR = pathlib.Path(__file__).parent.parent.parent.absolute()
RESULT_DIR = SRC_DIR / 'results'


def parse_args():
    p = ArgumentParser()
    p.add_argument('--checkpoint', type=str, default=None, help='text-conditioned model')
    p.add_argument('--cp_checkpoint', type=str, default=None, help='unconditioned CP model (baseline)')
    p.add_argument('--titles_json', type=str, required=True)
    p.add_argument('--split', type=str, default='test')
    p.add_argument('--polyvore_dir', type=str, default='./datasets/polyvore')
    p.add_argument('--polyvore_type', type=str, default='nondisjoint')
    p.add_argument('--clip_name', type=str, default='patrickjohncyh/fashion-clip')
    p.add_argument('--max_items', type=int, default=16)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_name', type=str, default='textcond_test')
    return p.parse_args()


@torch.no_grad()
def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    table = ItemTable(polyvore.load_embedding_dict(args.polyvore_dir), device)
    ps = build_pairs(args.split, args.polyvore_type, table, load_titles(args.titles_json))
    text = encode_texts(ps.texts, args.clip_name, device)
    t, idx, y, kinds = fixed_eval_set(ps, table, seed=args.seed, max_items=args.max_items)
    print(f'{args.split}: {len(ps.outfits)} outfits with a usable title, {len(y)} examples')

    result = {'split': args.split, 'n_outfits': len(ps.outfits)}
    if args.cp_checkpoint:
        cp = load_model(model_type='clip', checkpoint=args.cp_checkpoint).eval()
        s = score_sets(cp, table.emb, idx, None).float().cpu().numpy()
        result['cp_no_request'] = pair_metrics(s, kinds.numpy())
        result['cp_checkpoint'] = args.cp_checkpoint
        print('CP model (ignores request):', result['cp_no_request'])
        del cp
    if args.checkpoint:
        tc = load_textcond(checkpoint=args.checkpoint, device=device).eval()
        s = score_sets(tc, table.emb, idx, text[t.to(device)]).float().cpu().numpy()
        result['text_conditioned'] = pair_metrics(s, kinds.numpy())
        result['checkpoint'] = args.checkpoint
        print('Text-conditioned model:', result['text_conditioned'])

    out = RESULT_DIR / args.out_name
    os.makedirs(out, exist_ok=True)
    with open(out / f'pairs_{args.split}.json', 'w') as f:
        json.dump(result, f, indent=2)
    print('saved to', out / f'pairs_{args.split}.json')


if __name__ == '__main__':
    main(parse_args())
