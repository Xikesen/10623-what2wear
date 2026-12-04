"""What2Wear demo: one free-form request -> plan(s) -> M outfits of catalog items.

  python -m src.run.9_demo --request "a vintage casual look for an autumn date, with a brown jacket" \
      --selector_checkpoint <textcond best.pth> --save results/demo/autumn_date.png

Defaults: LoRA planner, 3 sampled plans (T = 0.7), text-conditioned selector,
catalog = every item with an embedding (--catalog test for the 47,854 test items).
Prints the plans and the chosen items, and saves an image grid (one row per outfit)
when --save is given. Several requests: --requests_file (one per line).
"""
import json
import os
import pathlib
from argparse import ArgumentParser

import torch

from ..data.datasets import polyvore
from ..models.load import load_model
from ..models.text_cond_outfit_transformer import load_textcond
from ..pipeline.planner import SYSTEM, Planner, parse_plan
from ..generator.flow_prior import generate_plan_queries, load_prior
from ..pipeline.system import Catalog, compose
from ..textcond.common import ItemTable, encode_texts, slot_sort_key

SRC_DIR = pathlib.Path(__file__).parent.parent.parent.absolute()


def parse_args():
    p = ArgumentParser()
    p.add_argument('--request', type=str, default=None)
    p.add_argument('--requests_file', type=str, default=None)
    p.add_argument('--planner', choices=['lora', 'prompted', 'none'], default='lora',
                   help='none = tops + bottoms + shoes retrieved with the request (B1-style)')
    p.add_argument('--adapter_dir', type=str, default='models/planner_lora_llm')
    p.add_argument('--system_prompt_file', type=str, default=None)
    p.add_argument('--n_plans', type=int, default=3)
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--selector', choices=['none', 'cp', 'textcond'], default='textcond')
    p.add_argument('--selector_checkpoint', type=str, default=None)
    p.add_argument('--query', choices=['text', 'gen', 'mix'], default='text',
                   help='retrieval query per slot: text embedding, generated image embedding, or both')
    p.add_argument('--generator_checkpoint', type=str, default=None)
    p.add_argument('--mix', type=float, default=0.5)
    p.add_argument('--gen_samples', type=int, default=1)
    p.add_argument('--gen_steps', type=int, default=25)
    p.add_argument('--guidance', type=float, default=1.0)
    p.add_argument('--gen_temp', type=float, default=1.0, help='generator noise temperature (< 1: less diverse)')
    p.add_argument('--catalog', choices=['all', 'test'], default='all')
    p.add_argument('--polyvore_dir', type=str, default='./datasets/polyvore')
    p.add_argument('--polyvore_type', type=str, default='nondisjoint')
    p.add_argument('--clip_name', type=str, default='patrickjohncyh/fashion-clip')
    p.add_argument('--M', type=int, default=3)
    p.add_argument('--N', type=int, default=10)
    p.add_argument('--N_small', type=int, default=3)
    p.add_argument('--max_combos', type=int, default=2000)
    p.add_argument('--beam', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--save', type=str, default=None, help='png path (with several requests: a folder)')
    return p.parse_args()


def item_name(item_id):
    md = polyvore.metadata_noimg
    i = _meta_idx(item_id)
    if i is None:
        return str(item_id)
    row = md[i]
    for k in ('url_name', 'title', 'description'):
        if k in row and row[k]:
            return str(row[k])[:60]
    return str(item_id)


_META = None


def _meta_idx(item_id):
    global _META
    if _META is None:
        _META = {polyvore.emb_key(k): v for k, v in polyvore.item_id2metadata_idx.items()}
    return _META.get(polyvore.emb_key(item_id))


def save_grid(request, outfits, path, size=180):
    from PIL import Image, ImageDraw
    rows = [[(s, iid) for s, iid in sorted(o.items(), key=lambda x: slot_sort_key(x[0]))] for o in outfits]
    ncol = max(len(r) for r in rows)
    W, H, top = ncol * size, len(rows) * (size + 34), 30
    canvas = Image.new('RGB', (W, H + top), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 8), request[:150], fill='black')
    for ri, r in enumerate(rows):
        for ci, (slot, iid) in enumerate(r):
            i = _meta_idx(iid)
            if i is None:
                continue
            img = polyvore.metadata[i]['image'].convert('RGB')
            img.thumbnail((size - 10, size - 10))
            x, y = ci * size + 5, top + ri * (size + 34)
            canvas.paste(img, (x, y))
            draw.text((x, y + size - 6), f'{slot}: {item_name(iid)[:26]}', fill='black')
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    canvas.save(path)
    print('saved', path)


@torch.no_grad()
def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.requests_file:
        requests = [l.strip() for l in open(args.requests_file, encoding='utf-8') if l.strip()]
    elif args.request:
        requests = [args.request]
    else:
        raise ValueError('give --request or --requests_file')

    # 1. Plans
    if args.planner == 'none':
        plans_per_req = [[{s: None for s in ('tops', 'bottoms', 'shoes')}] for _ in requests]
    else:
        system = open(args.system_prompt_file).read().strip() if args.system_prompt_file else SYSTEM
        planner = Planner(adapter_dir=args.adapter_dir if args.planner == 'lora' else None,
                          system_prompt=system, device=device)
        n = args.n_plans if args.temperature > 0 else 1
        raw = planner.generate(requests, n_samples=n, temperature=args.temperature, seed=args.seed)
        plans_per_req = [[parse_plan(t)[0] for t in texts] for texts in raw]
        del planner
        torch.cuda.empty_cache() if device == 'cuda' else None

    # 2. Catalog, text embeddings, selector
    table = ItemTable(polyvore.load_embedding_dict(args.polyvore_dir), device)
    if args.catalog == 'test':
        from datasets import load_dataset
        test = load_dataset('owj0421/polyvore-outfits', f'{args.polyvore_type}_default', split='test')
        ids = (it['item_id'] for row in test for it in row['items'])
    else:
        ids = (table.item_id(r) for r in range(len(table.keys)))
    catalog = Catalog(table, ids, device)
    texts = sorted(set(requests) | {d for ps in plans_per_req for p in ps for d in p.values() if d})
    E = encode_texts(texts, args.clip_name, device)
    emb = {t: E[i] for i, t in enumerate(texts)}
    selector = None
    if args.selector == 'cp':
        selector = load_model(model_type='clip', checkpoint=args.selector_checkpoint).eval()
    elif args.selector == 'textcond':
        selector = load_textcond(checkpoint=args.selector_checkpoint, device=device).eval()
    prior = load_prior(args.generator_checkpoint, device) if args.query != 'text' else None

    # 3. Outfits
    results = []
    for ri, (req, plans) in enumerate(zip(requests, plans_per_req)):
        q = emb[req]
        kept = [p for p in plans if p] or [{s: None for s in ('tops', 'bottoms', 'shoes')}]
        plan_embs = [{s: (emb[d] if d else q) for s, d in p.items()} for p in kept]
        if prior is not None:
            gen = generate_plan_queries(prior, q, [{s: (emb[d] if d else None) for s, d in p.items()} for p in kept],
                                        args.gen_samples, args.gen_steps, args.guidance, seed=args.seed + ri,
                                        temperature=args.gen_temp)
            text_plans, plan_embs = plan_embs, []
            for si in range(args.gen_samples):
                for pi, tp in enumerate(text_plans):
                    g = gen[pi][si]
                    plan_embs.append({s: (tp[s] if s not in g else g[s] if args.query == 'gen' else
                                          torch.nn.functional.normalize(args.mix * g[s] + (1 - args.mix) * tp[s], dim=0))
                                      for s in tp})
        outfits, scores, _ = compose(plan_embs, q, catalog, table, args.selector, selector, M=args.M,
                                     N=args.N, N_small=args.N_small, max_combos=args.max_combos, beam=args.beam)
        named = [{s: table.item_id(r) for s, r in o.items()} for o in outfits]
        print(f'\n=== {req}')
        for pi, p in enumerate(plans):
            print(f'  plan {pi + 1}: ' + '; '.join(f'{s}: {d}' for s, d in p.items()))
        for oi, (o, sc) in enumerate(zip(named, scores)):
            sc_txt = '' if sc is None else f' (selector {sc:.3f})'
            print(f'  outfit {oi + 1}{sc_txt}:')
            for s, iid in sorted(o.items(), key=lambda x: slot_sort_key(x[0])):
                print(f'    {s:12s} {iid}  {item_name(iid)}')
        results.append({'request': req, 'plans': plans, 'outfits': named, 'selector': scores})
        if args.save:
            path = args.save if len(requests) == 1 else os.path.join(args.save, f'{ri:03d}.png')
            save_grid(req, named, path)

    if args.save:
        base = args.save if len(requests) > 1 else os.path.dirname(args.save) or '.'
        os.makedirs(base, exist_ok=True)
        with open(os.path.join(base, 'demo_outfits.json'), 'w') as f:
            json.dump(results, f, indent=2)


if __name__ == '__main__':
    main(parse_args())
