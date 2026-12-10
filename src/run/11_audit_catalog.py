"""Audit (and optionally clean) the retrieval catalog with FashionCLIP zero-shot labels.

The catalog is every test-split item, grouped by its Polyvore category, exactly as in
12_eval_systems.py. Each item image (precomputed FashionCLIP image embedding) is compared
with a set of text prompts: one product prompt per category, plus prompts for things that
are not a single product (a person wearing an outfit, a street-style photo, money, ...).

Flags
  non_product     total probability of the non-product prompts > --t_nonproduct
  wrong_category  probability of the item's own category < --t_label while another
                  category gets > --t_other
Outputs (in --out)
  audit_stats.json        counts per category and per flag
  exclude_items.json      flagged item ids, for 12_eval_systems.py --exclude_items
  audit_examples.html     random flagged and kept items, to check the flags by eye

Example (Colab):
  python -m src.run.11_audit_catalog --out <RES>/catalog_audit
"""
import argparse
import base64
import io
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

PRODUCT_PROMPTS = {
    'tops': 'a product photo of a top, shirt, blouse, t-shirt or sweater on a white background',
    'bottoms': 'a product photo of pants, jeans, shorts or a skirt on a white background',
    'all-body': 'a product photo of a dress or jumpsuit on a white background',
    'outerwear': 'a product photo of a jacket, coat or blazer on a white background',
    'shoes': 'a product photo of shoes, boots, sneakers or sandals on a white background',
    'bags': 'a product photo of a handbag, tote, clutch or backpack on a white background',
    'hats': 'a product photo of a hat or cap on a white background',
    'scarves': 'a product photo of a scarf on a white background',
    'sunglasses': 'a product photo of sunglasses on a white background',
    'jewellery': 'a product photo of jewelry, a necklace, earrings, ring or bracelet on a white background',
    'accessories': 'a product photo of a belt, watch, wallet or small accessory on a white background',
}
NON_PRODUCT_PROMPTS = {
    'person': 'a photo of a person wearing a full outfit',
    'street_style': 'a street style photo of a woman walking outside',
    'model_shot': 'a fashion model posing in a photo shoot',
    'money': 'a photo of money, banknotes or dollar bills',
    'text': 'an image of text, a quote or a logo',
    'interior': 'a photo of a room, furniture or home decor',
    'scenery': 'a photo of a landscape, city or sky',
    'food': 'a photo of food or drinks',
    'beauty': 'a photo of makeup, perfume or nail polish',
    'collage': 'a collage of many different clothes and accessories',
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/catalog_audit')
    p.add_argument('--polyvore_dir', default='./datasets/polyvore')
    p.add_argument('--polyvore_type', default='nondisjoint')
    p.add_argument('--clip_name', default='patrickjohncyh/fashion-clip')
    p.add_argument('--logit_scale', type=float, default=100.0)
    p.add_argument('--t_nonproduct', type=float, default=0.5)
    p.add_argument('--t_label', type=float, default=0.02)
    p.add_argument('--t_other', type=float, default=0.6)
    p.add_argument('--n_examples', type=int, default=48, help='images per group in the HTML sheet')
    p.add_argument('--no_html', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def classify(img, labels, text_emb, n_product, product_names, logit_scale, t_nonproduct, t_label, t_other):
    """img [N, 512] normalised; labels: list of category names; text_emb [P, 512] (products first).
    Returns per-item dicts with probabilities and flags."""
    probs = torch.softmax(logit_scale * img @ text_emb.T, dim=-1).cpu().numpy()
    out = []
    for i, lab in enumerate(labels):
        p = probs[i]
        p_prod, p_non = p[:n_product], p[n_product:]
        j = int(p_prod.argmax())
        p_lab = float(p_prod[product_names.index(lab)]) if lab in product_names else float('nan')
        flags = []
        if p_non.sum() > t_nonproduct:
            flags.append('non_product')
        elif lab in product_names and p_lab < t_label and p_prod[j] > t_other and product_names[j] != lab:
            flags.append('wrong_category')
        out.append({'p_label': p_lab, 'p_nonproduct': float(p_non.sum()), 'pred': product_names[j],
                    'nonproduct_top': int(p_non.argmax()), 'flags': flags})
    return out


def main(args):
    from datasets import load_dataset
    from ..data.datasets import polyvore
    from ..textcond.common import ItemTable, encode_texts
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    table = ItemTable(polyvore.load_embedding_dict(args.polyvore_dir), device)

    test = load_dataset('owj0421/polyvore-outfits', f'{args.polyvore_type}_default', split='test')
    rows, seen = [], set()
    for items in test['items']:
        for it in items:
            r = table.idx(it['item_id'])
            if r >= 0 and r not in seen:
                seen.add(r)
                rows.append(r)
    labels = [table.cat_name(r) for r in rows]
    print('catalog items:', len(rows), dict(Counter(labels)))

    product_names = list(PRODUCT_PROMPTS)
    non_names = list(NON_PRODUCT_PROMPTS)
    T = encode_texts(list(PRODUCT_PROMPTS.values()) + list(NON_PRODUCT_PROMPTS.values()), args.clip_name, device)
    img = table.img[torch.tensor(rows, device=device)]
    res = classify(img, labels, T, len(product_names), product_names, args.logit_scale,
                   args.t_nonproduct, args.t_label, args.t_other)

    stats = defaultdict(Counter)
    exclude = []
    for r, lab, x in zip(rows, labels, res):
        stats[lab]['total'] += 1
        for f in x['flags']:
            stats[lab][f] += 1
        if x['flags']:
            stats[lab]['excluded'] += 1
            exclude.append({'item_id': table.item_id(r), 'category': lab, 'flag': x['flags'][0],
                            'pred': x['pred'] if 'wrong_category' in x['flags'] else non_names[x['nonproduct_top']],
                            'p_label': round(x['p_label'], 4), 'p_nonproduct': round(x['p_nonproduct'], 4)})
    total = Counter()
    for c in stats.values():
        total.update(c)
    print(f'\n{"category":12s} {"items":>7s} {"non_product":>12s} {"wrong_cat":>10s} {"excluded":>9s}')
    for lab in sorted(stats, key=lambda c: -stats[c]['total']) + ['ALL']:
        c = total if lab == 'ALL' else stats[lab]
        n = c['total']
        print(f'{lab:12s} {n:7d} {c["non_product"]:6d} ({100 * c["non_product"] / n:4.1f}%) '
              f'{c["wrong_category"]:5d} ({100 * c["wrong_category"] / n:4.1f}%) {100 * c["excluded"] / n:7.1f}%')
    why = Counter(e['pred'] for e in exclude if e['flag'] == 'non_product')
    print('\nnon-product items, most likely prompt:', dict(why.most_common()))

    out = Path(args.out)
    os.makedirs(out, exist_ok=True)
    json.dump({k: dict(v) for k, v in stats.items()} | {'ALL': dict(total)}, open(out / 'audit_stats.json', 'w'), indent=1)
    json.dump({'thresholds': {'t_nonproduct': args.t_nonproduct, 't_label': args.t_label, 't_other': args.t_other},
               'items': exclude}, open(out / 'exclude_items.json', 'w'), indent=1)
    print(f'\n{len(exclude)} items flagged; saved', out / 'exclude_items.json')

    if args.no_html:
        return
    md = load_dataset('owj0421/polyvore')['data']
    norm = lambda x: str(int(x)) if str(x).strip().isdigit() else str(x).strip()
    md_idx = {norm(i): k for k, i in enumerate(md['item_id'])}
    rnd = random.Random(args.seed)
    flagged_ids = {norm(e['item_id']) for e in exclude}
    groups = {
        'non_product': [e for e in exclude if e['flag'] == 'non_product'],
        'wrong_category': [e for e in exclude if e['flag'] == 'wrong_category'],
        'kept (for comparison)': [{'item_id': table.item_id(r), 'category': lab, 'pred': '', 'p_label': x['p_label']}
                                  for r, lab, x in zip(rows, labels, res) if norm(table.item_id(r)) not in flagged_ids],
    }

    def thumb(item_id):
        m = md[md_idx[norm(item_id)]]
        im = m['image'].convert('RGB')
        im.thumbnail((160, 160))
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=75)
        return base64.b64encode(buf.getvalue()).decode(), m.get('url_name') or ''

    parts = ['<!DOCTYPE html><html><head><meta charset="utf-8"><title>Catalog audit</title><style>'
             'body{font-family:Arial,sans-serif;margin:20px}.g{display:flex;flex-wrap:wrap;gap:8px}'
             '.c{width:170px;font-size:11px;border:1px solid #ddd;padding:4px}.c img{width:160px;height:160px;object-fit:contain}'
             '</style></head><body><h1>Catalog audit</h1>']
    for name, items in groups.items():
        sample = rnd.sample(items, min(args.n_examples, len(items)))
        parts.append(f'<h2>{name}: {len(items)} items (showing {len(sample)})</h2><div class="g">')
        for e in sample:
            b64, title = thumb(e['item_id'])
            note = f"label: {e['category']}" + (f" | looks like: {e['pred']}" if e.get('pred') else '')
            parts.append(f'<div class="c"><img src="data:image/jpeg;base64,{b64}"><br>{note}<br>'
                         f'<span style="color:#666">{title[:60]}</span></div>')
        parts.append('</div>')
    parts.append('</body></html>')
    (out / 'audit_examples.html').write_text('\n'.join(parts), encoding='utf-8')
    print('saved', out / 'audit_examples.html')


if __name__ == '__main__':
    main(parse_args())
