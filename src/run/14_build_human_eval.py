"""Build the blinded human-evaluation page.

For each selected query, take the first (best) outfit of every system from
results/final_<system>/per_query.jsonl, merge identical outfits, and write
  <out>/human_eval.html       one self-contained page (thumbnails embedded) for the raters
  <out>/human_eval_key.json   which system produced which outfit (keep this away from raters)
  <out>/human_eval_preview.csv one row per query and system, for checking

Example (Colab):
  python -m src.run.14_build_human_eval --results_dir <Drive>/results \
      --systems B1,B2,B1_CP,B3,Full --out <Drive>/results/human_eval
B1_CP is the earlier B3 (B1 pools reranked by the CP model), which the raters also saw.
Keep this system order: it fixes the outfit ids o0..o4 that the rating files refer to.
"""
import argparse
import base64
import csv
import io
import json
import os
from collections import OrderedDict
from pathlib import Path

SLOT_ORDER = ['all-body', 'tops', 'bottoms', 'outerwear', 'shoes', 'bags',
              'hats', 'scarves', 'sunglasses', 'jewellery', 'accessories']
ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--results_dir', default='results')
    p.add_argument('--systems', default='B1,B2,B1_CP,B3,Full')
    p.add_argument('--queries', default=str(ROOT / 'data/human_eval/human_eval_queries.json'))
    p.add_argument('--template', default=str(ROOT / 'data/human_eval/page_template.html'))
    p.add_argument('--out', default='results/human_eval')
    p.add_argument('--version', default='v1', help='change this if you rebuild the page with different outfits')
    p.add_argument('--thumb', type=int, default=220, help='longest side of each thumbnail in pixels')
    p.add_argument('--quality', type=int, default=80)
    p.add_argument('--mock_images', action='store_true', help='draw placeholder images (for testing without the dataset)')
    return p.parse_args()


def norm_id(x):
    s = str(x).strip()
    return str(int(s)) if s.isdigit() else s


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def image_loader(mock):
    if mock:
        from PIL import Image, ImageDraw

        def load(item_id):
            h = int(norm_id(item_id)) if norm_id(item_id).isdigit() else hash(item_id)
            img = Image.new('RGB', (300, 300), ((h * 37) % 200 + 30, (h * 91) % 200 + 30, (h * 53) % 200 + 30))
            ImageDraw.Draw(img).text((20, 140), str(item_id), fill=(255, 255, 255))
            return img, f'mock item {item_id}'
        return load

    from datasets import load_dataset
    md = load_dataset('owj0421/polyvore')['data']
    idx = {norm_id(i): k for k, i in enumerate(md['item_id'])}

    def load(item_id):
        row = md[idx[norm_id(item_id)]]
        img = row['image']
        if img.mode != 'RGB':
            img = img.convert('RGB')
        return img, row.get('url_name') or ''
    return load


def to_b64(img, size, quality):
    img = img.copy()
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def main(args):
    systems = [s.strip() for s in args.systems.split(',') if s.strip()]
    queries = json.load(open(args.queries))
    wanted = {q['id'] for q in queries}

    per_sys = {}
    for s in systems:
        path = Path(args.results_dir) / f'final_{s}' / 'per_query.jsonl'
        assert path.exists(), f'missing {path} (run 12_eval_systems.py with --name {s} first)'
        per_sys[s] = {r['id']: r for r in read_jsonl(path) if r['id'] in wanted}
        missing = wanted - set(per_sys[s])
        assert not missing, f'{s}: {len(missing)} selected queries have no result, e.g. {sorted(missing)[:3]}'

    load = image_loader(args.mock_images)
    images, names = {}, {}
    page_queries, key, preview = [], {'systems': systems, 'version': args.version, 'queries': {}}, []
    n_merged = 0
    for q in queries:
        qid = q['id']
        groups = OrderedDict()            # outfit signature -> list of systems
        items_of = {}
        for s in systems:
            r = per_sys[s][qid]
            outfit = r['outfits'][0]
            pairs = sorted(zip(r['slots'], outfit), key=lambda t: SLOT_ORDER.index(t[0]) if t[0] in SLOT_ORDER else 99)
            sig = tuple((sl, norm_id(i)) for sl, i in pairs)
            groups.setdefault(sig, []).append(s)
            items_of[sig] = pairs
            preview.append({'id': qid, 'category': q['category'], 'request': q['request'], 'system': s,
                            **{sl: i for sl, i in pairs}})
        n_merged += len(systems) - len(groups)
        outfits, kq = [], {}
        for k, (sig, syss) in enumerate(groups.items()):
            oid = f'o{k}'
            kq[oid] = syss
            its = []
            for sl, item in items_of[sig]:
                iid = norm_id(item)
                if iid not in images:
                    img, name = load(iid)
                    images[iid] = to_b64(img, args.thumb, args.quality)
                    names[iid] = name
                its.append({'slot': sl, 'img': iid, 'name': names[iid]})
            outfits.append({'oid': oid, 'items': its})
        page_queries.append({'qid': qid, 'request': q['request'], 'outfits': outfits})
        key['queries'][qid] = {'category': q['category'], 'category_zh': q.get('category_zh'),
                               'request': q['request'], 'outfits': kq}

    data = {'version': args.version, 'slot_order': SLOT_ORDER, 'queries': page_queries, 'images': images}
    blob = json.dumps(data, ensure_ascii=False).replace('</', '<\\/')
    html = open(args.template, encoding='utf-8').read().replace('__EVAL_DATA__', blob)
    out = Path(args.out)
    os.makedirs(out, exist_ok=True)
    (out / 'human_eval.html').write_text(html, encoding='utf-8')
    json.dump(key, open(out / 'human_eval_key.json', 'w'), indent=1, ensure_ascii=False)
    slots = [s for s in SLOT_ORDER if any(s in r for r in preview)]
    with open(out / 'human_eval_preview.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'category', 'request', 'system'] + slots)
        w.writeheader()
        w.writerows(preview)

    cols = [len(v['outfits']) for v in key['queries'].values()]
    print(f'queries: {len(page_queries)}, systems: {systems}')
    print(f'identical outfits merged: {n_merged}; columns per screen: min {min(cols)}, max {max(cols)}')
    print(f'images: {len(images)}, page size: {os.path.getsize(out / "human_eval.html") / 1e6:.1f} MB')
    print('saved', out / 'human_eval.html', 'and', out / 'human_eval_key.json')


if __name__ == '__main__':
    main(parse_args())
