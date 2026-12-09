"""Build the English outfit browser straight from evaluation results (e.g. the cleaned-catalog runs).

For each request, one column per method shows that method's first outfit (the one a user would
see first), with the judge score under the method name. Images come from the Polyvore metadata
on Hugging Face, so run it in Colab. No human ratings are shown (they were collected on the raw
catalog).

Example (Colab):
  python src/run/make_showcase_from_results.py --results_dir <RES> \
      --methods B1_clean=B1 B2_clean=B2 B2_CP_clean=B3 Full_clean=Ours \
      --out <RES>/human_eval/showcase_clean.html
By default all 150 human-written requests are included; --queries_json limits it to a list;
--source all --random 200 --seed 0 takes a random sample of 200 from all 2,000 test requests.
"""
import argparse
import importlib.util
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--results_dir', required=True)
    p.add_argument('--methods', nargs='+', default=['B1_clean=B1', 'B2_clean=B2', 'B2_CP_clean=B3', 'Full_clean=Ours'],
                   help='results folder name (without final_) = label, in display order')
    p.add_argument('--queries_json', default=None, help='optional list of requests (e.g. data/human_eval/human_eval_queries.json)')
    p.add_argument('--source', default='human', help='which requests to show when --queries_json is not given; "all" for every request')
    p.add_argument('--random', type=int, default=0, help='if > 0, randomly sample this many of the selected requests')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    p.add_argument('--thumb', type=int, default=220)
    p.add_argument('--quality', type=int, default=80)
    p.add_argument('--mock_images', action='store_true')
    return p.parse_args()


def main(a):
    show = load_module('show', HERE / 'make_showcase_page.py')
    build = load_module('build', HERE / '9_build_human_eval.py')
    methods = [m.split('=', 1) for m in a.methods]

    recs = {}
    for name, _ in methods:
        path = Path(a.results_dir) / f'final_{name}' / 'per_query.jsonl'
        assert path.exists(), f'missing {path}'
        recs[name] = {r['id']: r for r in map(json.loads, open(path))}
    first = recs[methods[0][0]]

    fine = {}
    hq = ROOT / 'data/human_eval/human_eval_queries.json'
    if hq.exists():
        fine = {q['id']: q['category'] for q in json.load(open(hq))}
    if a.queries_json:
        ids = [q['id'] for q in json.load(open(a.queries_json))]
    else:
        ids = [i for i, r in first.items() if a.source == 'all' or r.get('source') == a.source]
    ids = [i for i in ids if all(i in recs[n] for n, _ in methods)]
    if a.random and a.random < len(ids):
        ids = random.Random(a.seed).sample(ids, a.random)
        print(f'randomly sampled {len(ids)} requests (seed {a.seed})')

    load = build.image_loader(a.mock_images)
    images, names, queries = {}, {}, []
    for qid in ids:
        outfits, cols, sig_of = {}, [], {}
        for name, lab in methods:
            r = recs[name][qid]
            pairs = sorted(zip(r['slots'], r['outfits'][0]),
                           key=lambda t: build.SLOT_ORDER.index(t[0]) if t[0] in build.SLOT_ORDER else 99)
            items = []
            for sl, iid in pairs:
                iid = build.norm_id(iid)
                if iid not in images:
                    img, nm = load(iid)
                    images[iid] = build.to_b64(img, a.thumb, a.quality)
                    names[iid] = nm
                items.append({'slot': sl, 'img': iid, 'name': names[iid]})
            outfits[lab] = items
            sig_of[lab] = tuple((x['slot'], x['img']) for x in items)
            judge = r.get('judge')
            cols.append({'method': lab, 'oid': lab, 'judge': judge[0] if isinstance(judge, list) and judge else None})
        for c in cols:
            c['same_as'] = [d['method'] for d in cols if d is not c and sig_of[d['method']] == sig_of[c['method']]]
        src = first[qid].get('source') or ''
        cat = fine.get(qid) or first[qid].get('kind') or ''
        cat = f'{src} · {cat}' if src and cat else (src or cat)
        queries.append({'qid': qid, 'request': first[qid]['request'], 'category': cat, 'category_zh': None,
                        'cols': cols, 'ratings': [], 'outfits': outfits})

    payload = {'methods': [l for _, l in methods], 'slot_order': build.SLOT_ORDER, 'queries': queries,
               'images': images, 'n_raters': 0}
    html = show.TEMPLATE.replace('__DATA__', json.dumps(payload, ensure_ascii=False).replace('</', '<\\/'))
    html = html.replace('<title>What2Wear outfit browser</title>', '<title>What2Wear outfit browser (cleaned catalog)</title>')
    html = html.replace('<span class="title">What2Wear outfit browser</span>',
                        '<span class="title">What2Wear outfit browser · cleaned catalog</span>')
    html = html.replace('w2w_showcase_stars', 'w2w_showcase_stars_' + Path(a.out).stem)   # separate starred lists per page
    Path(a.out).write_text(html, encoding='utf-8')
    print(f'{len(queries)} requests, methods {payload["methods"]}, {len(images)} images, '
          f'{Path(a.out).stat().st_size / 1e6:.1f} MB; saved {a.out}')


if __name__ == '__main__':
    main(parse_args())
