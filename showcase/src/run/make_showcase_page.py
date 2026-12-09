"""Build an un-blinded browsing page from the human-eval page, for picking poster examples.

Uses the outfits and images already inside human_eval.html (nothing is regenerated) and the
answer key, and shows, for every request, one column per method with its name. If rating files
are given, each column also shows the raters' ranks among the shown methods and how many
raters flagged it as not fitting the request.

Example (Colab):
  python src/run/make_showcase_page.py --page <RES>/human_eval/human_eval.html \
      --key <RES>/human_eval/human_eval_key.json \
      --ratings <RES>/human_eval/ratings/*.json \
      --methods B1=B1 B2=B2 B2_CP=B3 Full=Ours \
      --out <RES>/human_eval/showcase.html
"""
import argparse
import json
from pathlib import Path

START, END = 'const EVAL = ', ';\nconst SLOT_ZH'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--page', required=True)
    p.add_argument('--key', required=True)
    p.add_argument('--ratings', nargs='*', default=[])
    p.add_argument('--methods', nargs='+', default=['B1=B1', 'B2=B2', 'B2_CP=B3', 'Full=Ours'],
                   help='system_in_key=label shown on the page, in display order')
    p.add_argument('--out', required=True)
    return p.parse_args()


def ranks_among(outfit_ranks, outfit_systems, shown):
    """Re-rank only the outfits that contain a shown system; systems sharing an outfit share its rank."""
    keep = [o for o in sorted(outfit_ranks, key=outfit_ranks.get) if any(s in shown for s in outfit_systems[o])]
    out = {}
    for k, o in enumerate(keep, 1):
        for s in outfit_systems[o]:
            if s in shown:
                out[s] = k
    return out


def main(a):
    old = Path(a.page).read_text(encoding='utf-8')
    i = old.index(START) + len(START)
    data = json.loads(old[i:old.index(END, i)])
    key = json.load(open(a.key))
    methods = [m.split('=', 1) for m in a.methods]
    shown = [s for s, _ in methods]
    label = dict(methods)

    ratings = []
    for f in a.ratings:
        d = json.load(open(f))
        ratings.append((d.get('rater') or Path(f).stem, d['ratings']))

    queries = []
    for q in data['queries']:
        kq = key['queries'][q['qid']]
        sys_of = kq['outfits']                               # oid -> [systems]
        oid_of = {s: o for o, ss in sys_of.items() for s in ss}
        cols = []
        for s in shown:
            o = oid_of[s]
            same = [label[x] for x in sys_of[o] if x != s and x in label]
            cols.append({'method': label[s], 'oid': o, 'same_as': same})
        per_rater = []
        for name, rr in ratings:
            r = rr.get(q['qid'])
            if not r or r.get('skipped') or len(r.get('ranks', {})) != len(sys_of):
                continue
            rk = ranks_among(r['ranks'], sys_of, set(shown))
            per_rater.append({'rater': name, 'ranks': {label[s]: rk[s] for s in shown},
                              'flag': [label[s] for s in shown if oid_of[s] in r.get('unsuitable', [])]})
        queries.append({'qid': q['qid'], 'request': q['request'], 'category': kq.get('category'),
                        'category_zh': kq.get('category_zh'), 'cols': cols, 'ratings': per_rater,
                        'outfits': {o['oid']: o['items'] for o in q['outfits']}})
    payload = {'methods': [l for _, l in methods], 'slot_order': data['slot_order'],
               'queries': queries, 'images': data['images'], 'n_raters': len(ratings)}
    html = TEMPLATE.replace('__DATA__', json.dumps(payload, ensure_ascii=False).replace('</', '<\\/'))
    Path(a.out).write_text(html, encoding='utf-8')
    print(f'{len(queries)} requests, methods {payload["methods"]}, {len(ratings)} rating files; saved {a.out}')


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>What2Wear outfit browser</title>
<style>
:root{--ink:#1f2328;--muted:#656d76;--line:#d0d7de;--bg:#f6f8fa;--accent:#0b5cad;--warn:#b42318}
*{box-sizing:border-box} body{margin:0;font-family:-apple-system,"Segoe UI",Arial,sans-serif;color:var(--ink)}
header{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:10px 20px;border-bottom:1px solid var(--line);background:var(--bg)}
header .title{font-weight:600;margin-right:8px} select,button{font-size:14px;padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:pointer}
button.primary{background:var(--accent);color:#fff;border-color:var(--accent)} button.star.on{background:#fff4ce;border-color:#d4a72c}
main{max-width:1200px;margin:0 auto;padding:14px 20px 40px}
.request{font-size:21px;line-height:1.35;margin:4px 0 14px;padding:12px 16px;border-left:4px solid var(--accent);background:var(--bg)}
.request small{display:block;font-size:13px;color:var(--muted);margin-bottom:4px}
.grid{display:grid;gap:10px} .lab{font-size:13px;color:var(--muted);display:flex;align-items:center;justify-content:flex-end;padding-right:4px}
.colhead{text-align:center;font-weight:700;font-size:17px;padding:4px 0} .colhead small{display:block;font-weight:400;font-size:12px;color:var(--muted)}
.cell{border:1px solid var(--line);border-radius:6px;height:165px;display:flex;align-items:center;justify-content:center;overflow:hidden;background:#fff}
.cell img{max-width:100%;max-height:100%;object-fit:contain} .cell.empty{color:var(--muted);font-size:12px;background:var(--bg)}
.score{border:1px solid var(--line);border-radius:6px;padding:7px;text-align:center;background:var(--bg);font-size:13px;line-height:1.5}
.score b{font-size:16px} .score .flag{color:var(--warn)} .best{outline:2px solid var(--accent)}
.nav{display:flex;gap:10px;justify-content:space-between;align-items:center;margin-top:16px} .hint{color:var(--muted);font-size:13px}
textarea{width:100%;height:70px;font-family:monospace;font-size:13px;margin-top:8px}
</style></head><body>
<header>
  <span class="title">What2Wear outfit browser</span>
  <label>Category <select id="cat"></select></label>
  <label>Sort <select id="sort">
    <option value="default">Default order</option>
    <option value="ours">Best human rank for Ours first</option>
    <option value="gap">Largest lead of Ours over B3 first</option>
    <option value="b1">Worst human rank for B1 first</option>
  </select></label>
  <label><input type="checkbox" id="staronly"> Starred only</label>
  <span class="hint" id="pos" style="margin-left:auto"></span>
</header>
<main id="app"></main>
<script>
const D = __DATA__;
const SLOT = {'tops':'Top','bottoms':'Bottom','all-body':'Dress','outerwear':'Outerwear','shoes':'Shoes','bags':'Bag','hats':'Hat','scarves':'Scarf','sunglasses':'Sunglasses','jewellery':'Jewellery','accessories':'Accessory'};
let stars = new Set(); try { stars = new Set(JSON.parse(localStorage.getItem('w2w_showcase_stars') || '[]')); } catch (e) {}
const saveStars = () => { try { localStorage.setItem('w2w_showcase_stars', JSON.stringify([...stars])); } catch (e) {} };
function el(t, a, ...k) { const e = document.createElement(t); for (const [x, v] of Object.entries(a || {})) { if (x === 'class') e.className = v; else if (x.startsWith('on')) e[x] = v; else e.setAttribute(x, v); } for (const c of k) e.append(c); return e; }
function meanRank(q, m) { const v = q.ratings.map(r => r.ranks[m]).filter(x => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; }
const cats = [...new Set(D.queries.map(q => q.category))];
const catSel = document.getElementById('cat');
catSel.append(el('option', { value: '' }, 'All'));
for (const c of cats) catSel.append(el('option', { value: c }, c));
let list = [], pos = 0;
function rebuild(keepQid) {
  const c = catSel.value, s = document.getElementById('sort').value, only = document.getElementById('staronly').checked;
  list = D.queries.filter(q => (!c || q.category === c) && (!only || stars.has(q.qid)));
  const mr = (q, m) => meanRank(q, m) ?? 99;
  if (s === 'ours') list.sort((a, b) => mr(a, 'Ours') - mr(b, 'Ours'));
  if (s === 'gap') list.sort((a, b) => (mr(a, 'Ours') - mr(a, 'B3')) - (mr(b, 'Ours') - mr(b, 'B3')));
  if (s === 'b1') list.sort((a, b) => mr(b, 'B1') - mr(a, 'B1'));
  pos = keepQid ? Math.max(0, list.findIndex(q => q.qid === keepQid)) : 0;
  show();
}
function show() {
  const app = document.getElementById('app'); app.innerHTML = '';
  document.getElementById('pos').textContent = list.length ? `Request ${pos + 1} of ${list.length} · ${stars.size} starred` : 'No requests match';
  if (!list.length) return;
  const q = list[pos], n = q.cols.length;
  app.append(el('div', { class: 'request' }, el('small', {}, `${q.qid} · ${q.category}`), q.request));
  const slots = D.slot_order.filter(s => q.cols.some(c => q.outfits[c.oid].some(it => it.slot === s)));
  const grid = el('div', { class: 'grid' }); grid.style.gridTemplateColumns = `60px repeat(${n}, minmax(120px, 1fr))`;
  grid.append(el('div', {}));
  const means = q.cols.map(c => meanRank(q, c.method));
  const bestMean = Math.min(...means.filter(x => x != null));
  for (const c of q.cols) grid.append(el('div', { class: 'colhead' }, c.method, c.same_as.length ? el('small', {}, 'same as ' + c.same_as.join(', ')) : '', c.judge != null ? el('small', {}, 'judge ' + c.judge.toFixed(2)) : ''));
  for (const s of slots) {
    grid.append(el('div', { class: 'lab' }, SLOT[s] || s));
    for (const c of q.cols) {
      const it = q.outfits[c.oid].find(x => x.slot === s);
      if (!it) { grid.append(el('div', { class: 'cell empty' }, 'none')); continue; }
      const img = el('img', { src: 'data:image/jpeg;base64,' + D.images[it.img] }); if (it.name) img.title = it.name;
      grid.append(el('div', { class: 'cell' }, img));
    }
  }
  if (q.ratings.length) {
    grid.append(el('div', { class: 'lab' }, 'Human'));
    q.cols.forEach((c, i) => {
      const per = q.ratings.map(r => r.ranks[c.method]).join(' / ');
      const fl = q.ratings.filter(r => r.flag.includes(c.method)).length;
      const box = el('div', { class: 'score' + (means[i] === bestMean ? ' best' : '') },
        el('div', {}, 'Mean rank ', el('b', {}, means[i] == null ? '—' : means[i].toFixed(2))),
        el('div', {}, 'Raters: ' + per),
        el('div', { class: fl ? 'flag' : '' }, `Flagged unsuitable: ${fl} / ${q.ratings.length}`));
      grid.append(box);
    });
  }
  app.append(grid);
  const star = el('button', { class: 'star' + (stars.has(q.qid) ? ' on' : ''), onclick: () => { stars.has(q.qid) ? stars.delete(q.qid) : stars.add(q.qid); saveStars(); show(); } }, stars.has(q.qid) ? '★ Starred' : '☆ Star as candidate');
  const prev = el('button', { onclick: () => { if (pos > 0) { pos--; show(); } } }, 'Previous'); if (pos === 0) prev.disabled = true;
  const next = el('button', { class: 'primary', onclick: () => { if (pos < list.length - 1) { pos++; show(); } } }, 'Skip / Next'); if (pos === list.length - 1) next.disabled = true;
  const ta = el('textarea', { readonly: '' }); ta.value = JSON.stringify([...stars]);
  app.append(el('div', { class: 'nav' }, prev, el('span', {}, star), next));
  app.append(el('div', { class: 'hint', style: 'margin-top:14px' }, `Ranks are re-ranked among these ${n} methods (1 = best); the blue box marks the best mean rank. Starred request ids (copy them to make high-resolution figures):`), ta);
  window.scrollTo(0, 0);
}
catSel.onchange = () => rebuild(); document.getElementById('sort').onchange = () => rebuild(); document.getElementById('staronly').onchange = () => rebuild();
document.addEventListener('keydown', e => { if (e.target.tagName === 'SELECT') return; if (e.key === 'ArrowRight' && pos < list.length - 1) { pos++; show(); } if (e.key === 'ArrowLeft' && pos > 0) { pos--; show(); } });
if (!D.n_raters) document.getElementById('sort').parentElement.style.display = 'none';
rebuild();
</script></body></html>'''

if __name__ == '__main__':
    main(parse_args())
