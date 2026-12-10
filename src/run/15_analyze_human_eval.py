"""Analyse the human ratings collected with human_eval.html.

Inputs: the key written by 14_build_human_eval.py and one JSON file per rater.
Outputs (in --out): report.md, summary.json, mean_rank.csv, winrate.csv, by_category.csv, long.csv

Metrics
  mean rank       average rank per system (1 = best); 95% CI by bootstrapping queries
  match rate      share of ratings where the outfit was NOT flagged "does not fit the request"
  win rate        P(row system ranked above column system), ties count 0.5
  Friedman        per-query mean ranks over raters, systems as treatments
  Wilcoxon        signed-rank test on per-query mean ranks for every pair, Holm-corrected
  Kendall's W     agreement of the raters' rankings, per query (tie-corrected), then averaged
  Fleiss' kappa   agreement on the "does not fit" flags
Systems that gave the same outfit share one column on the page; they get the average
of the ranks they jointly occupy (e.g. two systems sharing rank 2 of 4 both get 2.5 of 5).

Example:
  python -m src.run.15_analyze_human_eval --key <dir>/human_eval_key.json \
      --ratings <dir>/ratings/*.json --out <dir>/analysis
"""
import argparse
import csv
import itertools
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--key', required=True)
    p.add_argument('--ratings', nargs='+', required=True)
    p.add_argument('--out', default='results/human_eval/analysis')
    p.add_argument('--boot', type=int, default=2000)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def system_ranks(outfit_ranks, outfit_systems):
    """Outfit ranks among merged columns -> ranks over all systems (mid-ranks for shared outfits)."""
    out, start = {}, 1
    for oid in sorted(outfit_ranks, key=lambda o: outfit_ranks[o]):
        syss = outfit_systems[oid]
        mid = start + (len(syss) - 1) / 2
        for s in syss:
            out[s] = mid
        start += len(syss)
    return out


def load_long(key, files):
    systems = key['systems']
    rows, raters = [], []
    for path in files:
        d = json.load(open(path))
        rater = d.get('rater') or Path(path).stem
        if d.get('version') != key.get('version'):
            print(f'warning: {path} has version {d.get("version")}, key has {key.get("version")}')
        if rater in raters:
            print(f'warning: rater {rater} appears twice; keeping both files as separate raters')
            rater = f'{rater}_{len(raters)}'
        raters.append(rater)
        n_ok = 0
        for qid, r in d['ratings'].items():
            kq = key['queries'].get(qid)
            if kq is None:
                continue
            oids = list(kq['outfits'])
            ranks = {o: r['ranks'].get(o) for o in oids}
            if any(not isinstance(v, int) for v in ranks.values()) or sorted(ranks.values()) != list(range(1, len(oids) + 1)):
                continue
            n_ok += 1
            sr = system_ranks(ranks, kq['outfits'])
            flagged = set(r.get('unsuitable', []))
            for oid, syss in kq['outfits'].items():
                for s in syss:
                    rows.append({'rater': rater, 'qid': qid, 'category': kq['category'], 'system': s,
                                 'rank': sr[s], 'match': 0 if oid in flagged else 1,
                                 'shared': len(syss) > 1, 'seconds': r.get('seconds')})
        print(f'{rater}: {n_ok} complete queries ({path})')
    assert set(r['system'] for r in rows) <= set(systems)
    return rows, raters


def holm(pvals):
    order = np.argsort(pvals)
    m, adj, running = len(pvals), np.empty(len(pvals)), 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj


def kendall_w(mat):
    """mat: raters x items rank matrix (mid-ranks allowed). Tie-corrected Kendall's W."""
    m, n = mat.shape
    if m < 2 or n < 2:
        return np.nan
    R = mat.sum(0)
    S = ((R - R.mean()) ** 2).sum()
    T = 0.0
    for row in mat:
        _, cnt = np.unique(row, return_counts=True)
        T += (cnt ** 3 - cnt).sum()
    denom = m ** 2 * (n ** 3 - n) - m * T
    return 12 * S / denom if denom > 0 else np.nan


def fleiss_kappa(counts):
    """counts: items x 2 array of (n not flagged, n flagged); same number of raters per item."""
    counts = np.asarray(counts, float)
    if len(counts) == 0:
        return np.nan
    n = counts.sum(1)[0]
    if n < 2:
        return np.nan
    p = counts.sum(0) / counts.sum()
    P_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p ** 2).sum()
    return (P_bar - P_e) / (1 - P_e) if P_e < 1 else np.nan


def per_query_means(rows, systems, field):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r['qid']][r['system']].append(r[field])
    qids = sorted(q for q in by if all(s in by[q] for s in systems))
    return qids, np.array([[np.mean(by[q][s]) for s in systems] for q in qids])


def boot_ci(mat, rng, B):
    """mat: queries x systems; CI of the column means over resampled queries."""
    if len(mat) < 2:
        return np.full((mat.shape[1], 2), np.nan)
    idx = rng.integers(0, len(mat), size=(B, len(mat)))
    means = mat[idx].mean(1)
    return np.percentile(means, [2.5, 97.5], axis=0).T


def analyse(rows, systems, rng, B):
    qids, R = per_query_means(rows, systems, 'rank')
    _, M = per_query_means(rows, systems, 'match')
    res = {'n_queries': len(qids), 'n_ratings': len({(r['rater'], r['qid']) for r in rows})}
    ci_r, ci_m = boot_ci(R, rng, B), boot_ci(M, rng, B)
    res['systems'] = {s: {'mean_rank': float(R[:, i].mean()) if len(R) else np.nan,
                          'mean_rank_ci': ci_r[i].tolist(),
                          'match_rate': float(M[:, i].mean()) if len(M) else np.nan,
                          'match_rate_ci': ci_m[i].tolist(),
                          'best_pct': float(np.mean([r['rank'] <= 1.5 for r in rows if r['system'] == s]))}
                      for i, s in enumerate(systems)}
    if len(qids) >= 2 and len(systems) >= 3:
        try:
            chi, p = stats.friedmanchisquare(*[R[:, i] for i in range(len(systems))])
            res['friedman'] = {'chi2': float(chi), 'p': float(p), 'n': len(qids)}
        except ValueError as e:
            res['friedman'] = {'error': str(e)}
    return res, qids, R


def main(args):
    key = json.load(open(args.key))
    systems = key['systems']
    rows, raters = load_long(key, args.ratings)
    assert rows, 'no complete ratings found'
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    os.makedirs(out, exist_ok=True)

    overall, qids, R = analyse(rows, systems, rng, args.boot)
    overall['raters'] = raters

    # pairwise win rate over individual (rater, query) ratings
    rank_of = {(r['rater'], r['qid'], r['system']): r['rank'] for r in rows}
    pairs_rq = sorted({(r['rater'], r['qid']) for r in rows})
    win = np.full((len(systems), len(systems)), np.nan)
    for i, a in enumerate(systems):
        for j, b in enumerate(systems):
            if i != j:
                v = [1.0 if rank_of[(x, q, a)] < rank_of[(x, q, b)] else 0.5 if rank_of[(x, q, a)] == rank_of[(x, q, b)] else 0.0
                     for x, q in pairs_rq]
                win[i, j] = np.mean(v)
    overall['win_rate'] = {a: {b: (None if i == j else float(win[i, j])) for j, b in enumerate(systems)} for i, a in enumerate(systems)}

    # Wilcoxon signed-rank on per-query mean ranks, Holm-corrected
    tests = []
    for i, j in itertools.combinations(range(len(systems)), 2):
        d = R[:, i] - R[:, j]
        if len(d) < 2 or np.allclose(d, 0):
            tests.append({'a': systems[i], 'b': systems[j], 'stat': np.nan, 'p': 1.0})
            continue
        st = stats.wilcoxon(R[:, i], R[:, j])
        tests.append({'a': systems[i], 'b': systems[j], 'stat': float(st.statistic), 'p': float(st.pvalue),
                      'mean_diff': float(d.mean())})
    adj = holm(np.array([t['p'] for t in tests]))
    for t, a in zip(tests, adj):
        t['p_holm'] = float(a)
    overall['wilcoxon'] = tests

    # agreement
    by_q = defaultdict(dict)
    for r in rows:
        by_q[r['qid']].setdefault(r['rater'], {})[r['system']] = r
    ws, flag_counts = [], []
    for q, d in by_q.items():
        rs = [x for x in d if len(d[x]) == len(systems)]
        if len(rs) >= 2:
            ws.append(kendall_w(np.array([[d[x][s]['rank'] for s in systems] for x in rs])))
        if len(rs) == len(raters) and len(raters) >= 2:
            for s in systems:
                f = sum(1 - d[x][s]['match'] for x in rs)
                flag_counts.append([len(rs) - f, f])
    ws = [w for w in ws if not np.isnan(w)]
    overall['kendall_w'] = {'mean': float(np.mean(ws)) if ws else None, 'median': float(np.median(ws)) if ws else None,
                            'n_queries': len(ws)}
    overall['fleiss_kappa_flags'] = None if not flag_counts else float(fleiss_kappa(flag_counts))
    secs = [r['seconds'] for r in rows if r['system'] == systems[0] and r['seconds']]
    overall['median_seconds_per_screen'] = float(np.median(secs)) if secs else None
    overall['shared_outfit_pct'] = {s: float(np.mean([r['shared'] for r in rows if r['system'] == s])) for s in systems}

    # per category
    cats = sorted({r['category'] for r in rows})
    by_cat = {}
    for c in cats:
        res, _, _ = analyse([r for r in rows if r['category'] == c], systems, rng, args.boot)
        by_cat[c] = res

    summary = {'overall': overall, 'by_category': by_cat}
    json.dump(summary, open(out / 'summary.json', 'w'), indent=1, default=float)

    with open(out / 'long.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / 'mean_rank.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['system', 'mean_rank', 'ci_lo', 'ci_hi', 'match_rate', 'match_ci_lo', 'match_ci_hi', 'best_pct'])
        for s in systems:
            v = overall['systems'][s]
            w.writerow([s, v['mean_rank'], *v['mean_rank_ci'], v['match_rate'], *v['match_rate_ci'], v['best_pct']])
    with open(out / 'winrate.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['row beats column'] + systems)
        for i, a in enumerate(systems):
            w.writerow([a] + ['' if i == j else round(win[i, j], 4) for j in range(len(systems))])
    with open(out / 'by_category.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['category', 'n_queries', 'system', 'mean_rank', 'match_rate', 'friedman_p'])
        for c, res in by_cat.items():
            for s in systems:
                w.writerow([c, res['n_queries'], s, res['systems'][s]['mean_rank'], res['systems'][s]['match_rate'],
                            res.get('friedman', {}).get('p')])

    # markdown report
    L = [f'# Human evaluation ({len(raters)} raters: {", ".join(raters)}; {overall["n_queries"]} queries)', '']
    L += ['## Overall', '', '| system | mean rank (95% CI) | ranked best | match rate (95% CI) |', '|---|---|---|---|']
    for s in sorted(systems, key=lambda s: overall['systems'][s]['mean_rank']):
        v = overall['systems'][s]
        L.append(f'| {s} | {v["mean_rank"]:.2f} ({v["mean_rank_ci"][0]:.2f}-{v["mean_rank_ci"][1]:.2f}) | '
                 f'{100 * v["best_pct"]:.0f}% | {100 * v["match_rate"]:.0f}% ({100 * v["match_rate_ci"][0]:.0f}-{100 * v["match_rate_ci"][1]:.0f}) |')
    fr = overall.get('friedman', {})
    if 'p' in fr:
        L += ['', f'Friedman test: chi2 = {fr["chi2"]:.2f}, p = {fr["p"]:.2g} (n = {fr["n"]} queries)']
    kw = overall['kendall_w']
    if kw['mean'] is not None:
        L.append(f"Kendall's W (rater agreement on rankings): mean {kw['mean']:.2f}, median {kw['median']:.2f} over {kw['n_queries']} queries")
    if overall['fleiss_kappa_flags'] is not None:
        L.append(f"Fleiss' kappa (agreement on 'does not fit' flags): {overall['fleiss_kappa_flags']:.2f}")
    if overall['median_seconds_per_screen']:
        L.append(f"Median time per screen: {overall['median_seconds_per_screen']:.0f} s")
    L += ['', '## Win rate (row ranked above column; ties = 0.5)', '', '| | ' + ' | '.join(systems) + ' |',
          '|---' * (len(systems) + 1) + '|']
    for i, a in enumerate(systems):
        L.append(f'| {a} | ' + ' | '.join('-' if i == j else f'{win[i, j]:.2f}' for j in range(len(systems))) + ' |')
    L += ['', '## Wilcoxon signed-rank on per-query mean ranks (Holm-corrected)', '',
          '| pair | mean rank diff (a - b) | p | p (Holm) |', '|---|---|---|---|']
    for t in tests:
        md = t.get('mean_diff', 0.0)
        L.append(f'| {t["a"]} vs {t["b"]} | {md:+.2f} | {t["p"]:.3g} | {t["p_holm"]:.3g} |')
    L += ['', '## By category (mean rank / match rate)', '', '| category | n | ' + ' | '.join(systems) + ' | Friedman p |',
          '|---' * (len(systems) + 3) + '|']
    for c, res in by_cat.items():
        cells = [f'{res["systems"][s]["mean_rank"]:.2f} / {100 * res["systems"][s]["match_rate"]:.0f}%' for s in systems]
        p = res.get('friedman', {}).get('p')
        L.append(f'| {c} | {res["n_queries"]} | ' + ' | '.join(cells) + f' | {"" if p is None else f"{p:.2g}"} |')
    L += ['', 'Per-category tests use 8-9 queries each, so treat them as descriptive.']
    report = '\n'.join(L)
    (out / 'report.md').write_text(report)
    print(report)
    print('\nsaved to', out)


if __name__ == '__main__':
    main(parse_args())
