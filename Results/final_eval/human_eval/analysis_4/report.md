# Human evaluation (3 raters: Coco, Xin yu, Ziyue; 50 queries)

## Overall

| system | mean rank (95% CI) | ranked best | match rate (95% CI) |
|---|---|---|---|
| Full | 2.17 (2.03-2.32) | 29% | 96% (92-99) |
| B2_CP | 2.24 (2.08-2.39) | 29% | 97% (95-99) |
| B2 | 2.39 (2.22-2.56) | 26% | 91% (86-95) |
| B1 | 3.20 (3.01-3.40) | 21% | 61% (51-71) |

Friedman test: chi2 = 35.94, p = 7.7e-08 (n = 50 queries)
Kendall's W (rater agreement on rankings): mean 0.44, median 0.42 over 50 queries
Fleiss' kappa (agreement on 'does not fit' flags): 0.34
Median time per screen: 32 s

## Win rate (row ranked above column; ties = 0.5)

| | B1 | B2 | B2_CP | Full |
|---|---|---|---|---|
| B1 | - | 0.28 | 0.26 | 0.26 |
| B2 | 0.72 | - | 0.47 | 0.43 |
| B2_CP | 0.74 | 0.53 | - | 0.49 |
| Full | 0.74 | 0.57 | 0.51 | - |

## Wilcoxon signed-rank on per-query mean ranks (Holm-corrected)

| pair | mean rank diff (a - b) | p | p (Holm) |
|---|---|---|---|
| B1 vs B2 | +0.81 | 4.22e-05 | 0.000169 |
| B1 vs B2_CP | +0.96 | 4.28e-06 | 2.14e-05 |
| B1 vs Full | +1.02 | 1.33e-06 | 8.01e-06 |
| B2 vs B2_CP | +0.15 | 0.255 | 0.509 |
| B2 vs Full | +0.22 | 0.0779 | 0.234 |
| B2_CP vs Full | +0.07 | 0.407 | 0.509 |

## By category (mean rank / match rate)

| category | n | B1 | B2 | B2_CP | Full | Friedman p |
|---|---|---|---|---|---|---|
| anchor | 8 | 3.08 / 42% | 2.46 / 88% | 2.21 / 96% | 2.25 / 96% | 0.4 |
| color | 8 | 3.23 / 67% | 2.35 / 83% | 2.54 / 100% | 1.88 / 100% | 0.0029 |
| daily | 8 | 3.54 / 54% | 2.21 / 96% | 2.29 / 96% | 1.96 / 96% | 0.0032 |
| formal | 9 | 3.26 / 52% | 2.22 / 89% | 2.13 / 93% | 2.39 / 89% | 0.11 |
| style | 9 | 3.19 / 74% | 2.48 / 96% | 2.30 / 100% | 2.04 / 100% | 0.013 |
| weather | 8 | 2.88 / 79% | 2.62 / 92% | 1.98 / 100% | 2.52 / 96% | 0.21 |

Per-category tests use 8-9 queries each, so treat them as descriptive.