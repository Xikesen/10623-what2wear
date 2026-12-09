# Final evaluation

Four pipelines on the 2,000-request test set (`data/test/test_2000_v2.jsonl.gz`: 150 hand-written
and 1,850 LLM-written requests). Every pipeline returns M = 3 outfits per request with fixed slots
(tops, bottoms, shoes, bags), and every outfit is graded by the seed-7 judge, which no pipeline uses.

| Name | Results folder | Pipeline |
|---|---|---|
| B1 | `final_B1*` | request -> FashionCLIP |
| B2 | `final_B2*` | request -> Qwen2.5-3B-Instruct planner (prompted) -> FashionCLIP |
| B3 | `final_B2_CP*` | planner -> FashionCLIP top-10 per slot -> original OutfitTransformer (CP model) |
| Ours | `final_Full*` | planner -> FashionCLIP top-10 per slot -> text-conditioned OutfitTransformer |

Folders ending in `_clean` use the cleaned catalog: 2,227 test-split items that `12_audit_catalog.py`
flags as non-product images or as the wrong category are removed, leaving 45,627 items
(`data/catalog_audit/exclude_items.json`). The table below uses them. Folders without the suffix use
the raw catalog; their first outfits were shown to the human raters. `final_B3` is the earlier B3
(request -> FashionCLIP -> CP model), which the raters also saw; it is left out of the comparison.

## Results

|      |   judge compat. |   CLIP score |   validity (%) |   diversity |   off-target (%) |   latency (s) |   human win rate |   human rank |   fits request (%) |
|:-----|----------------:|-------------:|---------------:|------------:|-----------------:|--------------:|-----------------:|-------------:|-------------------:|
| B1   |           0.438 |        0.27  |            100 |       0.369 |            87.85 |         0.002 |            0.268 |        3.197 |             61.333 |
| B2   |           0.175 |        0.192 |            100 |       0.24  |            19.7  |         0.182 |            0.537 |        2.39  |             90.667 |
| B3   |           0.597 |        0.194 |            100 |       0.092 |            11.6  |         0.215 |            0.587 |        2.24  |             97.333 |
| Ours |           0.49  |        0.2   |            100 |       0.078 |            12.55 |         0.222 |            0.609 |        2.173 |             96     |

- **judge compat.**: mean judge score of the returned outfits. It favours CP-style selectors (B3).
- **CLIP score**: mean FashionCLIP similarity between the request and the returned item images. It favours B1, which retrieves with the request itself.
- **validity**: share of outfits with a valid slot set.
- **diversity**: mean pairwise distance between the M outfits of a request.
- **off-target (%)**: share of requests whose outfits (raw catalog) contain an item that FashionCLIP flags as non-product or wrong category (`13_flag_queries.py`).
- **latency (s)**: seconds per request, including about 0.18 s for the planner where one is used.
- **human win rate / human rank / fits request (%)**: 50 requests, 3 raters (Ziyue, Xinyu, Coco), blinded rating page (`9_build_human_eval.py`). Raters ranked the first outfit of five pipelines (the four above and the earlier B3); the earlier B3 is removed and the ranks recomputed (`human_eval/analysis_4`). Win rate is the mean pairwise win rate against the other three pipelines; fits request is the share of screens where the rater marked the outfit as fitting the request.

Recall@10 and slot hit are not reported: the ground truth of the LLM-written requests is unreliable,
and the hand-written requests have none.

## How to rerun

`final_eval_colab.ipynb` (Colab) runs every step from the team Drive: embeddings, CP replication and
FITB, judge, text-conditioned selector, the four pipelines on both catalogs, off-target flags, the
human-evaluation analysis, figures and `final_table.csv`. Results already on Drive are reused; set
`RERUN = True` to recompute them.

Checkpoints are not in git. They are on the team Drive: `midway_outputs/ziyue_outputs/checkpoints/`
(judge seed 7, CIR model, text-conditioned selector v1) and
`midway_outputs/checkpoints/compatibility_clip_seed42/` (CP model).

## Scripts

| Script | Purpose |
|---|---|
| `src/run/7_eval_systems.py` | one pipeline on the test set, all automatic metrics (`--exclude_items` for the cleaned catalog) |
| `src/run/8_generate_plans.py` | planner plans for the test requests |
| `src/run/9_build_human_eval.py` | blinded rating page and answer key |
| `src/run/10_analyze_human_eval.py` | ranks, win rates, Friedman / Wilcoxon-Holm tests, rater agreement |
| `src/run/12_audit_catalog.py` | FashionCLIP zero-shot audit of the catalog, writes the exclude list |
| `src/run/13_flag_queries.py` | off-target rate |
| `showcase/` | un-blinded page with method names, used to pick poster examples |

These steps 7-13 are separate from the end-to-end scripts with the same numbers (`7_plan.py`,
`8_pipeline_eval.py`, `9_demo.py`, `10_train_generator.py`). `5_rerank_eval.py`, `6_train_textcond.py`,
`6_test_textcond.py` and `src/textcond/pairs.py` gain options for the request-pair files
(`--queries_jsonl`, `--train_jsonl`, `--test_jsonl`); the old arguments still work.
