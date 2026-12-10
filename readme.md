# What2Wear: Language-Guided Generation and Retrieval of Compatible Outfits

10-623 Generative AI course project (Fall 2026) by Coco Zhang, Ziyue Sheng and Xinyu Wu.

What2Wear turns a request such as *"a vintage casual look for an autumn date, with a brown jacket"* into several complete, mutually compatible outfits made of real catalog items from Polyvore Outfits.

```
request ─► LLM planner ─► FashionCLIP (frozen) ─► text-conditioned OutfitTransformer ─► top-M outfits
           Qwen2.5 + LoRA    top-N items per slot    compatibility + relevance
           one description
           per slot
```

1. **LLM outfit planner** (generative component): writes one product-style description per slot (`shoes: brown suede chelsea boots`).
2. **Candidate pools**: FashionCLIP retrieves the top-N catalog items for each description.
3. **Text-conditioned selector**: an OutfitTransformer with an extra request token scores combinations for compatibility and relevance.

The selector is built on our replication of OutfitTransformer ([Sarkar et al., WACV 2023](https://arxiv.org/abs/2204.04812)), using the open-source implementation by Wonjun Oh ([owj0421/outfit-transformer](https://github.com/owj0421/outfit-transformer)).

## Status (updated Dec 10 2026)

| Part | Status |
|---|---|
| FashionCLIP item embeddings (251,008 items) | Done |
| OutfitTransformer compatibility (CP) replication | Done |
| Baseline B1: zero-shot FashionCLIP retrieval | Done |
| Component tests: prompted planner, CP model as selector | Done |
| Judge model (second CP model, seed 7) | Done (Ziyue) |
| CIR model and FITB | Done (Ziyue) |
| Text-conditioned selector and baseline B3 (CP rerank) | Done (Ziyue) |
| Main comparison: B1 vs. B3 vs. text-conditioned selector | Done (Ziyue) |
| Request-plan training pairs (61,929, LLM-written requests) | Done (Xinyu) |
| LoRA planner (Qwen2.5-3B) and B2 (prompted planner) | Done (Xinyu) |
| Request-outfit pairs in this repository (`data/pairs/`) | Done (Xinyu) |
| 150 hand-written test requests (`data/pairs/human/outfit_requests.txt`) | Done (Ziyue) |
| Full pipeline code: planner -> FashionCLIP pools -> selector (`src/pipeline`, steps 7-9) | Done (code); LoRA planner smoke test on real requests OK |
| Final evaluation: B1, B2, B3, Ours on 2,000 test requests, cleaned catalog (steps 10-13) | Done (Ziyue) |
| Human evaluation: 50 requests, 3 raters (steps 14-15) | Done (all) |
| Side experiment, not in the final report: flow-matching outfit prior (`src/generator`, step 16) | Trained on Colab (Coco) |

### Replication (Polyvore nondisjoint test)

| Model | CP AUC | FITB (%) | Training |
|---|---|---|---|
| Paper | 0.93 | 67.10 | |
| Original repository, CLIP | 0.95 | 69.24 | |
| Ours, 10 epochs (pilot) | 0.856 | 51.7\* | 0.23 A100-h |
| Ours, 50 epochs (best epoch 44) | **0.943** | 64.3\* | 1.2 A100-h |
| Ours, seed 7 (judge, best epoch 46) | 0.942 | | 3.8 T4-h |
| Ours, CIR model (best epoch 6) | | 65.8 | 0.4 L4-h |

\*Scored with the CP model: we pick the candidate whose completed outfit the CP model scores highest. The repository's FITB uses a separately trained retrieval (CIR) model; our CIR model (warm-started from the CP checkpoint) reaches 65.8%. The seed-7 model matches the replication within 0.001 AUC, so the replication is stable across seeds.

### Baseline B1 and component tests

B1 on 2,000 titled test outfits (M = 3 outfits per query):

| Recall@10 | Slot hit | CLIP score | Judge compat. | Valid | Diversity | Latency |
|---|---|---|---|---|---|---|
| 0.034 | 0.008 | 0.256 | 0.343 | 83.3% | 0.456 | 0.013 s/query |

The judge here is the replicated CP model; B1 does not use it to select items.

- **Prompted planner** (Qwen2.5-3B-Instruct, not fine-tuned): valid plans for 3 of 10 requests.
- **CP model as selector**: a real test outfit hidden among 625 candidates is ranked first 16% of the time and in the top 10 42% of the time (median rank 15.5; random 313).

### Text-conditioned selector (after midway)

The selector adds one request token, `W q + t_req`, to the replicated OutfitTransformer (`W` initialised as `[I; I]`, `t_req = 0`, all other weights from the CP checkpoint). It is trained for 10 epochs with focal loss on positives (50%), compatibility negatives (25%, same-category item swaps) and relevance negatives (25%, another outfit), using filtered titles of training outfits as requests (52,808 outfits, 6,812 distinct titles). The best epoch is 9.

**Does the request token read the request?** Pairwise test AUC on 9,908 test outfits with a usable title:

| Model | Relevance | Compatibility | All |
|---|---|---|---|
| CP model (no request) | 0.497 | 0.871 | 0.684 |
| Text-conditioned selector | **0.771** | 0.854 | **0.813** |

The CP model is at chance on relevance negatives; the request token raises relevance AUC to 0.771 (0.569 at the warm start, so the gain is learned) for a 0.017 loss in compatibility AUC.

**Main comparison** on 2,000 test titles (M = 3, oracle slot set, 47,854-item test catalog). All rows share B1's top-10 FashionCLIP pools per slot (3 for small accessories), so Recall@10 is 3.4% and valid outfits 83.3% for every row. All rows are graded by the seed-7 judge, which no system uses for selection (it gives B1 0.357, vs. 0.343 from the replicated CP model in the midway table). Latency excludes the judge and is measured on a T4.

| System | Judge compat. | CLIP score | GT in outfit 1 | GT in any of M | Diversity | s/query |
|---|---|---|---|---|---|---|
| B1 zero-shot | 0.357 | **0.256** | **0.76%** | **1.66%** | **0.456** | 0.002 |
| B3 CP rerank | **0.800** | 0.246 | 0.67% | 0.99% | 0.152 | 0.098 |
| Text-conditioned selector | 0.723 | 0.247 | 0.72% | 1.02% | 0.124 | 0.119 |

This midway B3 reranks B1's pools; in the final evaluation it is called B1_CP, and B3 reranks the planner's pools instead.

Joint selection raises judge compatibility from 0.357 to 0.72-0.80, so the first half of our hypothesis holds. The request token does not yet add relevance once the pools are filtered by FashionCLIP: the selector's CLIP score and ground-truth hits are within 0.001 and 0.05 points of B3 (not tested for significance), and it gives up 0.077 judge compatibility. Likely reasons: training relevance negatives are much easier than choosing among 10 already-relevant items; the judge shares B3's architecture, data and objective; and titles are short and often shared. Both rerankers also return near-duplicate outfits (diversity 0.15 and 0.12 vs. 0.46 for B1). Next steps: harder relevance negatives (outfits retrieved for the same title) and a diversity penalty across the M outfits.

### LoRA planner (after midway)

Polyvore has no user requests, so each training pair keeps a real outfit as the target and only writes the request side: item names are cleaned (brands, prices and URL codes removed), then Qwen2.5-7B-Instruct writes three requests per outfit (occasion, style, and one naming an item), which are filtered and de-duplicated. This gives 61,929 training and 6,057 validation pairs. The planner is Qwen2.5-3B-Instruct with LoRA (r = 16, alpha = 32, dropout 0.05, all attention and MLP projections, 29.9M trainable parameters), trained for 1 epoch (1,935 steps, lr 2e-4, effective batch 32) in 85 minutes on one A100 40 GB. The adapter is in `models/planner_lora_llm/`; the full report is `Results/planner/planner_progress.html`.

On 500 validation requests (the system samples at T = 0.7):

| | B2 (prompted) | LoRA, greedy | LoRA, T = 0.7 | LoRA, T = 1.0 |
|---|---|---|---|---|
| Valid plans | 9.4% | 100% | 100% | 99.8% |
| Slots per plan (real outfits: 4.91) | 8.86 | 5.04 | 5.08 | 4.98 |
| Dress together with top or bottom | 80.2% | 0% | 0% | 0% |
| Slot precision / recall | 0.51 / 0.88 | 0.76 / 0.79 | 0.74 / 0.77 | 0.73 / 0.74 |
| Slot F1 | 0.61 | 0.77 | 0.74 | 0.72 |
| Distinct item descriptions | | 0.18\* | 0.74 | 0.88 |
| Anchor item kept (148 requests naming an item) | 83% | 93% | 89% | |

\*Measured on 1,000 held-out test outfits: greedy decoding repeats an average item ("black white striped crop top" in 516 plans), so the system samples at T = 0.7.

Known limits: requests that name several items, formal occasions (Polyvore outfits are young and casual), and a few product names that survive cleaning. Retrieval metrics for B2 and the planner (plans -> FashionCLIP -> Recall@10, judge compatibility) are next.

## Final evaluation (Dec 2026)

Four pipelines (B1, B2, B3, Ours) on 2,000 test requests with the cleaned catalog, plus a human
evaluation with 3 raters. Pipelines, metric definitions and how to rerun:
[Results/final_eval/README.md](Results/final_eval/README.md). Notebook: `final_eval_colab.ipynb`.

|      |   judge compat. |   CLIP score |   validity (%) |   diversity |   off-target (%) |   latency (s) |   human win rate |   human rank |   fits request (%) |
|:-----|----------------:|-------------:|---------------:|------------:|-----------------:|--------------:|-----------------:|-------------:|-------------------:|
| B1   |           0.438 |        0.27  |            100 |       0.369 |            87.85 |         0.002 |            0.268 |        3.197 |             61.333 |
| B2   |           0.175 |        0.192 |            100 |       0.24  |            19.7  |         0.182 |            0.537 |        2.39  |             90.667 |
| B3   |           0.597 |        0.194 |            100 |       0.092 |            11.6  |         0.215 |            0.587 |        2.24  |             97.333 |
| Ours |           0.49  |        0.2   |            100 |       0.078 |            12.55 |         0.222 |            0.609 |        2.173 |             96     |

## Repository layout

```
midway_colab_A100.ipynb          Colab notebook for all midway runs (with outputs)
final_pipeline_colab.ipynb       Colab notebook: full pipeline, end-to-end table, ablations, demo images,
                                 and the outfit-prior side experiment (last section)
final_eval_colab.ipynb           Colab notebook: final evaluation (four pipelines) and human evaluation
models/planner_lora_llm/         LoRA adapter of the planner (Qwen2.5-3B-Instruct), train args, eval summaries
data/pairs/                      request -> outfit training pairs (LLM-written requests), 150 hand-written requests
data/test/                       the 2,000 test requests and the planner plans of the final evaluation
data/catalog_audit/              items removed from the cleaned catalog
data/human_eval/                 requests and page template of the human evaluation
Results/final_eval/              final evaluation: metrics, off-target flags, human ratings and analysis
Results/planner/                 planner progress report and training loss curve
Results/Test/
  model_tests.ipynb              component tests, first run (NERSC)
  model_tests_colab.ipynb        component tests rerun on Colab with our CP checkpoint
src/
  run/
    1_generate_clip_embeddings.py   precompute FashionCLIP item embeddings
    2_train_compatibility.py        train the CP model
    2_test_compatibility.py         CP AUC on the test split
    2_test_fitb_cp.py               FITB accuracy using the CP model        (new)
    3_train_complementary.py        train the CIR model
    3_test_complementary.py         FITB accuracy using the CIR model
    4_baseline_b1.py                baseline B1 and its metrics              (new)
    5_rerank_eval.py                main comparison: B1, B3, text-conditioned selector  (new)
    6_train_textcond.py             train the text-conditioned selector      (new)
    6_test_textcond.py              pairwise relevance / compatibility AUCs  (new)
    7_plan.py                       full pipeline 1/2: planner (LoRA or prompted) writes plans for the queries
    8_pipeline_eval.py              full pipeline 2/2: plans -> FashionCLIP pools -> selector -> metrics
    9_demo.py                       one request -> outfits, printed and saved as an image grid
    10_generate_plans.py            final evaluation: planner plans for the 2,000 test requests
    11_audit_catalog.py             final evaluation: FashionCLIP audit of the catalog (exclude list)
    12_eval_systems.py              final evaluation: one pipeline (B1 / B2 / B3 / Full), all automatic metrics
    13_flag_queries.py              final evaluation: off-target rate
    14_build_human_eval.py          human evaluation: blinded rating page and answer key
    15_analyze_human_eval.py        human evaluation: ranks, win rates, significance tests
    16_train_generator.py           side experiment: train the outfit prior (flow matching or regression)
  textcond/                         request-outfit pairs, fast batched scoring (new; see its README)
  pipeline/                         planner (prompt, plan parser, Qwen + LoRA) and the end-to-end composition
  generator/                        side experiment: outfit prior (request + planned slots -> image embeddings)
  data/      Polyvore datasets (Hugging Face mirror) and collate functions
  models/    OutfitTransformer, its CLIP variant, and the text-conditioned selector
  demo/      Gradio demo from the original repository
  utils/     helpers; rename_systems.py renames final-evaluation results written before Dec 10
  evaluation/
```

## How to run

The simplest way is the Colab notebook `midway_colab_A100.ipynb` (A100 runtime). It syncs this repository from Google Drive, then runs each step below and backs up embeddings, checkpoints and results to Drive.

To run the scripts directly (from the repository root, on a GPU):

```bash
# 1. Item embeddings (downloads owj0421/polyvore, about 2.2 GB, on first use)
python -m src.run.1_generate_clip_embeddings --batch_sz_per_gpu 256 --n_workers_per_gpu 8

# 2. Train the CP model; checkpoints go to checkpoints/compatibility_clip_<project_name>/
python -m src.run.2_train_compatibility --n_epochs 50 --seed 42 --project_name seed42 --n_workers_per_gpu 8

# 3. Evaluate the best checkpoint (see best.json in the checkpoint folder)
python -m src.run.2_test_compatibility --checkpoint checkpoints/compatibility_clip_seed42/epoch_44.pth
python -m src.run.2_test_fitb_cp      --checkpoint checkpoints/compatibility_clip_seed42/epoch_44.pth

# 4. Baseline B1
python -m src.run.4_baseline_b1 --titles_json polyvore_outfit_titles.json \
    --judge_checkpoint checkpoints/compatibility_clip_seed42/epoch_44.pth --n_queries 2000

# 5. Judge model: a second CP model with another seed, used only for grading
python -m src.run.2_train_compatibility --n_epochs 50 --seed 7 --project_name judge_seed7 --n_workers_per_gpu 2

# 6. CIR model (warm-started from the CP checkpoint) and FITB
python -m src.run.3_train_complementary --checkpoint checkpoints/compatibility_clip_seed42/epoch_44.pth \
    --n_epochs 20 --project_name seed42 --n_workers_per_gpu 8
python -m src.run.3_test_complementary --checkpoint checkpoints/complementary_clip_seed42/epoch_6.pth

# 7. Text-conditioned selector: train, then pairwise test AUCs
python -m src.run.6_train_textcond --cp_checkpoint checkpoints/compatibility_clip_seed42/epoch_44.pth \
    --titles_json polyvore_outfit_titles.json --n_epochs 10 --project_name v1
python -m src.run.6_test_textcond --checkpoint checkpoints/textcond_v1/best.pth \
    --cp_checkpoint checkpoints/compatibility_clip_seed42/epoch_44.pth \
    --titles_json polyvore_outfit_titles.json --out_name textcond_v1

# 8. Main comparison: --selector none (B1), cp (B3) or textcond
JUDGE=checkpoints/compatibility_clip_judge_seed7/epoch_46.pth
python -m src.run.5_rerank_eval --selector none --judge_checkpoint $JUDGE --titles_json polyvore_outfit_titles.json
python -m src.run.5_rerank_eval --selector cp --selector_checkpoint checkpoints/compatibility_clip_seed42/epoch_44.pth \
    --judge_checkpoint $JUDGE --titles_json polyvore_outfit_titles.json
python -m src.run.5_rerank_eval --selector textcond --selector_checkpoint checkpoints/textcond_v1/best.pth \
    --judge_checkpoint $JUDGE --titles_json polyvore_outfit_titles.json

# 9. Full pipeline (pip install peft). Plans are written once, then reused for every selector.
python -m src.run.7_plan --planner lora --adapter_dir models/planner_lora_llm \
    --titles_json polyvore_outfit_titles.json --n_samples 3 --temperature 0.7 --out_name lora_t07_s3
python -m src.run.8_pipeline_eval --plans results/plans/lora_t07_s3.jsonl --n_plans 1 \
    --selector textcond --selector_checkpoint checkpoints/textcond_v1/best.pth \
    --judge_checkpoint $JUDGE --out_name e2e_full
# Sanity check: oracle slots reproduce 5_rerank_eval.py (here the B3 row)
python -m src.run.8_pipeline_eval --slots oracle --titles_json polyvore_outfit_titles.json --selector cp \
    --selector_checkpoint checkpoints/compatibility_clip_seed42/epoch_44.pth --judge_checkpoint $JUDGE --out_name check_oracle_cp

# 10. Demo
python -m src.run.9_demo --request "a vintage casual look for an autumn date, with a brown jacket" \
    --selector_checkpoint checkpoints/textcond_v1/best.pth --save results/demo/autumn_date.png

# 11. Final evaluation and human evaluation (scripts 10-15): see Results/final_eval/README.md
python -m src.run.12_eval_systems --name B3_clean --queries_jsonl data/test/test_2000_v2.jsonl.gz \
    --slots fixed --text plan --plans_jsonl data/test/plans_b2_v2.jsonl \
    --selector cp --selector_checkpoint checkpoints/compatibility_clip_seed42/epoch_44.pth \
    --judge_checkpoint $JUDGE --exclude_items data/catalog_audit/exclude_items.json
```

`final_pipeline_colab.ipynb` runs steps 9-10 for every row of the end-to-end tables; `final_eval_colab.ipynb` runs
the final evaluation and the human evaluation.

Add `--demo` to the training and test scripts for a quick smoke test on 3 batches.

## Side experiment: outfit prior (not in the final report)

The planner writes a text plan; retrieval compares the FashionCLIP *text* embedding of each slot description with the
catalog's *image* embeddings. The outfit prior (`src/generator/flow_prior.py`, 6-layer transformer, conditional flow
matching) instead generates the *image* embedding of every planned slot jointly, conditioned on the request and the
descriptions, as the prior of DALL-E 2 does for single images. Several samples per plan give different outfits. It is
trained on the LLM-written train pairs (`data/pairs/llm/pairs_llm_train.jsonl.gz`) and validated on the valid pairs.
This is a small exploratory experiment; its results are not part of the final report.

```bash
python -m src.run.16_train_generator --project_name flow_v1
python -m src.run.16_train_generator --objective regress --project_name regress_v1     # ablation
python -m src.run.8_pipeline_eval --plans results/plans/lora_t07_s3.jsonl --n_plans 1 \
    --selector textcond --selector_checkpoint checkpoints/textcond_v1/best.pth \
    --query gen --generator_checkpoint checkpoints/generator_flow_v1/best.pth \
    --judge_checkpoint $JUDGE --out_name e2e_full_gen
#   --query mix --mix 0.5 (generated + text), --gen_samples 3, --gen_temp 0.5, --guidance 2
#   9_demo.py takes the same --query gen --generator_checkpoint ... options
```

The last section of `final_pipeline_colab.ipynb` trains it and runs these rows.

## Data and environment

**Data.** Item metadata and outfits come from the Hugging Face mirrors `owj0421/polyvore` and `owj0421/polyvore-outfits` (nondisjoint split). Outfit titles for B1 (`polyvore_outfit_titles.json`) come from `mvasil/polyvore-outfits`, which requires accepting its terms and logging in with a Hugging Face token. The dataset is used for academic research only.

**Environment.** We ran everything on Google Colab with its preinstalled PyTorch, transformers and datasets, plus `pip install pydantic wandb faiss-cpu`. `environment.yml` is the original repository's conda environment.

## Changes from the original repository

The training code and hyperparameters are the original repository's. We fixed the problems that stopped it from running on the current Hugging Face mirror and on Colab:

- dataset split name (`valid` vs. `validation`) and CP labels stored as strings
- an empty item id at the start of every negative CP example
- item ids saved as integers in the embeddings but looked up as strings
- a reversed index-to-id map, and dataset arguments the scripts passed but the datasets did not accept
- argument names in the non-CLIP model
- the data loader decoded every image even when embeddings were precomputed (now 83 s per CP epoch on an A100)
- DataLoader workers inside `mp.spawn` now use fork instead of re-importing the dataset
- `--seed` is now applied, and only the best and latest checkpoints are kept
- unused imports removed; the demo no longer passes the data path as the embedding dictionary

## Credits and license

Based on [owj0421/outfit-transformer](https://github.com/owj0421/outfit-transformer) by Wonjun Oh, an unofficial implementation of OutfitTransformer, released under the MIT License (see [LICENSE](./LICENSE)).

> Rohan Sarkar et al. *OutfitTransformer: Learning Outfit Representations for Fashion Recommendation.* WACV 2023.
