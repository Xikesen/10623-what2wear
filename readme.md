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

## Status (midway, Nov 20 2026)

| Part | Status |
|---|---|
| FashionCLIP item embeddings (251,008 items) | Done |
| OutfitTransformer compatibility (CP) replication | Done |
| Baseline B1: zero-shot FashionCLIP retrieval | Done |
| Component tests: prompted planner, CP model as selector | Done |
| LoRA planner, text-conditioned selector, B2/B3, judge model | Next |

### Replication (Polyvore nondisjoint test)

| Model | CP AUC | FITB (%) | Training |
|---|---|---|---|
| Paper | 0.93 | 67.10 | |
| Original repository, CLIP | 0.95 | 69.24 | |
| Ours, 10 epochs (pilot) | 0.856 | 51.7\* | 0.23 A100-h |
| Ours, 50 epochs (best epoch 44) | **0.943** | 64.3\* | 1.2 A100-h |

\*Our FITB picks the candidate whose completed outfit the CP model scores highest. The repository's FITB uses a separately trained retrieval (CIR) model, so the two are not directly comparable.

### Baseline B1 and component tests

B1 on 2,000 titled test outfits (M = 3 outfits per query):

| Recall@10 | Slot hit | CLIP score | Judge compat. | Valid | Diversity | Latency |
|---|---|---|---|---|---|---|
| 0.034 | 0.008 | 0.256 | 0.343 | 83.3% | 0.456 | 0.013 s/query |

The judge here is the replicated CP model; B1 does not use it to select items.

- **Prompted planner** (Qwen2.5-3B-Instruct, not fine-tuned): valid plans for 3 of 10 requests.
- **CP model as selector**: a real test outfit hidden among 625 candidates is ranked first 16% of the time and in the top 10 42% of the time (median rank 15.5; random 313).

## Repository layout

```
midway_colab_A100.ipynb          Colab notebook for all midway runs (with outputs)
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
  data/      Polyvore datasets (Hugging Face mirror) and collate functions
  models/    OutfitTransformer and its CLIP variant
  demo/      Gradio demo from the original repository
  evaluation/, utils/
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
```

Add `--demo` to the training and test scripts for a quick smoke test on 3 batches.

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
