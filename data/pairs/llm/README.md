# LLM-written request pairs: guide for the text-conditioned OutfitTransformer

Hi Ziyue, this folder is the main training data for the selector. Each line is one **(request, real outfit)** pair:
the outfit is a real Polyvore outfit, and the request was written for it by Qwen2.5-7B-Instruct, then filtered and
deduplicated. Use it to train `s(q, O) = σ(f([t_task; W q; e_1..e_k]))` as in the report.
`textcond_data.py` in this folder turns the pairs into training batches.

| file | pairs | outfits | use |
|---|---:|---:|---|
| `pairs_llm_train.jsonl.gz` | 61,929 | 22,689 | training |
| `pairs_llm_valid.jsonl.gz` | 6,057 | 2,126 | validation (train and valid outfits are disjoint) |
| `ablation_llm_train.jsonl.gz` | 8,850 | 8,850 | only for the data-source ablation; ignore otherwise |

## A line

```json
{"set_id": "217445043", "kind": "occasion",
 "request": "Any ideas for what to wear to a winter art gallery opening?",
 "items": {"tops": "191892633", "bottoms": "180365898", "shoes": "194776238", "accessories": "191669626"}, ...}
```

You need `request`, `items` (slot → Polyvore item id, a **string**) and `set_id`. `kind` is occasion, style or
anchor: anchor requests name one item of the outfit ("how do I style my green velvet skirt"), occasion and style
requests name none. `plan` and `level` are for the planner and can be ignored.

## Quick start

```bash
# 1) encode the requests once with the FashionCLIP text encoder (GPU, a few minutes)
python data/pairs/llm/textcond_data.py encode --pairs data/pairs/llm/pairs_llm_train.jsonl.gz --out req_train.pt
python data/pairs/llm/textcond_data.py encode --pairs data/pairs/llm/pairs_llm_valid.jsonl.gz --out req_valid.pt
```

```python
# 2) batches for training
import torch
from textcond_data import load_pairs, ItemEmbeddings, TextCondOutfitDataset, collate

pairs = load_pairs("data/pairs/llm/pairs_llm_train.jsonl.gz")
items = ItemEmbeddings("<polyvore_dir>/precomputed_clip_embeddings")   # the 1024-d CP-model inputs
ds = TextCondOutfitDataset(pairs, items, torch.load("req_train.pt"))
dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True, collate_fn=collate)

for b in dl:
    q = b["q"]            # (B, 512)  request embedding -> your W (512 -> 1024) -> request token
    x = b["items"]        # (B, L, 1024) item embeddings, zero-padded
    pad = b["mask"]       # (B, L) True = padding (src_key_padding_mask convention)
    y = b["label"]        # (B,) 1.0 positive, 0.0 negative
```

The 1024-d item embeddings are the same ones the CP model was trained on (FashionCLIP image 512 + text 512), so the
item side of the replicated checkpoint can be reused as is; only `W` and the request-token position are new.

## How examples are made

| share | example | label |
|---:|---|:---:|
| 50% | the request with its own outfit | 1 |
| 25% | compatibility negative: same request, 1–2 items swapped for random items of the same slot | 0 |
| 25% | relevance negative: same request, the items of another outfit whose own request has cosine < 0.75 | 0 |

These shares and the 0.75 threshold are starting points; change them with `p_pos`, `p_compat`, `max_sim`.
Negatives are drawn again each time an example is read, so every epoch sees new ones. Swap candidates come only from
items of the training outfits.

## Things to know

- **Ids**: the pairs store item ids as strings and the embedding pickles as ints; `ItemEmbeddings` handles both.
  Images, if you need them: `load_dataset("owj0421/polyvore")["data"]`, match the `item_id` column as a string.
- **Several requests per outfit**: each outfit has 2–3 requests (one per kind). Using all of them is fine; the train
  and valid files are already split by outfit.
- **Cleaner outfits**: at most one item per slot, and no outfit has a dress plus a top or bottom.
- **Vague requests fit many outfits**: for "something cute" another outfit can also be a right answer; the
  similarity threshold lowers such false relevance negatives but does not remove them.
- **Sanity check after training**: the model should separate positives from relevance negatives more clearly on
  `kind == "anchor"` requests than on `kind == "style"` ones.
- **Evaluate on unseen requests**: `../title/pairs_title_test.jsonl.gz` (test outfits with real titles) and the 150
  hand-written requests. LLM requests are machine-written, so validation on them alone is optimistic.

Other sources: `../template/` (items named literally) and `../title/` (Polyvore titles); overview in `../README.md`.
How the pairs were built: `Results/planner/planner_progress.html`. Questions: Xinyu.
