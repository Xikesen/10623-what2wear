# What2Wear request → outfit pairs (v1, 2026-12-02)

Training and evaluation pairs for the **planner** (request → slot plan) and the **text-conditioned OutfitTransformer**
(request + outfit items → compatible and relevant?). Built from Polyvore Outfits, **nondisjoint** split.
Every file is gzipped JSONL: `gzip.open(path, "rt")`, one pair per line.

## Files

Every request was written by Qwen2.5-7B-Instruct for a real Polyvore outfit (source "llm").

```
data/pairs/
├── llm/
│   ├── pairs_llm_train.jsonl.gz        61,929 pairs, 22,689 outfits   <- planner fine-tuning set
│   ├── pairs_llm_valid.jsonl.gz         6,057 pairs,  2,126 outfits
│   ├── textcond_data.py                batches for the text-conditioned OutfitTransformer
│   └── README.md
├── human/
│   └── outfit_requests.txt             150 hand-written test requests
├── stats.json
└── README.md
```

The test requests of the final evaluation are in `data/test/test_2000_v2.jsonl.gz` (150 hand-written and 1,850
LLM-written requests for test outfits).

Test outfits never appear in the train/valid files. Train and valid outfits are disjoint; items can recur across
splits (that is what "nondisjoint" means).

## One line

```json
{"set_id": "217445043", "split": "train", "source": "llm", "kind": "occasion",
 "request": "Any ideas for what to wear to a winter art gallery opening?",
 "plan": "tops: cropped lambskin top\nbottoms: ...\nshoes: ...",
 "items": {"tops": "191892633", "bottoms": "180365898", "shoes": "194776238", "accessories": "191669626"},
 "level": "strict"}
```

- `request`: the text query. `kind` is occasion, style or anchor (an anchor request names one item of the outfit).
- `items`: the real outfit, **one Polyvore item id per coarse slot** (11 slots: tops, bottoms, all-body, outerwear,
  shoes, bags, hats, jewellery, accessories, sunglasses, scarves). Ids are **strings**.
- `plan`: the same outfit as `slot: cleaned item name` lines (the planner's target). Not needed for the selector.
- The same `set_id` appears 2–3 times in the LLM files (different requests, same outfit).

## Using it for the text-conditioned OutfitTransformer

Every item id links to the item image and to the precomputed FashionCLIP embedding (checked: all 87,875 ids in
`pairs_llm_train` are present in both).

```python
import gzip, json, pickle
import numpy as np
from datasets import load_dataset

pairs = [json.loads(l) for l in gzip.open("data/pairs/llm/pairs_llm_train.jsonl.gz", "rt")]

# 1) precomputed item embeddings: 1024-d = FashionCLIP image 512 + text 512 (what OutfitTransformer-CLIP consumes)
emb = pickle.load(open(".../precomputed_clip_embeddings/polyvore_0.pkl", "rb"))   # ids are INT here
row = {int(i): k for k, i in enumerate(emb["ids"])}
def item_vec(item_id):                       # pair ids are strings -> int()
    return emb["embeddings"][row[int(item_id)]]

# 2) or the images themselves
meta = load_dataset("owj0421/polyvore")["data"]
idx = {str(i): k for k, i in enumerate(meta["item_id"])}
def item_image(item_id):
    return meta[idx[item_id]]["image"]       # PIL image, 300x300

p = pairs[0]
outfit = [item_vec(i) for i in p["items"].values()]          # positive outfit for p["request"]
```

The request token is the FashionCLIP **text** embedding of `request` (`get_text_features`, normalised, 512-d),
projected to 1024-d by W, as in the report (Eq. 1).

Suggested training examples, as planned in the report:
- positive: `(request, items)`;
- compatibility negative: same request, 1–2 items swapped for random items **of the same slot/category**;
- relevance negative: same request, the items of **another** outfit. Some other outfits also fit a vague request
  ("something cute"), so prefer outfits whose own requests are far from this one in FashionCLIP text space.

Things to know:
- One item per slot was kept (32% of Polyvore outfits had two items in one category, e.g. two bags) and outfits with a
  dress plus a top or bottom were dropped, so these outfits are slightly cleaner than the raw CP training data.
- An outfit has several requests: either use every pair, or sample one request per outfit each epoch.
- LLM requests are machine-written (filtered and diversified), so validation on them alone is optimistic. Report the
  150 hand-written requests (`human/outfit_requests.txt`) as well.

## How it was built

Scripts (on NERSC, `w2w_work/scripts/`): `clean_outfits.py` (item names: prices, model numbers, URL codes and brands
removed; outfit filtering) → `gen_requests.py` (Qwen2.5-7B, 3 requests per outfit, rule filters) →
`diversify_requests.py` (repeated or dropped occasion/style requests regenerated with a season hint, each text capped at
3) → `build_pairs.py`. 90.9% of generated requests were kept. Full write-up: `Results/planner/planner_progress.html`.
