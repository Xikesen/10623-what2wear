# Text-conditioned selector, B3 and the main comparison (Ziyue)

New files only; no existing file is changed.

| File | What it does |
|---|---|
| `src/models/text_cond_outfit_transformer.py` | OutfitTransformer + request token `W q + t_req` (W initialised as [I; I]); warm start from the CP checkpoint |
| `src/textcond/common.py` | item table on GPU, fast batched scoring (identical to `predict_score`), titles, slots |
| `src/textcond/pairs.py` | request-outfit pairs: positives, compatibility negatives (same-category swaps), relevance negatives (another outfit) |
| `src/run/6_train_textcond.py` | trains the selector; logs the CP model's AUC on the same pairs as a baseline |
| `src/run/6_test_textcond.py` | pairwise test AUCs (all / compatibility / relevance), CP vs text-conditioned |
| `src/run/5_rerank_eval.py` | main comparison: `--selector none` (B1), `cp` (B3), `textcond`; same queries as B1, graded by an independent judge |

For the full pipeline, `src.textcond.common.score_embedding_lists(model, outfits, request_emb)`
scores candidate outfits (lists of 1024-d item embeddings) for one request.
