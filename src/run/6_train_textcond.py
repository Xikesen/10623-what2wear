"""Train the text-conditioned OutfitTransformer (What2Wear selector).

Warm-started from the replicated CP checkpoint; adds a request token (FashionCLIP
text embedding of the request, projected to 1024-d). Trained with focal loss on
positives, compatibility negatives (random same-category swaps) and relevance
negatives (another request's outfit). Single GPU; all item embeddings live on
the GPU, so no DataLoader workers are needed.

Before training it scores the validation pairs with the unconditioned CP model
(the warm start without request token): its relevance AUC should be ~0.5,
which is the baseline the request token has to beat.

Data: either Polyvore titles (--titles_json, v1) or request-outfit pair files from
data/pairs (--train_jsonl / --valid_jsonl, e.g. the LLM-written requests, v2).

Usage (from the repository root):
  python -m src.run.6_train_textcond \
      --cp_checkpoint checkpoints/compatibility_clip_seed42/epoch_44.pth \
      --titles_json polyvore_outfit_titles.json --n_epochs 10 --project_name v1 \
      --backup_dir "/content/drive/MyDrive/10623/midway_outputs/ziyue_outputs/checkpoints/textcond_v1"
v2 (LLM-written requests, negatives as in data/pairs/llm/README):
  python -m src.run.6_train_textcond --cp_checkpoint <epoch_44.pth> \
      --train_jsonl data/pairs/llm/pairs_llm_train.jsonl.gz --valid_jsonl data/pairs/llm/pairs_llm_valid.jsonl.gz \
      --max_swap 2 --max_sim 0.75 --n_epochs 10 --project_name v2_llm --backup_dir <Drive dir>
Ablations: --no_rel_neg (no relevance negatives), --freeze_backbone (train only the request token).
"""
import json
import math
import os
import pathlib
import shutil
import time
from argparse import ArgumentParser

import numpy as np
import torch

from ..data.datasets import polyvore
from ..models.text_cond_outfit_transformer import NEW_PARAMS, load_textcond
from ..textcond.common import ItemTable, encode_texts, load_titles, score_sets
from ..textcond.pairs import (build_pairs, fixed_eval_set, load_extra_requests, load_jsonl_pairs,
                              make_examples, pair_metrics, pair_metrics_by_kind)
from ..utils.loss import FocalLoss
from ..utils.utils import seed_everything

SRC_DIR = pathlib.Path(__file__).parent.parent.parent.absolute()
CHECKPOINT_DIR = SRC_DIR / 'checkpoints'
LOGS_DIR = SRC_DIR / 'logs'


def parse_args():
    p = ArgumentParser()
    p.add_argument('--cp_checkpoint', type=str, required=True, help='replicated CP model (warm start)')
    p.add_argument('--titles_json', type=str, default=None, help='Polyvore titles (v1 data)')
    p.add_argument('--train_jsonl', type=str, default=None, help='pair file from data/pairs (replaces titles for training)')
    p.add_argument('--valid_jsonl', type=str, default=None, help='pair file from data/pairs for validation')
    p.add_argument('--max_swap', type=int, default=None, help='compatibility negatives swap 1..max_swap items (default: 1..all)')
    p.add_argument('--max_sim', type=float, default=1.0, help='relevance negatives need request cosine < max_sim (1.0 = off)')
    p.add_argument('--extra_requests_json', type=str, default=None,
                   help='optional {set_id: [request, ...]} used as extra training requests')
    p.add_argument('--polyvore_dir', type=str, default='./datasets/polyvore')
    p.add_argument('--polyvore_type', type=str, default='nondisjoint')
    p.add_argument('--clip_name', type=str, default='patrickjohncyh/fashion-clip')
    p.add_argument('--n_epochs', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--lr', type=float, default=2e-5, help='peak lr of the warm-started weights')
    p.add_argument('--lr_new', type=float, default=1e-4, help='peak lr of the request projection')
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--p_pos', type=float, default=0.5)
    p.add_argument('--p_rel', type=float, default=0.25, help='share of relevance negatives')
    p.add_argument('--no_rel_neg', action='store_true', help='ablation: compatibility negatives only')
    p.add_argument('--freeze_backbone', action='store_true', help='ablation: train only the request token')
    p.add_argument('--max_items', type=int, default=16)
    p.add_argument('--max_valid', type=int, default=10000, help='max pairs in the fixed validation set')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--project_name', type=str, default='v1')
    p.add_argument('--backup_dir', type=str, default=None, help='copy best.pth and logs here (e.g. Drive)')
    p.add_argument('--demo', action='store_true', help='smoke test: 5 steps per epoch, 2 epochs')
    return p.parse_args()


class Log:
    def __init__(self, path):
        self.f = open(path, 'a')

    def __call__(self, msg):
        line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}'
        print(line, flush=True)
        self.f.write(line + '\n')
        self.f.flush()


@torch.no_grad()
def evaluate(model, table, text_emb, ev, req_kinds=None, use_request=True, batch=4096):
    """Pairwise AUCs on the fixed validation set; with req_kinds also per request kind.
    The flat keys (score, auc_rel, ...) are the overall numbers."""
    model.eval()
    t, idx, y, kinds, pids = ev
    req = text_emb[t.to(text_emb.device)] if use_request else None
    s = score_sets(model, table.emb, idx, req, chunk=batch).float().cpu().numpy()
    if req_kinds is None:
        return pair_metrics(s, kinds.numpy())
    by = pair_metrics_by_kind(s, kinds.numpy(), req_kinds[pids])
    out = dict(by['all'])
    out['by_kind'] = {k: {m: round(v, 4) for m, v in d.items() if m in ('auc_rel', 'auc_compat', 'score')}
                      for k, d in by.items() if k != 'all'}
    return out


def main(args):
    if args.demo:
        args.n_epochs = 2
    seed_everything(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    name = f'textcond_{args.project_name}'
    ckpt_dir = CHECKPOINT_DIR / name
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    log = Log(LOGS_DIR / f'{name}.log')
    log(f'args: {vars(args)}')

    # ---- data
    t0 = time.time()
    table = ItemTable(polyvore.load_embedding_dict(args.polyvore_dir), device)
    titles = load_titles(args.titles_json) if args.titles_json else None
    if args.train_jsonl:
        train = load_jsonl_pairs(args.train_jsonl, table, args.max_items)
    else:
        assert titles is not None, 'give --titles_json or --train_jsonl'
        train = build_pairs('train', args.polyvore_type, table, titles, load_extra_requests(args.extra_requests_json))
    if args.valid_jsonl:
        valid = load_jsonl_pairs(args.valid_jsonl, table, args.max_items)
    else:
        assert titles is not None, 'give --titles_json or --valid_jsonl'
        valid = build_pairs('valid', args.polyvore_type, table, titles)
    log(f'train: {len(train.pair_text)} pairs / {len(train.outfits)} outfits / {len(train.texts)} requests; '
        f'valid: {len(valid.pair_text)} pairs / {len(valid.outfits)} outfits; data {time.time() - t0:.0f}s')

    t0 = time.time()
    train_text = encode_texts(train.texts, args.clip_name, device)
    valid_text = encode_texts(valid.texts, args.clip_name, device)
    log(f'encoded requests in {time.time() - t0:.0f}s')
    train_q = train_text.float().cpu().numpy()
    valid_q = valid_text.float().cpu().numpy()
    ev = fixed_eval_set(valid, table, seed=0, max_items=args.max_items, max_outfits=args.max_valid,
                        all_pairs=args.valid_jsonl is not None, max_swap=args.max_swap,
                        q=valid_q, max_sim=args.max_sim)
    valid_kinds = valid.pair_kind if args.valid_jsonl else None

    # ---- model
    model = load_textcond(cp_checkpoint=args.cp_checkpoint, device=device)
    base = evaluate(model, table, valid_text, ev, valid_kinds, use_request=False)
    warm = evaluate(model, table, valid_text, ev, valid_kinds, use_request=True)
    log(f'valid, CP model without request (baseline): {base}')
    log(f'valid, warm start with request token:       {warm}')

    new_params, old_params = [], []
    for n, prm in model.named_parameters():
        if n.startswith('item_enc.'):
            prm.requires_grad_(False)            # FashionCLIP is frozen (embeddings are precomputed)
        elif n in NEW_PARAMS:
            new_params.append(prm)
        elif args.freeze_backbone:
            prm.requires_grad_(False)
        else:
            old_params.append(prm)
    groups = [{'params': new_params, 'lr': args.lr_new}]
    if old_params:
        groups.append({'params': old_params, 'lr': args.lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)

    p_rel = 0.0 if args.no_rel_neg else args.p_rel
    probs = np.array([args.p_pos, 1 - args.p_pos - p_rel, p_rel])
    n_per_epoch = 2 * len(train.pair_text)
    steps = 5 if args.demo else math.ceil(n_per_epoch / args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g['lr'] for g in groups], total_steps=steps * args.n_epochs,
        pct_start=min(0.5, max(0.1, 3 / (steps * args.n_epochs))),
        anneal_strategy='cos', div_factor=25, final_div_factor=1e4)
    loss_fn = FocalLoss(alpha=0.5, gamma=2)
    log(f'{steps} steps/epoch, batch {args.batch_size}, kinds p(pos, compat, rel) = {probs.tolist()}, '
        f'trainable new {sum(p.numel() for p in new_params)}, old {sum(p.numel() for p in old_params)}')

    rng = np.random.default_rng(args.seed)
    history = [{'epoch': 0, 'valid_cp_no_request': base, 'valid': warm}]
    best = {'epoch': 0, 'score': warm['score']}
    torch.save({'config': model.cfg.__dict__, 'model': model.state_dict(), 'epoch': 0,
                'valid': warm, 'args': vars(args)}, ckpt_dir / 'best.pth')

    for epoch in range(1, args.n_epochs + 1):
        model.train()
        t0 = time.time()
        run_loss, run_acc = 0.0, 0.0
        for step in range(steps):
            pair_ids = rng.integers(len(train.pair_text), size=args.batch_size)
            kinds = rng.choice(3, size=args.batch_size, p=probs)
            t, idx, y = make_examples(train, pair_ids, kinds, rng, table, args.max_items,
                                      args.max_swap, train_q, args.max_sim)
            y = y.to(device)
            pred = score_sets(model, table.emb, idx, train_text[t.to(device)], chunk=args.batch_size)
            loss = loss_fn(y_prob=pred, y_true=y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], max_norm=1.0)
            optimizer.step()
            scheduler.step()
            run_loss += loss.item()
            run_acc += ((pred > 0.5).float() == y).float().mean().item()
            if (step + 1) % 50 == 0 or step + 1 == steps:
                k = (step % 50) + 1
                log(f'epoch {epoch}/{args.n_epochs} step {step + 1}/{steps} '
                    f'loss {run_loss / k:.4f} acc {run_acc / k:.3f} lr {scheduler.get_last_lr()[-1]:.2e}')
                run_loss, run_acc = 0.0, 0.0

        val = evaluate(model, table, valid_text, ev, valid_kinds, use_request=True)
        history.append({'epoch': epoch, 'valid': val, 'seconds': time.time() - t0})
        log(f'epoch {epoch} --> valid {val} ({time.time() - t0:.0f}s)')

        state = {'config': model.cfg.__dict__, 'model': model.state_dict(), 'epoch': epoch,
                 'valid': val, 'args': vars(args)}
        torch.save(state, ckpt_dir / 'last.pth')
        improved = val['score'] > best['score']
        if improved:
            best = {'epoch': epoch, 'score': val['score'], 'valid': val}
            shutil.copy(ckpt_dir / 'last.pth', ckpt_dir / 'best.pth')
        with open(ckpt_dir / 'history.json', 'w') as f:
            json.dump(history, f, indent=2)
        with open(ckpt_dir / 'best.json', 'w') as f:
            json.dump(best, f, indent=2)
        log(f'best so far: epoch {best["epoch"]} score {best["score"]:.4f}')

        if args.backup_dir:
            os.makedirs(args.backup_dir, exist_ok=True)
            for fn in ['history.json', 'best.json']:
                shutil.copy(ckpt_dir / fn, os.path.join(args.backup_dir, fn))
            shutil.copy(LOGS_DIR / f'{name}.log', os.path.join(args.backup_dir, f'{name}.log'))
            if improved or epoch == 1:
                shutil.copy(ckpt_dir / 'best.pth', os.path.join(args.backup_dir, 'best.pth'))
            log(f'backed up to {args.backup_dir}')

    log('done')


if __name__ == '__main__':
    main(parse_args())
