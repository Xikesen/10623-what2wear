"""Train the outfit prior (generative model: request + planned slots -> item image embeddings).

Side experiment: not part of the final evaluation or the final report.

Data: Xinyu's LLM-written request -> outfit pairs (train file; validation on the llm valid file).
Targets: FashionCLIP image embeddings of the outfit's items. Conditions: FashionCLIP
text embeddings of the request and of each slot's cleaned item name (the planner's
output format). Condition dropout trains the description-free branch (used with oracle
slots and --desc request) and the request-free branch (classifier-free guidance).

Validation = retrieval of the ground-truth item among ALL items of its category
(every split, ~10k-60k candidates per category), with four queries:
  text_desc     FashionCLIP text of the slot description   (what the pipeline does now)
  text_request  FashionCLIP text of the request            (B1)
  gen_desc      generated image embedding, with descriptions
  gen_request   generated image embedding, request + slot names only
Reported: recall@10 / @100, median rank, cos(query, GT image); for the flow model
also the diversity of two samples. Best checkpoint = mean recall@10 of the two gen_* rows.
Note: validation descriptions are the cleaned names of the GT items (oracle-quality
plans); the end-to-end numbers with the planner's own plans come from 8_pipeline_eval.

Usage (repository root):
  python -m src.run.16_train_generator --project_name flow_v1 \
      --backup_dir "/content/drive/MyDrive/10623/final_outputs/checkpoints/generator_flow_v1"
  python -m src.run.16_train_generator --objective regress --project_name regress_v1     # ablation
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
from ..generator.data import DEFAULT_TRAIN, DEFAULT_VALID, PriorData, read_pairs
from ..generator.flow_prior import SLOTS, OutfitPrior, PriorConfig, save_prior
from ..textcond.common import ItemTable, encode_texts

SRC_DIR = pathlib.Path(__file__).parent.parent.parent.absolute()
CHECKPOINT_DIR = SRC_DIR / 'checkpoints'
LOGS_DIR = SRC_DIR / 'logs'


def parse_args():
    p = ArgumentParser()
    p.add_argument('--train_pairs', nargs='+', default=DEFAULT_TRAIN)
    p.add_argument('--valid_pairs', nargs='+', default=DEFAULT_VALID)
    p.add_argument('--polyvore_dir', type=str, default='./datasets/polyvore')
    p.add_argument('--clip_name', type=str, default='patrickjohncyh/fashion-clip')
    p.add_argument('--objective', choices=['flow', 'regress'], default='flow')
    p.add_argument('--d_model', type=int, default=512)
    p.add_argument('--n_layers', type=int, default=6)
    p.add_argument('--n_heads', type=int, default=8)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--n_epochs', type=int, default=40)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--warmup', type=int, default=500)
    p.add_argument('--p_drop_req', type=float, default=0.1)
    p.add_argument('--p_drop_desc_all', type=float, default=0.3)
    p.add_argument('--p_drop_desc', type=float, default=0.1)
    p.add_argument('--n_steps', type=int, default=25, help='Euler steps when sampling')
    p.add_argument('--max_valid', type=int, default=3000)
    p.add_argument('--eval_every', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--project_name', type=str, default='flow_v1')
    p.add_argument('--backup_dir', type=str, default=None)
    p.add_argument('--demo', action='store_true', help='smoke test: 2 epochs x 5 steps, 200 valid pairs')
    return p.parse_args()


class Log:
    def __init__(self, path):
        self.f = open(path, 'a')

    def __call__(self, msg):
        line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}'
        print(line, flush=True)
        self.f.write(line + '\n')
        self.f.flush()


def category_rows(table, device):
    rows = {}
    for s in SLOTS:
        r = [i for i in range(len(table.keys)) if table.cat_name(i) == s]
        if r:
            rows[s] = torch.tensor(r, dtype=torch.long, device=device)
    return rows


@torch.no_grad()
def rank_metrics(Q, gt_rows, gt_slots, table, cat_rows):
    """Q [n, 512] queries, gt_rows [n] table rows, gt_slots [n] slot ids -> metrics dict."""
    Q = torch.nn.functional.normalize(Q, dim=-1)
    ranks, cos = torch.empty(len(Q), device=Q.device), (Q * table.img[gt_rows]).sum(-1)
    for si, s in enumerate(SLOTS):
        m = (gt_slots == si).nonzero().squeeze(-1)
        if len(m) == 0 or s not in cat_rows:
            continue
        cand = table.img[cat_rows[s]]
        for c in range(0, len(m), 1024):
            mm = m[c:c + 1024]
            sims = Q[mm] @ cand.T
            ranks[mm] = (sims > cos[mm].unsqueeze(1)).sum(1).float()
    r = ranks.cpu().numpy()
    return {'recall@10': float((r < 10).mean()), 'recall@100': float((r < 100).mean()),
            'median_rank': float(np.median(r) + 1), 'cos_gt': float(cos.mean())}


@torch.no_grad()
def evaluate(model, data, text_emb, table, cat_rows, n_steps, batch=512, with_text=False):
    model.eval()
    dev = text_emb.device
    out = {'gen_desc': [], 'gen_request': [], 'text_desc': [], 'text_request': []}
    gts, slots, div = [], [], []
    g = torch.Generator(device=dev).manual_seed(0)
    for s in range(0, len(data), batch):
        idx = torch.arange(s, min(s + batch, len(data)))
        x1, req, d, has, slot, pad, _ = data.batch(idx, text_emb, table.img)
        valid = ~pad
        row = data.row[idx][:, :pad.shape[1]].to(dev)
        gen_d = model.sample(req, d, has, slot, pad, n_steps, generator=g)
        gen_r = model.sample(req, d, torch.zeros_like(has), slot, pad, n_steps, generator=g)
        if model.cfg.objective == 'flow':
            gen_d2 = model.sample(req, d, has, slot, pad, n_steps, generator=g)
            div.append((1 - (gen_d * gen_d2).sum(-1))[valid])
        out['gen_desc'].append(gen_d[valid])
        out['gen_request'].append(gen_r[valid])
        # text baselines: description where the slot has one, else the request
        out['text_desc'].append(torch.where(has.unsqueeze(-1), d, req.unsqueeze(1).expand_as(d))[valid])
        out['text_request'].append(req.unsqueeze(1).expand_as(d)[valid])
        gts.append(row[valid])
        slots.append(slot[valid])
    gts, slots = torch.cat(gts), torch.cat(slots)
    res = {}
    for k, v in out.items():
        if k.startswith('text') and not with_text:
            continue
        res[k] = rank_metrics(torch.cat(v), gts, slots, table, cat_rows)
    if div:
        res['gen_desc']['diversity_2samples'] = float(torch.cat(div).mean())
    res['score'] = 0.5 * (res['gen_desc']['recall@10'] + res['gen_request']['recall@10'])
    return res


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    name = f'generator_{args.project_name}'
    ckpt_dir = CHECKPOINT_DIR / name
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    log = Log(LOGS_DIR / f'{name}.log')
    log(f'args: {vars(args)}')

    t0 = time.time()
    table = ItemTable(polyvore.load_embedding_dict(args.polyvore_dir), device)
    cat_rows = category_rows(table, device)
    train = PriorData(read_pairs(args.train_pairs), table)
    valid = PriorData(read_pairs(args.valid_pairs), table,
                      max_pairs=200 if args.demo else args.max_valid, seed=0)
    log(f'train {len(train)} pairs ({len(train.texts)} texts, {train.n_drop_items} items without embedding); '
        f'valid {len(valid)} pairs; candidates per category { {s: len(r) for s, r in cat_rows.items()} }; '
        f'{time.time() - t0:.0f}s')
    t0 = time.time()
    train_text = encode_texts(train.texts, args.clip_name, device)
    valid_text = encode_texts(valid.texts, args.clip_name, device)
    log(f'encoded texts in {time.time() - t0:.0f}s')

    cfg = PriorConfig(objective=args.objective, d_model=args.d_model, n_layers=args.n_layers,
                      n_heads=args.n_heads, dropout=args.dropout)
    model = OutfitPrior(cfg).to(device)
    log(f'model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, {cfg}')

    n_epochs = 2 if args.demo else args.n_epochs
    steps = 5 if args.demo else math.ceil(len(train) / args.batch_size)
    total = steps * n_epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    base = evaluate(model, valid, valid_text, table, cat_rows, args.n_steps, with_text=True)
    log(f'valid text baselines: text_desc {base["text_desc"]} | text_request {base["text_request"]}')
    history = [{'epoch': 0, 'valid': base}]
    best = {'epoch': 0, 'score': -1.0}
    g = torch.Generator(device=device).manual_seed(args.seed)

    for epoch in range(1, n_epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        perm = torch.randperm(len(train))
        for step in range(steps):
            idx = perm[(step * args.batch_size) % len(train):][:args.batch_size]
            x1, req, d, has, slot, pad, drop_req = train.batch(
                idx, train_text, table.img, args.p_drop_req, args.p_drop_desc_all, args.p_drop_desc, g)
            req = torch.where(drop_req.unsqueeze(-1), model.null_req.view(1, -1).expand_as(req), req)
            loss = model.loss(x1, req, d, has, slot, pad)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
            if (step + 1) % 100 == 0 or step + 1 == steps:
                k = (step % 100) + 1
                log(f'epoch {epoch}/{n_epochs} step {step + 1}/{steps} loss {run / k:.4f} '
                    f'lr {sched.get_last_lr()[0]:.2e}')
                run = 0.0
        rec = {'epoch': epoch, 'seconds': time.time() - t0}
        if epoch % args.eval_every == 0 or epoch == n_epochs:
            val = evaluate(model, valid, valid_text, table, cat_rows, args.n_steps)
            rec['valid'] = val
            log(f'epoch {epoch} --> valid gen_desc {val["gen_desc"]} | gen_request {val["gen_request"]}')
            save_prior(model, ckpt_dir / 'last.pth', epoch=epoch, valid=val, args=vars(args))
            if val['score'] > best['score']:
                best = {'epoch': epoch, 'score': val['score'], 'valid': val}
                shutil.copy(ckpt_dir / 'last.pth', ckpt_dir / 'best.pth')
            log(f'best so far: epoch {best["epoch"]} score {best["score"]:.4f}')
        history.append(rec)
        with open(ckpt_dir / 'history.json', 'w') as f:
            json.dump(history, f, indent=2)
        with open(ckpt_dir / 'best.json', 'w') as f:
            json.dump({**best, 'text_baselines': {k: base[k] for k in ('text_desc', 'text_request')}}, f, indent=2)
        if args.backup_dir:
            os.makedirs(args.backup_dir, exist_ok=True)
            for fn in ('best.pth', 'best.json', 'history.json'):
                if (ckpt_dir / fn).exists():
                    shutil.copy(ckpt_dir / fn, os.path.join(args.backup_dir, fn))
            shutil.copy(LOGS_DIR / f'{name}.log', os.path.join(args.backup_dir, f'{name}.log'))
    log(f'done. best epoch {best["epoch"]}: {best.get("valid")}')


if __name__ == '__main__':
    main(parse_args())
