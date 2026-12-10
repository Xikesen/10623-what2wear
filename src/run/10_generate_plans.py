"""Generate outfit plans for the test queries with Qwen2.5-3B-Instruct.

B2 (prompted planner): the base model, no fine-tuning.
Fine-tuned planner: add --adapter <LoRA folder> (e.g. models/planner_lora_llm); it was
trained with the B2 system prompt, so pass the same --system_prompt_file.

Output: one line per query, {"id", "plan", "raw"}; "plan" keeps only "slot: description"
lines, "raw" is the full model output. 12_eval_systems.py reads "plan".

Usage:
  python -m src.run.10_generate_plans --queries_jsonl data/test/test_2000.jsonl.gz \
      --out plans_b2.jsonl --system_prompt_file b2_system_prompt.txt
  python -m src.run.10_generate_plans --queries_jsonl data/test/test_2000.jsonl.gz \
      --out plans_lora.jsonl --system_prompt_file b2_system_prompt.txt --adapter models/planner_lora_llm
"""
import gzip
import json
import time
from argparse import ArgumentParser

import torch

SLOTS = ['tops', 'bottoms', 'all-body', 'outerwear', 'shoes', 'bags',
         'hats', 'jewellery', 'accessories', 'sunglasses', 'scarves']

# Used only when no --system_prompt_file is given. NOT Xinyu's B2 prompt.
DEFAULT_SYSTEM_PROMPT = (
    'You are a fashion stylist. Given a request, plan one complete outfit. '
    'Write one line per item as "slot: item description". Use only these slots: '
    + ', '.join(SLOTS) + '. Use each slot at most once. Write in English and output only the lines.')


def parse_args():
    p = ArgumentParser()
    p.add_argument('--queries_jsonl', type=str, required=True)
    p.add_argument('--out', type=str, required=True)
    p.add_argument('--model', type=str, default='Qwen/Qwen2.5-3B-Instruct')
    p.add_argument('--adapter', type=str, default=None, help='LoRA folder for the fine-tuned planner')
    p.add_argument('--system_prompt_file', type=str, default=None)
    p.add_argument('--user_template', type=str, default='{request}',
                   help='user message; {request} is replaced by the request')
    p.add_argument('--temperature', type=float, default=0.0, help='0 = greedy')
    p.add_argument('--max_new_tokens', type=int, default=160)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--seed', type=int, default=0, help='used when temperature > 0')
    return p.parse_args()


def keep_plan_lines(text):
    out = []
    for line in text.splitlines():
        line = line.strip().lstrip('-*').strip()
        if ':' in line and line.split(':', 1)[0].strip().lower() in SLOTS:
            out.append(line)
    return '\n'.join(out)


@torch.no_grad()
def main(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    opener = gzip.open if args.queries_jsonl.endswith('.gz') else open
    with opener(args.queries_jsonl, 'rt', encoding='utf-8') as f:
        queries = [json.loads(l) for l in f if l.strip()]
    if args.limit:
        queries = queries[:args.limit]
    system = open(args.system_prompt_file).read().strip() if args.system_prompt_file else DEFAULT_SYSTEM_PROMPT
    print('system prompt:', system if args.system_prompt_file else '(default, not the B2 prompt) ' + system)

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map='cuda')
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        print('loaded LoRA adapter', args.adapter)
    model.eval()

    prompts = [tok.apply_chat_template(
        [{'role': 'system', 'content': system},
         {'role': 'user', 'content': args.user_template.format(request=q['request'])}],
        tokenize=False, add_generation_prompt=True) for q in queries]

    gen = dict(max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)
    if args.temperature > 0:
        gen.update(do_sample=True, temperature=args.temperature, top_p=1.0)
        torch.manual_seed(args.seed)
        print(f'sampling: temperature {args.temperature}, seed {args.seed}')
    else:
        gen.update(do_sample=False)

    t0 = time.time()
    n_plan = 0
    with open(args.out, 'w', encoding='utf-8') as f:
        for s in range(0, len(prompts), args.batch_size):
            batch = tok(prompts[s:s + args.batch_size], return_tensors='pt', padding=True).to(model.device)
            out = model.generate(**batch, **gen)
            texts = tok.batch_decode(out[:, batch['input_ids'].shape[1]:], skip_special_tokens=True)
            for q, raw in zip(queries[s:s + args.batch_size], texts):
                plan = keep_plan_lines(raw)
                n_plan += bool(plan)
                f.write(json.dumps({'id': q['id'], 'plan': plan, 'raw': raw.strip()}, ensure_ascii=False) + '\n')
            print(f'{min(s + args.batch_size, len(prompts))}/{len(prompts)}  {time.time() - t0:.0f}s', flush=True)
    print(f'saved {args.out}: {len(prompts)} queries, {n_plan} with at least one plan line, '
          f'{(time.time() - t0) / max(1, len(prompts)):.3f} s/query')


if __name__ == '__main__':
    main(parse_args())
