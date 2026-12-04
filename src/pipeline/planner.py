"""LLM outfit planner: request -> one product-style description per slot.

The prompt and the plan parser are the ones used for B2 in the midway component
tests (Results/Test/model_tests_colab.ipynb); the LoRA planner was trained with
the same system prompt (Results/planner/planner_progress.html). If the training
prompt changed, pass it with --system_prompt_file.

    planner = Planner(adapter_dir='models/planner_lora_llm')   # LoRA planner
    planner = Planner(adapter_dir=None)                        # B2: prompted only
    raw = planner.generate(['a vintage casual look for an autumn date'], n_samples=3)
    plan, check = parse_plan(raw[0][0])   # {'tops': 'cream cable-knit sweater', ...}
"""
import re
import time
from typing import Dict, List, Optional, Tuple

import torch

BASE_LLM = 'Qwen/Qwen2.5-3B-Instruct'
SLOTS = ['tops', 'bottoms', 'all-body', 'outerwear', 'shoes', 'bags',
         'hats', 'jewellery', 'accessories', 'sunglasses', 'scarves']
SYSTEM = (
    "You are an outfit planner for an online fashion catalog. Given a request, write ONE complete outfit, "
    "one line per garment slot, in the form 'slot: short product-style item description'. "
    "Use only these slots: " + ", ".join(SLOTS) + ". "
    "Use each slot at most once. 'all-body' means a dress or jumpsuit and replaces tops + bottoms. "
    "Output only the slot lines."
)

LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])?\s*\**([A-Za-z][A-Za-z -]*?)\**\s*[:：]\s*(.+)$")
EMPTY_RE = re.compile(
    r"^\s*(|-+|none\b.*|not (needed|required|necessary)\b.*|n/?a|skip.*|无|不需要.*|空)\s*\.?\s*$", re.I)


def parse_plan(text: str) -> Tuple[Dict[str, str], dict]:
    """'slot: description' lines -> ({slot: description}, checks). Empty slots are dropped."""
    plan, unknown, dup = {}, [], []
    for line in (text or '').splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        slot, desc = m.group(1).strip().lower(), m.group(2).strip()
        if EMPTY_RE.match(desc):
            continue
        if slot not in SLOTS:
            unknown.append(slot)
        elif slot in plan:
            dup.append(slot)
        else:
            plan[slot] = desc
    core = ('tops' in plan and 'bottoms' in plan) or ('all-body' in plan)
    clash = 'all-body' in plan and ('tops' in plan or 'bottoms' in plan)
    valid = core and 'shoes' in plan and not unknown and not dup and not clash
    return plan, {'n_slots': len(plan), 'unknown_slots': unknown, 'duplicate_slots': dup,
                  'core+shoes': core and 'shoes' in plan, 'all-body clash': clash, 'valid': valid}


class Planner:
    """Qwen2.5-3B-Instruct, optionally with the LoRA adapter (peft)."""

    def __init__(self, adapter_dir: Optional[str] = None, base: str = BASE_LLM,
                 system_prompt: str = SYSTEM, device: str = 'cuda'):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.system = system_prompt
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(base)
        self.tok.padding_side = 'left'                 # batched generation
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        try:                                           # transformers >= 4.56 renamed torch_dtype
            model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
        model = model.to(device)
        if adapter_dir:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_dir)
            model = model.merge_and_unload()           # faster generation, same outputs
            print(f'Loaded LoRA adapter from {adapter_dir}')
        self.model = model.eval()
        self.name = 'lora' if adapter_dir else 'prompted'

    def _prompt(self, request: str) -> str:
        msgs = [{'role': 'system', 'content': self.system}, {'role': 'user', 'content': request}]
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    @torch.no_grad()
    def generate(self, requests: List[str], n_samples: int = 1, temperature: float = 0.7,
                 batch_size: int = 16, max_new_tokens: int = 160, seed: int = 0) -> List[List[str]]:
        """Returns, per request, n_samples raw plan strings.
        temperature <= 0 means greedy decoding (then n_samples must be 1)."""
        torch.manual_seed(seed)
        greedy = temperature <= 0
        if greedy and n_samples > 1:
            raise ValueError('greedy decoding returns one plan per request; use temperature > 0')
        out = []
        for s in range(0, len(requests), batch_size):
            batch = requests[s:s + batch_size]
            enc = self.tok([self._prompt(r) for r in batch], return_tensors='pt',
                           padding=True).to(self.device)
            kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id,
                      num_return_sequences=n_samples)
            if greedy:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            else:
                kw.update(do_sample=True, temperature=temperature)
            gen = self.model.generate(**enc, **kw)
            gen = gen[:, enc['input_ids'].shape[1]:]
            texts = self.tok.batch_decode(gen, skip_special_tokens=True)
            for i in range(len(batch)):
                out.append([t.strip() for t in texts[i * n_samples:(i + 1) * n_samples]])
        return out


def timed_generate(planner: Planner, requests: List[str], **kw):
    t0 = time.time()
    raw = planner.generate(requests, **kw)
    return raw, (time.time() - t0) / max(1, len(requests))
