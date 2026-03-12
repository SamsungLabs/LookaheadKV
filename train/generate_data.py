import argparse
import json
import os
from tqdm import tqdm
from typing import Any, Dict, Optional

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--save_path", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--num_samples", type=int, default=500)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def ensure_dir_for_file(path: str):
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def extract_user_prompt(example: Dict[str, Any]) -> Optional[str]:
    # Assmue example["messages"] = [{"role":"user","content":...}, ...]
    if isinstance(example.get("messages"), list) and example["messages"]:
        # take first user message
        for m in example["messages"]:
            if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                return m["content"]

    # Assume example["text"] already contains a conversation
    if isinstance(example.get("text"), str) and example["text"].strip():
        return example["text"].strip()

    # Other common instruction datasets
    for k in ("prompt", "instruction", "input", "question"):
        if isinstance(example.get(k), str) and example[k].strip():
            # If there is an "input" field too, concatenate
            if k == "instruction" and isinstance(example.get("input"), str) and example["input"].strip():
                return f"{example['instruction'].strip()}\n\n{example['input'].strip()}"
            return example[k].strip()

    return None


def build_chat_input(tokenizer: AutoTokenizer, user_prompt: str) -> torch.Tensor:
    messages = [{"role": "user", "content": user_prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(text, return_tensors="pt")
    else:
        enc = tokenizer(user_prompt, return_tensors="pt")
    return enc["input_ids"]


@torch.inference_mode()
def generate_one(
    model,
    tokenizer,
    user_prompt: str,
    max_new_tokens: int,
) -> str:
    input_ids = build_chat_input(tokenizer, user_prompt).to(model.device)

    out = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    gen_ids = out[0, input_ids.shape[-1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main():
    args = parse_args()
    ensure_dir_for_file(args.save_path)

    torch.manual_seed(args.seed)

    ds = load_dataset(args.dataset, split="train")
    ds = ds.select(range(min(args.num_samples, len(ds))))

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    device_map = "auto" if torch.cuda.is_available() else None
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=device_map,
    )
    model.eval()

    written = 0
    skipped = 0
    with open(args.save_path, "w", encoding="utf-8") as f:
        for ex in tqdm(ds):
            user_prompt = extract_user_prompt(ex)
            if not user_prompt:
                skipped += 1
                continue

            resp = generate_one(
                model=model,
                tokenizer=tokenizer,
                user_prompt=user_prompt,
                max_new_tokens=args.max_new_tokens,
            )

            row = {
                "text": [
                    {"content": user_prompt, "role": "user"},
                    {"role": "assistant", "content": resp},
                ]
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

    print(f"Done. Wrote {written} rows to {args.save_path}. Skipped {skipped} rows without a usable prompt.")


if __name__ == "__main__":
    main()
