import os
import json
import random
import argparse
from typing import List
import numpy as np
import torch

from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer
from safetensors.torch import load_file

context_length_list = [4096, 8192, 16384, 32768]
datasets = [
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multiquery",
    "niah_multivalue",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
    "vt",
]
dataset2maxlen = {
    "niah_single_1": 64,
    "niah_single_2": 64,
    "niah_single_3": 64,
    "niah_multikey_1": 64,
    "niah_multikey_2": 64,
    "niah_multikey_3": 64,
    "niah_multiquery": 64,
    "niah_multivalue": 64,
    "cwe": 64,
    "fwe": 64,
    "qa_1": 64,
    "qa_2": 64,
    "vt": 64,
}


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def main(args):
    # Do not use chat template for these benchmarks
    use_chat_template = args.use_chat_template

    test_data = []
    prompt_list = []
    input_list = []
    outputs_list: List[List[str]] = []  # List of List
    length_list = []
    index_list = []

    input_lengths = []

    # Current dataset's max output length
    output_max_len = dataset2maxlen[args.task]

    # model's max input sequence length
    model_max_len = model.config.max_position_embeddings - output_max_len

    with open(args.data_file) as fp:
        for line in fp:
            example = json.loads(line)
            input_lengths.append(example["length"])

            # Prepare prompt
            prompt = example["input"]
            example["prompt"] = prompt
            test_data.append(example)

    print(f"Max Length is {max(input_lengths)}")

    # Sample data if we want to use a subset instead of full data
    if args.max_num_examples and len(test_data) > args.max_num_examples:
        if args.sample_method == "random":
            test_data = random.sample(test_data, args.max_num_examples)
        elif args.sample_method == "topk":
            test_data = test_data[: args.max_num_examples]

    for example in test_data:
        prompt_list.append(example["prompt"])
        input_list.append(example["input"])
        outputs_list.append(example["outputs"])
        length_list.append(example["length"])
        index_list.append(example["index"])

    # Save path
    os.makedirs(
        os.path.join(args.save_path, str(args.context_length), args.task),
        exist_ok=True,
    )
    fout = open(
        os.path.join(
            args.save_path,
            str(args.context_length),
            args.task,
            f"{args.method}.json",
        ),
        "w",
    )

    print(f"Saving to: {os.path.join(args.save_path, args.task)}")

    for i in tqdm(range(0, len(prompt_list), args.eval_batch_size)):
        batch_prompts = prompt_list[i : i + args.eval_batch_size]
        batch_inputs = input_list[i : i + args.eval_batch_size]
        batch_answers = outputs_list[i : i + args.eval_batch_size]
        batch_lengths = length_list[i : i + args.eval_batch_size]

        if use_chat_template:
            tokenized_prompts = tokenizer(
                batch_prompts,
                padding="longest",
                return_tensors="pt",
                add_special_tokens=False,
            ).to("cuda")
        else:
            tokenized_prompts = tokenizer(
                batch_prompts,
                padding="longest",
                return_tensors="pt",
                add_special_tokens=True,
            ).to("cuda")
        batch_input_ids = tokenized_prompts.input_ids

        if len(batch_input_ids[0]) > model_max_len:
            half = int(model_max_len / 2)
            prompt = tokenizer.decode(
                batch_input_ids[0][:half], skip_special_tokens=False
            ) + tokenizer.decode(batch_input_ids[0][-half:], skip_special_tokens=False)

            if use_chat_template:
                tokenized_prompts = tokenizer(
                    prompt,
                    padding="longest",
                    return_tensors="pt",
                    add_special_tokens=False,
                ).to("cuda")
            else:
                tokenized_prompts = tokenizer(
                    prompt,
                    padding="longest",
                    return_tensors="pt",
                    add_special_tokens=True,
                ).to("cuda")
            batch_input_ids = tokenized_prompts.input_ids

        context_length = batch_input_ids.shape[-1]

        output = model.generate(
            **tokenized_prompts,
            output_attentions=args.output_attentions,
            max_new_tokens=output_max_len,
            min_new_tokens=1,
            num_beams=1,
            do_sample=False,
            temperature=1.0,
            eos_token_id=[tokenizer.eos_token_id],
            pad_token_id=tokenizer.eos_token_id,
        )

        batch_outputs = tokenizer.batch_decode(
            [output[0][context_length:]], skip_special_tokens=True
        )
        batch_generations = batch_outputs
        torch.cuda.empty_cache()

        for j in range(args.eval_batch_size):
            example = {}
            example["prompt"] = batch_prompts[j]
            example["input"] = batch_inputs[j]
            example["answers"] = batch_answers[j]
            example["pred"] = batch_generations[j]
            example["length"] = batch_lengths[j]

            fout.write(json.dumps(example) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42, help="")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, default="")
    parser.add_argument("--lookahead_module_path", type=str, default=None)
    parser.add_argument("--use_fast_tokenizer", type=bool, default=True, help="")
    parser.add_argument("--output_attentions", type=bool, default=False, help="")
    parser.add_argument(
        "--max_num_examples",
        type=int,
        default=None,
        help="maximum number of examples to evaluate per task.",
    )
    parser.add_argument(
        "--sample_method",
        type=str,
        default="topk",
        choices=["random", "topk"],
        help="how to sample the examples.",
    )
    parser.add_argument(
        "--eval_batch_size", type=int, default=1, help="batch size for evaluation."
    )
    parser.add_argument("--use_cache", type=bool, default=True, help="")
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="flash_attention_2",
        choices=["flash_attention_2", "sdpa", "eager"],
    )
    parser.add_argument(
        "--method", type=str, default="FullKV", choices=["FullKV", "LookaheadKV"]
    )
    parser.add_argument(
        "--use_chat_template",
        type=bool,
        default=False,
        help="apply chat template or not",
    )

    # Eviction Arguments
    parser.add_argument("--max_capacity_prompts", type=int, default=-1, help="")
    parser.add_argument("--pooling", type=str, default="maxpool", help="")
    parser.add_argument("--kernel_size", type=int, default=7, help="")
    parser.add_argument("--reduction", type=str, default="mean", help="")

    args = parser.parse_args()

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, use_fast=args.use_fast_tokenizer, padding_side="left"
    )

    if args.method.lower() == "lookaheadkv":
        from lookaheadkv import (
            patch_model,
            set_config,
        )

        patch_model()

        config = AutoConfig.from_pretrained(args.model_path)
        config = set_config(config, args)

        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            config=config,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="auto",
            attn_implementation=args.attn_implementation,
            trust_remote_code=True,
        )

        lookahead_modules = load_file(args.lookahead_module_path)
        model.load_state_dict(lookahead_modules, strict=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="auto",
            use_cache=args.use_cache,
            attn_implementation=args.attn_implementation
        )

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model.eval()

    model_id = ""
    if "llama3" in args.model_path.lower():
        model_id = "llama3"
    elif "qwen3" in args.model_path.lower():
        model_id = "qwen3"

    if not args.use_chat_template:
        model_id = f"base_{model_id}"

    for context_length in context_length_list:
        for idx, task in enumerate(datasets):
            # All arguments
            print(f"Dataset {task} - {idx + 1}/{len(datasets)}")
            print(
                f"Working on context length {context_length}, max_capacity_prompts: {args.max_capacity_prompts}, dataset: {task} - {idx}/{len(datasets)}"
            )

            args.context_length = context_length
            args.task = task
            args.data_file = os.path.join(args.dataset_path, f"{model_id}/{context_length}/data/{args.task}/validation.jsonl")

            main(args)
