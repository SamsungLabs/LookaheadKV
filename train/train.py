import argparse
import os
from datetime import datetime
from typing import List, Dict

import numpy as np
import torch
import torch.nn.functional as F

import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from transformers.models.llama.configuration_llama import LlamaConfig

from train.dataloader import load_tokenized_dataset
from train.llama_utils import LlamaAttentionLookaheadKV, LlamaModelLookaheadKV


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)


def recall_at_k(attn_resp: torch.Tensor, attn_pred: torch.Tensor, ks: List[int]) -> List[float]:
    b, nh, s = attn_resp.size()

    sorted_indices_resp = torch.argsort(attn_resp, dim=2, descending=True)
    sorted_indices_pred = torch.argsort(attn_pred, dim=2, descending=True)

    ks_eff = [k for k in ks if k <= s]
    recalls = []

    for k in ks_eff:
        t1 = sorted_indices_resp[:, :, :k].unsqueeze(3)
        t2 = sorted_indices_pred[:, :, :k].unsqueeze(2)

        match = (t1 == t2)
        row_wise_intersection_mask = match.any(dim=3)

        numerator = torch.sum(row_wise_intersection_mask, dim=2)
        denominator = float(k)  # standard recall@k: divide by k
        recall = torch.mean(numerator / denominator).item()
        recalls.append(recall)

    # If some ks were > s, pad with 0.0 to keep alignment
    if len(ks_eff) != len(ks):
        eff_map = {k: r for k, r in zip(ks_eff, recalls)}
        recalls = [eff_map.get(k, 0.0) for k in ks]

    return recalls


def kl_attention_loss(attn_resp: torch.Tensor, attn_pred: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    attn_resp = attn_resp / (attn_resp.sum(dim=-1, keepdim=True) + eps)
    attn_pred = attn_pred / (attn_pred.sum(dim=-1, keepdim=True) + eps)

    attn_pred_log = torch.log(attn_pred + eps)
    attn_resp_log = torch.log(attn_resp + eps)

    return F.kl_div(attn_pred_log, attn_resp_log, log_target=True, reduction="batchmean")


class AttentionConsistencyTrainer(Trainer):
    def forward_pass(self, input_ids_prompt, input_ids_response, use_lookahead: bool, **kwargs):
        bsz, len_prompt = input_ids_prompt.size()

        if use_lookahead:
            input_ids = input_ids_prompt
        else:
            input_ids = torch.cat([input_ids_prompt, input_ids_response], dim=1)

        return self.model(
            input_ids=input_ids,
            len_prompt=len_prompt,
            use_lookahead=use_lookahead,
            input_ids_prompt=input_ids_prompt,
            **kwargs,
        )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs_resp = self.forward_pass(**inputs, use_lookahead=False, output_attentions=True)
        outputs_pred = self.forward_pass(**inputs, use_lookahead=True, output_attentions=True)

        loss = 0.0
        num_layers = len(outputs_resp.attentions)

        for attn_resp, attn_pred in zip(outputs_resp.attentions, outputs_pred.attentions):
            # attn tensors: [b, nh, q, k]
            len_res_q = attn_resp.size(2)

            # slice keys to prompt-only region
            attn_resp = attn_resp[:, :, :, :-len_res_q]  # drop response keys
            attn_pred = attn_pred[:, :, :, :-self.model.model.lookahead_size]  # drop lookahead keys

            # reduce over Q dimension => [b, nh, s_prompt]
            attn_resp = attn_resp.mean(dim=2)
            attn_pred = attn_pred.mean(dim=2)

            # flatten heads/batch for KL
            attn_resp = attn_resp.reshape(-1, attn_resp.size(-1))
            attn_pred = attn_pred.reshape(-1, attn_pred.size(-1))

            loss = loss + kl_attention_loss(attn_resp, attn_pred, eps=1e-8)

        loss = loss / max(num_layers, 1)

        if return_outputs:
            return loss, outputs_resp
        return loss

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
        **kwargs,
    ):
        ks = self.args.eval_ks if hasattr(self.args, "eval_ks") else [32, 64, 128, 256, 512]
        dataloader = self.get_eval_dataloader(eval_dataset)

        total_loss = 0.0
        total_steps = 0
        all_recalls: Dict[int, List[float]] = {k: [] for k in ks}

        self.model.eval()
        with torch.no_grad():
            for _, inputs in enumerate(dataloader):
                outputs_resp = self.forward_pass(**inputs, use_lookahead=False, output_attentions=True)
                outputs_pred = self.forward_pass(**inputs, use_lookahead=True, output_attentions=True)

                batch_loss = 0.0
                num_layers = len(outputs_resp.attentions)

                for attn_resp, attn_pred in zip(outputs_resp.attentions, outputs_pred.attentions):
                    len_res_q = attn_resp.size(2)

                    attn_resp = attn_resp[:, :, :, :-len_res_q]
                    attn_pred = attn_pred[:, :, :, :-self.model.model.lookahead_size]

                    attn_resp = attn_resp.mean(dim=2)  # [b, nh, s_prompt]
                    attn_pred = attn_pred.mean(dim=2)

                    # recall@k uses distributions over s_prompt
                    recalls = recall_at_k(attn_resp, attn_pred, ks)
                    for k, r in zip(ks, recalls):
                        all_recalls[k].append(float(r))

                    # KL loss (flatten)
                    a_resp = attn_resp.reshape(-1, attn_resp.size(-1))
                    a_pred = attn_pred.reshape(-1, attn_pred.size(-1))
                    batch_loss = batch_loss + kl_attention_loss(a_resp, a_pred)

                batch_loss = batch_loss / max(num_layers, 1)
                total_loss += float(batch_loss)
                total_steps += 1

        metrics: Dict[str, float] = {}
        metrics[f"{metric_key_prefix}_kl_loss"] = total_loss / max(total_steps, 1)
        for k in ks:
            metrics[f"{metric_key_prefix}_recall@{k}"] = float(np.mean(all_recalls[k])) if all_recalls[k] else 0.0

        self.log(metrics)
        return metrics


def parse_args():
    p = argparse.ArgumentParser()

    # Paths
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--dataset_path", type=str, default="./data/train/Llama-3.2-1B-Instruct_tulu-3-sft-olmo-2-mixture.jsonl")
    p.add_argument("--output_dir", type=str, default="./results")
    p.add_argument("--dataset_cache_dir", type=str, default=None)

    # Dataset/tokenization
    p.add_argument("--max_length", type=int, default=4096)
    p.add_argument("--test_size", type=float, default=0.005)
    p.add_argument("--text_field", type=str, default="text")
    p.add_argument("--add_system_prompt", action="store_true")

    # Lookahead
    p.add_argument("--lookahead_size", type=int, default=32)

    # Freezing
    p.add_argument(
        "--trainable_param_substring",
        type=str,
        default="lookahead",
        help="Only parameters containing this substring will be trainable.",
    )

    # Training hyperparams
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--num_train_epochs", type=int, default=3)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--per_device_eval_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=64)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_ratio", type=float, default=0.02)
    p.add_argument("--lr_scheduler_type", type=str, default="cosine")
    p.add_argument("--optim", type=str, default="adamw_torch")
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    # Precision / device
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--torch_dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device_map", type=str, default="cuda")

    # Logging/saving/eval
    p.add_argument("--logging_steps", type=int, default=1)
    p.add_argument("--save_strategy", type=str, default="steps")
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--report_to", type=str, default="tensorboard")
    p.add_argument("--eval_strategy", type=str, default="steps")
    p.add_argument("--eval_steps", type=int, default=10)
    p.add_argument("--eval_on_start", action="store_true")
    p.add_argument("--eval_accumulation_steps", type=int, default=8)
    p.add_argument("--remove_unused_columns", action="store_true")
    p.add_argument("--torch_empty_cache_steps", type=int, default=100)

    # Eval metrics
    p.add_argument("--eval_ks", type=int, nargs="+", default=[32, 64, 128, 256, 512])

    return p.parse_args()


def str_to_torch_dtype(s: str):
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[s]


def main():
    args = parse_args()
    set_seed(args.seed)

    # Run folder
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join(args.output_dir, f"run_{run_name}")
    os.makedirs(output_dir, exist_ok=True)

    # Config/model/tokenizer
    config = LlamaConfig.from_pretrained(args.model_path)
    if not hasattr(config, "lookahead_size"):
        config.lookahead_size = args.lookahead_size
    else:
        config.lookahead_size = args.lookahead_size

    
    # Monkey-patch LookaheadKV utils
    transformers.models.llama.modeling_llama.LlamaAttention = LlamaAttentionLookaheadKV
    transformers.models.llama.modeling_llama.LlamaModel = LlamaModelLookaheadKV
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        config=config,
        device_map=args.device_map,
        torch_dtype=str_to_torch_dtype(args.torch_dtype),
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    # Freeze params except chosen subset
    for name, param in model.named_parameters():
        param.requires_grad = (args.trainable_param_substring in name)

    # Dataset
    tokenized = load_tokenized_dataset(
        args.dataset_path,
        tokenizer=tokenizer,
        cache_dir=args.dataset_cache_dir,
        max_length=args.max_length,
        test_size=args.test_size,
        seed=args.seed,
        text_field=args.text_field,
        add_system_prompt=args.add_system_prompt,
    )

    # TrainingArguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        optim=args.optim,
        max_grad_norm=args.max_grad_norm,
        bf16=args.bf16,

        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_safetensors=True,
        report_to=args.report_to,

        do_eval=True,
        eval_strategy=args.eval_strategy,
        eval_steps=args.eval_steps,
        eval_on_start=args.eval_on_start,
        eval_accumulation_steps=args.eval_accumulation_steps,

        # keep custom columns for our forward_pass signature
        remove_unused_columns=args.remove_unused_columns,

        torch_empty_cache_steps=args.torch_empty_cache_steps,
    )

    # attach eval ks to args so trainer can read it
    training_args.eval_ks = args.eval_ks

    trainer = AttentionConsistencyTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
    )

    trainer.train()


if __name__ == "__main__":
    main()