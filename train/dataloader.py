import os
from typing import Optional, Dict, Any

from datasets import load_dataset
from transformers import PreTrainedTokenizerBase


def _default_llama3_prompt_response_split(
    rendered_text: str,
    *,
    bos_token: str = "<|begin_of_text|>",
    delimiter_user: str = "<|start_header_id|>user<|end_header_id|>\n\n",
    delimiter_assistant: str = "<|start_header_id|>assistant<|end_header_id|>\n\n",
) -> Dict[str, str]:
    # Remove system prompt by dropping everything before the first user delimiter
    if delimiter_user in rendered_text:
        rendered_text = bos_token + delimiter_user + delimiter_user.join(
            rendered_text.split(delimiter_user)[1:]
        )
    else:
        # Fallback: ensure BOS at least
        rendered_text = bos_token + rendered_text

    # Split user prompt and last assistant response
    splits = rendered_text.split(delimiter_assistant)
    if len(splits) < 2:
        # Not a valid sample for this format
        return {"prompt": "", "response": ""}

    prompt = delimiter_assistant.join(splits[:-1]) + delimiter_assistant
    response = splits[-1]
    return {"prompt": prompt, "response": response}


def load_tokenized_dataset(
    dataset_path: str,
    tokenizer: PreTrainedTokenizerBase,
    *,
    dataset_split: str = "train",
    text_field: str = "text",
    cache_dir: Optional[str] = None,
    max_length: int = 4096,
    test_size: float = 0.005,
    seed: int = 19,
    add_system_prompt: bool = False,
) -> Any:
    dataset = load_dataset("json", data_files=dataset_path)

    def tokenize_one(example):
        # Expect example[text_field] to be something accepted by tokenizer.apply_chat_template
        rendered = tokenizer.apply_chat_template(
            example[text_field],
            tokenize=False,
            add_system_prompt=add_system_prompt,
        )

        split = _default_llama3_prompt_response_split(rendered)
        if not split["prompt"] or not split["response"]:
            return {
                "input_ids_prompt": None,
                "attention_mask_prompt": None,
                "input_ids_response": None,
                "attention_mask_response": None,
            }

        enc_prompt = tokenizer(split["prompt"], add_special_tokens=False)
        enc_resp = tokenizer(split["response"], add_special_tokens=False)

        if len(enc_prompt["input_ids"]) + len(enc_resp["input_ids"]) > max_length:
            return {
                "input_ids_prompt": None,
                "attention_mask_prompt": None,
                "input_ids_response": None,
                "attention_mask_response": None,
            }

        return {
            "input_ids_prompt": enc_prompt["input_ids"],
            "attention_mask_prompt": enc_prompt["attention_mask"],
            "input_ids_response": enc_resp["input_ids"],
            "attention_mask_response": enc_resp["attention_mask"],
        }

    # remove unwanted columns for collating
    columns_to_remove = list(dataset[dataset_split].features.keys())

    tokenized = (
        dataset.map(tokenize_one, batched=False, remove_columns=columns_to_remove)
        .filter(lambda x: x["input_ids_prompt"] is not None)
    )

    tokenized = tokenized[dataset_split].train_test_split(
        test_size=test_size, seed=seed
    )

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        dataset_name = os.path.basename(dataset_path)
        save_path = os.path.join(cache_dir, f"{dataset_name}_{max_length}")
        tokenized.save_to_disk(save_path)

    return tokenized