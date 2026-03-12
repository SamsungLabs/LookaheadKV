#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES="0"

MODEL_PATH="path/to/base_models"
LOOKAHEAD_MODULE_PATH="path/to/lookahead_modules" # lookaheadkv/checkpoints for reproduction
RESULT_PATH="results/longbench"

cd "path/to/LookaheadKV"

python run_longbench.py \
  --method LookaheadKV \
  --model_path "${MODEL_PATH}" \
  --lookahead_module_path "${LOOKAHEAD_MODULE_PATH}" \
  --max_capacity_prompts 2048 \
  --max_num_examples 16 \
  --attn_implementation flash_attention_2 \
  --save_path "${RESULT_PATH}" \
  --use_cache True \
  --use_chat_template True

python eval_longbench.py \
  --results_dir "${RESULT_PATH}"
