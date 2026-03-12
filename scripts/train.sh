#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES="0"

MODEL_PATH="path/to/base_models"
DATASET_PATH="path/to/long_sft_model_generated_response.jsonl"
RESULT_PATH="results"

cd "path/to/LookaheadKV"

python -m train.train \
  --model_path "${MODEL_PATH}" \
  --dataset_path "${DATASET_PATH}" \
  --eval_on_start
