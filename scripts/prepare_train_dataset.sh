#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES="0"

MODEL_PATH="path/to/base_models"
DATASET="allenai/tulu-3-sft-olmo-2-mixture" # Example
SAVE_PATH="data/long_sft_model_generated_response.jsonl"
NUM_SAMPLES=500

cd "path/to/LookaheadKV"

python train/generate_data.py \
  --model_path "${MODEL_PATH}" \
  --save_path "${SAVE_PATH}" \
  --dataset "${DATASET}" \
  --num_samples 500
