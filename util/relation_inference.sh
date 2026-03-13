#!/bin/bash

# Configuration variables
DATASET="<dataset>"
MODEL_PATH="<model_name_or_path>"
ADAPTER_PATH="<adapter_name_or_path>"
EXPORT_DIR="<export_dir>"

# 1. Export model
CUDA_VISIBLE_DEVICES=0 python src/export_model.py \
    --model_name_or_path "$MODEL_PATH" \
    --adapter_name_or_path "$ADAPTER_PATH" \
    --template llama3 \
    --finetuning_type lora \
    --use_dora \
    --export_dir "$EXPORT_DIR" \
    --export_size 2 \
    --export_legacy_format False

# 2. Start LLM API service in the background
CUDA_VISIBLE_DEVICES=0 API_PORT=8103 MODEL_NAME=relation nohup python src/llm_api.py \
    --model_name_or_path "$EXPORT_DIR" \
    --template llama3 \
    --temperature 0.95 >> result_Llama-3.1-8B-Instruct_api_${DATASET}_relation.log 2>&1 &

# Wait for the API service to initialize
sleep 15

# 3. Run test task in the background
CUDA_VISIBLE_DEVICES=0 nohup python run_explore_relation.py \
    --llm_relation_name 8103/relation \
    --base Llama-3.1-8B-Instruct \
    --task test \
    --dataset "$DATASET" >> result_Llama-3.1-8B-Instruct_test_${DATASET}_relation.log 2>&1 &