#!/bin/bash

DATASET="<dataset>"

# Variables for Simulate Model
SIMULATE_MODEL_PATH="<simulate_model_name_or_path>"
SIMULATE_ADAPTER_PATH="<simulate_adapter_name_or_path>"
SIMULATE_EXPORT_DIR="<simulate_export_dir>"

# Variables for Reward Model
REWARD_MODEL_PATH="<reward_model_name_or_path>"
REWARD_ADAPTER_PATH="<reward_adapter_name_or_path>"
REWARD_EXPORT_DIR="<reward_export_dir>"


# 1. Export simulate model
CUDA_VISIBLE_DEVICES=0 python src/export_model.py \
--model_name_or_path "$SIMULATE_MODEL_PATH" \
--adapter_name_or_path "$SIMULATE_ADAPTER_PATH" \
--template llama3 \
--finetuning_type lora \
--use_dora \
--export_dir "$SIMULATE_EXPORT_DIR" \
--export_size 2 \
--export_legacy_format False

# 2. Start simulate LLM API service in the background
CUDA_VISIBLE_DEVICES=0 API_PORT=8101 MODEL_NAME=simulate nohup python src/llm_api.py \
--model_name_or_path "$SIMULATE_EXPORT_DIR" \
--template llama3 \
--temperature 0.0 >> result_Llama-3.1-8B-Instruct_api_${DATASET}_simulate.log 2>&1 &

# 3. Export reward model
CUDA_VISIBLE_DEVICES=0 python src/export_model.py \
--model_name_or_path "$REWARD_MODEL_PATH" \
--adapter_name_or_path "$REWARD_ADAPTER_PATH" \
--template llama3 \
--finetuning_type lora \
--use_dora \
--export_dir "$REWARD_EXPORT_DIR" \
--export_size 2 \
--export_legacy_format False

# 4. Start reward LLM API service in the background
CUDA_VISIBLE_DEVICES=0 API_PORT=8102 MODEL_NAME=reward nohup python src/llm_api.py \
--model_name_or_path "$REWARD_EXPORT_DIR" \
--template llama3 \
--temperature 0.0 >> result_Llama-3.1-8B-Instruct_api_${DATASET}_reward.log 2>&1 &

# Wait for both API services to initialize and load the weights into memory
sleep 20

# 5. Run test task in the background
CUDA_VISIBLE_DEVICES=0 nohup python run_explore.py \
--llm_simulate_name 8101/simulate \
--llm_reward_name 8102/reward \
--base Llama-3.1-8B-Instruct \
--task test \
--dataset "$DATASET" >> result_Llama-3.1-8B-Instruct_test_${DATASET}.log 2>&1 &