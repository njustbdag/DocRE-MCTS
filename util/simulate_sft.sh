#!/bin/bash

DATASET="<your_dataset>"
MODEL_PATH="<your_model_name_or_path>"
OUTPUT_DIR="<your_output_dir>"

# Set the GPUs to be used
export CUDA_VISIBLE_DEVICES=0,1,2,3

nohup deepspeed --num_gpus 4 --master_port=9901 src/train.py \
    --model_name_or_path "${MODEL_PATH}" \
    --stage sft \
    --do_train \
    --finetuning_type lora \
    --lora_target q_proj,v_proj \
    --dataset "${DATASET}" \
    --template llama3 \
    --cutoff_len 4096 \
    --overwrite_cache \
    --output_dir "${OUTPUT_DIR}" \
    --logging_steps 10 \
    --save_steps 10000 \
    --plot_loss \
    --overwrite_output_dir \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 2e-5 \
    --num_train_epochs 2 \
    --lr_scheduler_type cosine \
    --bf16 >> "result_Llama-3.1-8B-Instruct_sft_${DATASET}_simulate.log" 2>&1 &