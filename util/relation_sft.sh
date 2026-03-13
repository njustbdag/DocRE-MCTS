#!/bin/bash

DATASET="<dataset>"
MODEL_PATH="<model_name_or_path>"
OUTPUT_DIR="<output_dir>"

# Set the GPUs to be used
export CUDA_VISIBLE_DEVICES=0

nohup deepspeed --num_gpus 1 --master_port=9903 src/train.py \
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
--save_steps 100 \
--plot_loss \
--overwrite_output_dir \
--per_device_train_batch_size 4 \
--gradient_accumulation_steps 4 \
--learning_rate 5e-5 \
--num_train_epochs 6 \
--lr_scheduler_type cosine \
--bf16 >> "result_Llama-3.1-8B-Instruct_sft_${DATASET}_relation.log" 2>&1 &