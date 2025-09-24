#!/bin/bash
# Environment Variables
# export NCCL_P2P_DISABLE=1
# export NCCL_IB_DISABLE=1
export HF_ENDPOINT=https://hf-mirror.com
# export CUDA
export DEBUG_MODE="true" # Enable Debug if you want to see the rollout of model during RL
export LOG_PATH="./debug_log_2b.txt"

# For resume training:  --resume_from_checkpoint Model_Path \
# Set temporal to choose between T-GRPO and GRPO, and len_control to enable or disable the length control reward.


export CUDA_HOME=/usr/local/cuda-11.8
# export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Log Arguments
export WANDB_PROJECT=videollama3_qwen2.5_2b


CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node="8" \
    --nnodes="1" \
    --node_rank="0" \
    --master_addr="127.0.0.1" \
    --master_port="12345" \
    videollama3/train_GRPO.py \
    --output_dir "./log/videollama3_2B-R1" \
    --torch_dtype "bfloat16" \
    --model_type videollama3_qwen2 \
    --model_name_or_path "path_to_at-sft+cold_start" \
    --dataset_name "path_to_VSB-R1-RL-25k" \
    --deepspeed local_scripts/zero3_offload.json \
    --max_prompt_length 10000 \
    --max_completion_length 768 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-6 \
    --lr_scheduler_type "cosine" \
    --weight_decay 0.01 \
    --logging_steps 1 \
    --gradient_checkpointing true \
    --temporal false \
    --len_control true \
    --attn_implementation flash_attention_2 \
    --max_pixels 401408 \
    --num_train_epochs 1 \
    --run_name VSB-R1 \
    --save_steps 200 \
    --beta 0.04 \
    --max_grad_norm 5 \
    --save_only_model false \
    --num_generations 6 \
    --vision_encoder DAMO-NLP-SG/SigLIP-NaViT\
    --mm_projector_type mlp2x_gelu \
    --image_merge_size 8 \
    --video_merge_size 8 \
    --fps 1 \
    --max_frames 120 \
    --model_max_length 10000 \
    --mm_max_length 6000 \
    --use_token_compression True \
    --llm_lr 1e-6 \
    --mm_projector_lr 1e-5 \
    --warmup_ratio 0.03 \
    --bf16 True \
    --tf32 False \
    --fp16 False \
    --learnable_tokens True
