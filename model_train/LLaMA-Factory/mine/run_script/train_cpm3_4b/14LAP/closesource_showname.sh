cd ../../../../

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export CUDA_VISIBLE_DEVICES=2

llamafactory-cli train \
    --use_unsloth true \
    --stage sft \
    --model_name_or_path llm_model_dir/MiniCPM3-4B \
    --do_train \
    --lora_rank 8 \
    --lora_alpha 16 \
    --dataset 14LAP_closesource_showname \
    --template cpm3 \
    --finetuning_type lora \
    --lora_target all \
    --output_dir dir_to_save_model/14LAP/MiniCPM3-4B/closesource_showname_1e-4 \
    --overwrite_cache \
    --overwrite_output_dir \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 16 \
    --lr_scheduler_type cosine \
    --logging_steps 10.0 \
    --save_steps 200 \
    --learning_rate 1e-4 \
    --num_train_epochs 12 \
    --plot_loss \
    --preprocessing_num_workers  48 \
    --bf16 \
    --cutoff_len 8000 \
    --ddp_timeout 180000 \
    --trust_remote_code True

