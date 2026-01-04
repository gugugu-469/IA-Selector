export CUDA_VISIBLE_DEVICES=1
cd ../



src_path=(
xx
)


export_path=(
xx
)


for i in "${!src_path[@]}"; do
    echo "src_path:${src_path[$i]}"
    python src/export_model.py \
        --model_name_or_path  /root/nas/llm_models/MiniCPM3-4B \
        --adapter_name_or_path "${src_path[$i]}" \
        --template cpm3 \
        --finetuning_type lora \
        --export_dir "${export_path[$i]}" \
        --export_size 3 \
        --export_legacy_format False \
        --trust_remote_code True
done
