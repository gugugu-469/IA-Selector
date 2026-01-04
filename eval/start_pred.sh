export VLLM_USE_V1=0
export VLLM_USE_V0=1
export CUDA_VISIBLE_DEVICES="2"

# Use Models
model_paths=(
/root/nas/llm_models/Qwen3-8B
/root/nas/llm_models/MiniCPM3-4B
)

# Run Preds Files
pred_paths=(
path_of_dataset/instruction_datas.jsonl
path_of_dataset/instruction_datas.jsonl
path_of_dataset/instruction_datas.jsonl
)
temperature=0.5
gpu_usage=0.7
# 遍历每个模型路径并运行 Python 脚本
for model_path in "${model_paths[@]}"
do
for pred_path in "${pred_paths[@]}"
do
    echo "Running with model path: ${model_path}"
    echo "Running with read path: ${pred_path}"
    python -u 1_run_predict.py --model_path "${model_path}" --pred_path "${pred_path}" --temperature "${temperature}" --gpu_usage "${gpu_usage}"
done
done
