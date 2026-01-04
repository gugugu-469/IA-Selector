import os
import argparse
from vllm import LLM, SamplingParams
import jsonlines
import torch
import json

def main(args):
    model_path = args.model_path
    temperature = args.temperature
    pred_path = args.pred_path
    sub_dir_name_1 = os.path.basename(os.path.dirname(pred_path))
    sub_dir_name_2 = os.path.basename(os.path.dirname(os.path.dirname(pred_path)))
    sub_dir_name_3 = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(pred_path))))
    model_sub_dir_name_1 = os.path.basename(model_path)
    model_sub_dir_name_2 = os.path.basename(os.path.dirname(model_path))
    model_sub_dir_name_3 = os.path.basename(os.path.dirname(os.path.dirname(model_path)))
    out_dir = 'output'
    out_dir = os.path.join(out_dir, sub_dir_name_3, sub_dir_name_2, sub_dir_name_1, '{}_{}_{}'.format(model_sub_dir_name_3, model_sub_dir_name_2, model_sub_dir_name_1))
    os.makedirs(out_dir, exist_ok = True)

    if 'CMeIE' in model_path:
        max_tokens = 6000
    elif 'CONLL' in model_path:
        max_tokens = 5000
    else:
        assert '14LAP' in model_path
        max_tokens= 2000

    sampling_params = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=100)
    print('model_path:{}'.format(model_path))
    print('pred_path:{}'.format(pred_path))
    print('out_dir:{}'.format(out_dir))
    print('device_count:{}'.format(torch.cuda.device_count()))
    print('temperature:{}'.format(temperature))
    llm = LLM(
        model=model_path,
        max_model_len=max_tokens,
        tensor_parallel_size=torch.cuda.device_count(),
        gpu_memory_utilization = args.gpu_usage,
        trust_remote_code = True
    )
    tokenizer = llm.get_tokenizer()

    with jsonlines.open(pred_path, 'r') as f:
        datas = [data for data in f]

    prompts = []
    for data in datas:
        messages = [{"role": "user", "content": data['instruction']}]
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        prompts.append(prompt)

    outputs = llm.generate(prompts, sampling_params)
    processed_output = []
    for prompt, output in zip(prompts, outputs):
        prompt_text = output.prompt
        generated_text = output.outputs[0].text
        processed_output.append(generated_text)
    with jsonlines.open(os.path.join(out_dir, 'result.jsonl'), 'w') as f:
        for prompt, output in zip(prompts, processed_output):
            data = {
                'input': prompt,
                'output': output
            }
            f.write(data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run vllm model generation.")
    parser.add_argument("--pred_path", type=str, required=True, help="Path to the model.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model.")
    parser.add_argument("--gpu_usage", type=float, required=True, help="Path to the model.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature")
    args = parser.parse_args()
    main(args)
