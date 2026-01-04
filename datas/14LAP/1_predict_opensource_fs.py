import os
import argparse
from vllm import LLM, SamplingParams
import jsonlines
import torch
import json
## 全局的参数
fs_num_dict = {
    1:'one',
    2:'two',
    3:'three'
}

inp_prompt = '''You are currently a senior expert in fine-grained sentiment extraction.  
Your task is to aspect sentiment triplets (Aspect Term||Opinion Term||Sentiment type) from the given text, where the sentiment types are from a pre-defined sentiment type list.

Given the list of sentiment types: ['NEG', 'NEU', 'POS']
The output format of the task is:  (Aspect Term||Opinion Term||Sentiment type) 
{icl}

# Now Data
Given text: "{text}"
'''
## ===========================================================

def get_fs_str(examples, fs_num):
    examples = examples[:fs_num]
    s = 'Below are {} examples for reference:\n'.format(fs_num_dict[fs_num])
    for index,example in enumerate(examples):
        inp, oup = process_data_icl(example)
        s += '# Example {}\n{}\nOutput:\n{}\n\n'.format(fs_num_dict[index+1], inp, oup.strip())
    return s.strip()

def process_data(data, icl):
    inp = inp_prompt.format(text=data['text'], icl = icl)
    spo_list = [(item['方面词'],item['情绪词'],item['类别']) for item in data['spo_list']]
    processed_spo_list = []
    for spo_item in spo_list:
        if spo_item not in processed_spo_list:
            processed_spo_list.append(spo_item)
    oup = '\n'.join(['({}||{}||{})'.format(item[0].strip(),item[1].strip(),item[2].strip()) for item in processed_spo_list])
    oup = '```\n' + oup.strip() + '\n```'
    return inp, oup

def process_data_icl(data):
    inp = 'Given text: "{}"'.format(data['text'])
    spo_list = [(item['方面词'],item['情绪词'],item['类别']) for item in data['spo_list']]
    processed_spo_list = []
    for spo_item in spo_list:
        if spo_item not in processed_spo_list:
            processed_spo_list.append(spo_item)
    oup = '\n'.join(['({}||{}||{})'.format(item[0].strip(),item[1].strip(),item[2].strip()) for item in processed_spo_list])
    oup = '```\n' + oup.strip() + '\n```'
    return inp, oup

def main(args):
    model_path = args.model_path  # 使用命令行传入的模型路径
    temperature = args.temperature

    sampling_params = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=1500)
    print('model_path:{}'.format(model_path))
    print('device_count:{}'.format(torch.cuda.device_count()))
    print('temperature:{}'.format(temperature))
    llm = LLM(
        model=model_path,
        max_model_len=1500,
        tensor_parallel_size=torch.cuda.device_count(),
        gpu_memory_utilization = args.gpu_usage,
        trust_remote_code = True
    )
    tokenizer = llm.get_tokenizer()

    read_dir = 'xxx/ori/ASTE-Data-V2/14lap'
    
    with jsonlines.open(os.path.join(read_dir, 'processed_train.jsonl'), 'r') as f:
        datas = [data for data in f]
    
    examples = [
{"text": "The speed is incredible and I am more than satisfied .", "spo_list": [{"方面词": "speed", "情绪词": "incredible", "类别": "POS"}, {"方面词": "speed", "情绪词": "satisfied", "类别": "POS"}]},
{"text": "I charge it at night and skip taking the cord with me because of the good battery life .", "spo_list": [{"方面词": "battery life", "情绪词": "good", "类别": "POS"}]},
{"text": "it is of high quality , has a killer GUI , is extremely stable , is highly expandable , is bundled with lots of very good applications , is easy to use , and is absolutely gorgeous .", "spo_list": [{"方面词": "quality", "情绪词": "high", "类别": "POS"}, {"方面词": "GUI", "情绪词": "killer", "类别": "POS"}, {"方面词": "applications", "情绪词": "good", "类别": "POS"}, {"方面词": "use", "情绪词": "easy", "类别": "POS"}]}
]
    fs_nums = [3]
    for fs_num in fs_nums:
        icl_str = get_fs_str(examples, fs_num)
        print('icl_str:{}'.format(icl_str))
        ori_output_dir = './output'
        output_dir = os.path.join(ori_output_dir, '{}_temp_{}_fs_{}'.format(model_path.split('/')[-1], temperature, fs_num))
        os.makedirs(output_dir, exist_ok=True)
        texts = []
        for data in datas:
            inp, oup = process_data(data, icl = icl_str)
            texts.append(inp)
        lens = []
        for text in texts:
            lens.append(len(tokenizer(text)['input_ids']))
        print('max token:{}'.format(max(lens)))
        assert max(lens) < 1500
        print('## sample:{}'.format(texts[0]))
        prompts = []
        for text in texts:
            if 'Baichuan2' in model_path:
                messages = [{"role": "user", "content": text}]
                prompt = '<reserved_106>{}<reserved_107>'.format(text)
                prompts.append(prompt)
            else:
                messages = [{"role": "user", "content": text}]
                prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                prompts.append(prompt)

        outputs = llm.generate(prompts, sampling_params)
        processed_output = []
        for prompt, output in zip(prompts, outputs):
            prompt_text = output.prompt
            generated_text = output.outputs[0].text
            processed_output.append(generated_text)
        with jsonlines.open(os.path.join(output_dir, 'result_train.jsonl'), 'w') as f:
            for prompt, text, output in zip(prompts, texts, processed_output):
                data = {
                    'input': prompt,
                    'output': output,
                    'text': text
                }
                f.write(data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run vllm model generation.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model.")
    parser.add_argument("--gpu_usage", type=float, required=True, help="Path to the model.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature")
    args = parser.parse_args()
    main(args)
