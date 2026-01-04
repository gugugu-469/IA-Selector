import os
import argparse
import jsonlines
import torch
import json
from tqdm import tqdm
from openai import OpenAI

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

# 设置 API key 和 API base URL
api_key = "sk-af4714d3b0d641f5b2713fa6ba0d432c"
base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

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
    model_name = args.model_name  # 使用命令行传入的模型路径

    print('model_name:{}'.format(model_name))


    

    test_prompt = '你好'
    messages = [{"role": "user", "content": test_prompt}]
    chat_completion = client.chat.completions.create(
        messages=messages,
        model=model_name,
        extra_body={"enable_thinking": False},
    )
    output = chat_completion.choices[0].message.content
    print('test prompt output:{}'.format(output))

    read_dir = 'xxx/ori/ASTE-Data-V2/14lap'
    
    with jsonlines.open(os.path.join(read_dir, 'processed_test.jsonl'), 'r') as f:
        datas = [data for data in f]
    
    examples = [
{"text": "The speed is incredible and I am more than satisfied .", "spo_list": [{"方面词": "speed", "情绪词": "incredible", "类别": "POS"}, {"方面词": "speed", "情绪词": "satisfied", "类别": "POS"}]},
{"text": "I charge it at night and skip taking the cord with me because of the good battery life .", "spo_list": [{"方面词": "battery life", "情绪词": "good", "类别": "POS"}]},
{"text": "it is of high quality , has a killer GUI , is extremely stable , is highly expandable , is bundled with lots of very good applications , is easy to use , and is absolutely gorgeous .", "spo_list": [{"方面词": "quality", "情绪词": "high", "类别": "POS"}, {"方面词": "GUI", "情绪词": "killer", "类别": "POS"}, {"方面词": "applications", "情绪词": "good", "类别": "POS"}, {"方面词": "use", "情绪词": "easy", "类别": "POS"}]}
]
    fs_num = args.fs_num
    icl_str = get_fs_str(examples, fs_num)
    ori_output_dir = './output_temp_{}'.format(args.temperature)
    output_dir = os.path.join(ori_output_dir, '{}_fs_{}'.format(model_name, fs_num))
    if os.path.exists(output_dir):
        null_datas = []
        read_path = os.path.join(output_dir, 'result.jsonl')
        with jsonlines.open(read_path, 'r') as f:
            for data in f:
                if data['output'] == 'null' or data['output'].strip().endswith('Reasoned for a couple of seconds'):
                    null_datas.append(data)
        datas = null_datas
        output_dir = os.path.join(ori_output_dir, '{}_fs_{}_extra'.format(model_name, fs_num))
        texts = [data['text'] for data in null_datas]
    else:
        texts = []
        for data in datas:
            inp, oup = process_data(data, icl = icl_str)
            texts.append(inp)
    os.makedirs(output_dir, exist_ok=True)

    processed_output = []
    for text in tqdm(texts):
        messages = [{"role": "user", "content": text}]
        try:
            chat_completion = client.chat.completions.create(
                messages=messages,
                model=model_name,
                extra_body={"enable_thinking": False},
                temperature = args.temperature
            )
            output = chat_completion.choices[0].message.content
        except Exception as e:
            print('error:{}'.format(e))
            output = 'null'
        processed_output.append(output)
    with jsonlines.open(os.path.join(output_dir, 'result.jsonl'), 'w') as f:
        for text, output in zip(texts, processed_output):
            data = {
                'text': text,
                'output': output,
            }
            f.write(data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run vllm model generation.")
    parser.add_argument("--model_name", type=str, required=True, help="Path to the model.")
    parser.add_argument("--fs_num", type=int, required=True, help="Path to the model.")
    parser.add_argument("--temperature", type=float, required=True, help="Path to the model.")
    args = parser.parse_args()
    main(args)
