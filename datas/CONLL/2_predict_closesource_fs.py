import os
import argparse
import jsonlines
import torch
import json
from tqdm import tqdm
from openai import OpenAI
from multiprocessing import Pool, current_process, cpu_count
from openai import OpenAI

## 全局的参数
fs_num_dict = {
    1:'one',
    2:'two',
    3:'three'
}
with open('xxx/ori/conllpp/entity_types.json','r') as f:
    entity_types = json.load(f)
entity_types = [item.strip() for item in entity_types]
inp_prompt = '''You are currently a senior expert in named entity recognition.  
Your task is to extract entity tuples (entity||entity type) from the given text, where the entity types are from a pre-defined entity type list.

Given the list of entity types: {entity_types}
The output format of the task is: (Entity||Entity Type)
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


def process_chunk(args):
    chunk_texts, model_name, output_dir, process_index = args
    process_id = current_process().pid
    out_path = os.path.join(output_dir, f"result_{process_index}.jsonl")
    results = []
    for text in tqdm(chunk_texts, desc=f"PID {process_id}", position=process_id % 10):
        messages = [{"role": "user", "content": text}]
        try:
            chat_completion = client.chat.completions.create(
                messages=messages,
                model=model_name,
            )
            output = chat_completion.choices[0].message.content
        except Exception as e:
            print(f"[PID {process_id}] error: {e}")
            output = "null"
        results.append({'text': text, 'output': output})
    with jsonlines.open(out_path, 'w') as writer:
        for item in results:
            writer.write(item)
    return out_path

def get_fs_str(examples, fs_num):
    examples = examples[:fs_num]
    s = 'Below are {} examples for reference:\n'.format(fs_num_dict[fs_num])
    for index,example in enumerate(examples):
        inp, oup = process_data_icl(example)
        s += '# Example {}\n{}\nOutput:\n{}\n\n'.format(fs_num_dict[index+1], inp, oup.strip())
    return s.strip()

def process_data(data, icl):
    inp = inp_prompt.format(entity_types = entity_types,text=data['text'], icl = icl)
    entities = [(item['entity_name'],item['entity_type']) for item in data['entities']]
    processed_entities = []
    for spo_item in entities:
        if spo_item not in processed_entities:
            processed_entities.append(spo_item)
    oup = '\n'.join(['({}||{})'.format(item[0].strip(),item[1].strip()) for item in processed_entities])
    oup = '```\n' + oup.strip() + '\n```'
    return inp, oup

def process_data_icl(data):
    inp = 'Given text: "{}"'.format(data['text'])
    entities = [(item['entity_name'],item['entity_type']) for item in data['entities']]
    processed_entities = []
    for spo_item in entities:
        if spo_item not in processed_entities:
            processed_entities.append(spo_item)
    oup = '\n'.join(['({}||{})'.format(item[0].strip(),item[1].strip()) for item in processed_entities])
    oup = '```\n' + oup.strip() + '\n```'
    return inp, oup

def main(args):
    num_processes = 10
    model_name = args.model_name  # 使用命令行传入的模型路径

    print('model_name:{}'.format(model_name))


    

    test_prompt = '你好'
    messages = [{"role": "user", "content": test_prompt}]
    chat_completion = client.chat.completions.create(
        messages=messages,
        model=model_name,
        extra_body={"enable_thinking": False},
        temperature = args.temperature
    )
    output = chat_completion.choices[0].message.content
    print('test prompt output:{}'.format(output))

    read_dir = 'xxx/ori/conllpp'
    
    with jsonlines.open(os.path.join(read_dir, 'processed_test.jsonl'), 'r') as f:
        datas = [data for data in f]
    
    examples = [
{"text": "EU rejects German call to boycott British lamb .", "entities": [{"entity_name": "EU", "entity_type": "ORG"}, {"entity_name": "German", "entity_type": "MISC"}, {"entity_name": "British", "entity_type": "MISC"}]},
{"text": "Germany 's representative to the European Union 's veterinary committee Werner Zwingmann said on Wednesday consumers should buy sheepmeat from countries other than Britain until the scientific advice was clearer .", "entities": [{"entity_name": "Germany", "entity_type": "LOC"}, {"entity_name": "European Union", "entity_type": "ORG"}, {"entity_name": "Werner Zwingmann", "entity_type": "PER"}, {"entity_name": "Britain", "entity_type": "LOC"}]},
{"text": "A rare early handwritten draft of a song by U.S. guitar legend Jimi Hendrix was sold for almost $ 17,000 on Thursday at an auction of some of the late musician 's favourite possessions .", "entities": [{"entity_name": "U.S.", "entity_type": "LOC"}, {"entity_name": "Jimi Hendrix", "entity_type": "PER"}]}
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
                if data['output'] == 'null' or data['output'].strip().endswith('Reasoned for a couple of seconds') or data['output'] == 'None':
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
    print('texts:{}'.format(len(texts)))
    chunk_size = (len(texts) + num_processes - 1) // num_processes
    chunks = [texts[i:i+chunk_size] for i in range(0, len(texts), chunk_size)]
    args_list = [(chunk, model_name, output_dir, i) for i,chunk in enumerate(chunks)]

    with Pool(processes=num_processes) as pool:
        pool.map(process_chunk, args_list)
    # processed_output = []
    # for text in tqdm(texts):
    #     messages = [{"role": "user", "content": text}]
    #     try:
    #         chat_completion = client.chat.completions.create(
    #             messages=messages,
    #             model=model_name,
    #             extra_body={"enable_thinking": False},
    #         )
    #         output = chat_completion.choices[0].message.content
    #     except Exception as e:
    #         print('error:{}'.format(e))
    #         output = 'null'
    #     processed_output.append(output)
    # with jsonlines.open(os.path.join(output_dir, 'result.jsonl'), 'w') as f:
    #     for text, output in zip(texts, processed_output):
    #         data = {
    #             'text': text,
    #             'output': output,
    #         }
    #         f.write(data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run vllm model generation.")
    parser.add_argument("--model_name", type=str, required=True, help="Path to the model.")
    parser.add_argument("--fs_num", type=int, required=True, help="Path to the model.")
    parser.add_argument("--temperature", type=float, required=True, help="Path to the model.")
    args = parser.parse_args()
    main(args)
