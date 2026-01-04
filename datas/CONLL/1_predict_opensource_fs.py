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

    read_dir = 'xxx/ori/conllpp'
    
    with jsonlines.open(os.path.join(read_dir, 'processed_train.jsonl'), 'r') as f:
        datas = [data for data in f]
    
    examples = [
{"text": "EU rejects German call to boycott British lamb .", "entities": [{"entity_name": "EU", "entity_type": "ORG"}, {"entity_name": "German", "entity_type": "MISC"}, {"entity_name": "British", "entity_type": "MISC"}]},
{"text": "Germany 's representative to the European Union 's veterinary committee Werner Zwingmann said on Wednesday consumers should buy sheepmeat from countries other than Britain until the scientific advice was clearer .", "entities": [{"entity_name": "Germany", "entity_type": "LOC"}, {"entity_name": "European Union", "entity_type": "ORG"}, {"entity_name": "Werner Zwingmann", "entity_type": "PER"}, {"entity_name": "Britain", "entity_type": "LOC"}]},
{"text": "A rare early handwritten draft of a song by U.S. guitar legend Jimi Hendrix was sold for almost $ 17,000 on Thursday at an auction of some of the late musician 's favourite possessions .", "entities": [{"entity_name": "U.S.", "entity_type": "LOC"}, {"entity_name": "Jimi Hendrix", "entity_type": "PER"}]}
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
