import os
import argparse
from vllm import LLM, SamplingParams
import jsonlines
import torch
import json

def get_fs_str(examples, fs_num):
    examples = examples[:fs_num]
    s = '以下是{}个样例以供参考：\n'.format(fs_num)
    for index,example in enumerate(examples):
        inp, spo_list = example
        spo_list_str = []
        for item in spo_list:
            spo_list_str.append('（{}||{}||{}||{}||{}）'.format(item['subject'], item['subject_type'], item['predicate'], item['object']['@value'], item['object_type']['@value']))
        s += '# 样例{}\n输入文本：{}\n输出：{}\n\n'.format(index+1, inp, '，'.join(spo_list_str))
    return s.strip()

def main(args):
    model_path = args.model_path  # 使用命令行传入的模型路径
    temperature = args.temperature

    sampling_params = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=2000)
    print('model_path:{}'.format(model_path))
    print('device_count:{}'.format(torch.cuda.device_count()))
    print('temperature:{}'.format(temperature))
    llm = LLM(
        model=model_path,
        tensor_parallel_size=torch.cuda.device_count(),
        gpu_memory_utilization = args.gpu_usage,
        max_model_len=4000,
        trust_remote_code = True
    )
    tokenizer = llm.get_tokenizer()

    read_dir = 'xxx/ori/CMeIE-V2'
    with open(os.path.join(read_dir, '53_schemas.json'), 'r') as f:
        trip_types_list = json.load(f)
    trip_types = sorted(set([data['predicate'] for data in trip_types_list]))
    ent_type_list = []
    for data in trip_types_list:
        ent_type_list.append(data['subject_type'])
        ent_type_list.append(data['object_type'])
    ent_types = sorted(set(ent_type_list), reverse=True)
    with jsonlines.open(os.path.join(read_dir, 'CMeIE-V2_train.jsonl'), 'r') as f:
        datas = [data for data in f]
    
    inp_prompt = '''当前你是一个资深的信息提取的专家。你的任务是从给定文本中，抽取关系五元组。
具体来说，先从给定文本中抽取主客体实体对，并基于主客体实体对从给定实体列表中提取主客体的实体类型，然后基于主客实体对及其对应的实体类型从给定关系列表中提取可能的关系。
给定的实体类型列表：[{entity_list}]
给定的关系列表：[{relation_list}]
任务的输出形式是：（主体||主体类型||关系类型||客体||客体类型）
{icl}

# 当前数据
输入文本：{text}
'''
    examples = [
        ('产后抑郁症@区分产后抑郁症与轻度情绪失调（产后忧郁或“婴儿忧郁”）是重要的，因为轻度情绪失调不需要治疗。',[{"predicate": "鉴别诊断", "subject": "产后抑郁症", "subject_type": "疾病", "object": {"@value": "轻度情绪失调"}, "object_type": {"@value": "疾病"}}]),
        ('唇腭裂@ ### 腭瘘 | 存在差异 | 低 大约 10% 至 20% 颚成形术发生腭瘘。 唇腭裂@腭瘘发生机率与婴儿伤口，营养状况，外科技术和其他因素相关。',[{"predicate": "风险评估因素", "subject": "腭瘘", "subject_type": "疾病", "object": {"@value": "婴儿伤口"}, "object_type": {"@value": "社会学"}}, {"predicate": "风险评估因素", "subject": "腭瘘", "subject_type": "疾病", "object": {"@value": "营养状况"}, "object_type": {"@value": "社会学"}}, {"predicate": "风险评估因素", "subject": "腭瘘", "subject_type": "疾病", "object": {"@value": "外科技术"}, "object_type": {"@value": "社会学"}}]),
        ('脐肉芽肿（umbilical granuloma)是指断脐后创面受异物刺激、反复摩擦或感染等,在局部形成小的肉芽组织增生。脐肉芽组织表面湿润，有少许黏液或黏液脓性渗出物，可用碘伏一日数次清洁肉芽组织表面，预后良好。',[{"predicate": "药物治疗", "subject": "脐肉芽肿", "subject_type": "疾病", "object": {"@value": "碘伏"}, "object_type": {"@value": "药物"}}, {"predicate": "预后状况", "subject": "脐肉芽肿", "subject_type": "疾病", "object": {"@value": "良好"}, "object_type": {"@value": "预后"}}]),
    ]
    fs_nums = [3]
    for fs_num in fs_nums:
        icl_str = get_fs_str(examples, fs_num)
        print('icl_str:{}'.format(icl_str))
        ori_output_dir = './output'
        output_dir = os.path.join(ori_output_dir, '{}_temp_{}_fs_{}'.format(model_path.split('/')[-1], temperature, fs_num))
        os.makedirs(output_dir, exist_ok=True)
        texts = [inp_prompt.format(
            relation_list='，'.join(trip_types),
            entity_list='，'.join(ent_types),
            text=data['text'],
            icl = icl_str
        ) for data in datas]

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
        # with open(os.path.join(output_dir, 'ori_res.pkl'), 'wb') as fw:
        #     pickle.dump(outputs, fw)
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
