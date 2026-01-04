import os
import argparse
import jsonlines
import torch
import json
from tqdm import tqdm
from openai import OpenAI
from multiprocessing import Pool, current_process, cpu_count
from openai import OpenAI

# 设置 API key 和 API base URL
api_key = "sk-af4714d3b0d641f5b2713fa6ba0d432c"
# api_key = "sk-c141c2a3e6874f14a40990d6c2bb488d"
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
    s = '以下是{}个样例以供参考：\n'.format(fs_num)
    for index,example in enumerate(examples):
        inp, spo_list = example
        spo_list_str = []
        for item in spo_list:
            spo_list_str.append('（{}||{}||{}||{}||{}）'.format(item['subject'], item['subject_type'], item['predicate'], item['object']['@value'], item['object_type']['@value']))
        s += '# 样例{}\n输入文本：{}\n输出：{}\n\n'.format(index+1, inp, '，'.join(spo_list_str))
    return s.strip()

def main(args):
    num_processes = 40
    model_name = args.model_name  # 使用命令行传入的模型路径

    print('model_name:{}'.format(model_name))


    read_dir = 'xxx/ori/CMeIE-V2'
    with open(os.path.join(read_dir, '53_schemas.json'), 'r') as f:
        trip_types_list = json.load(f)
    trip_types = sorted(set([data['predicate'] for data in trip_types_list]))
    ent_type_list = []
    for data in trip_types_list:
        ent_type_list.append(data['subject_type'])
        ent_type_list.append(data['object_type'])
    ent_types = sorted(set(ent_type_list), reverse=True)
    with jsonlines.open(os.path.join(read_dir, 'CMeIE-V2_dev.jsonl'), 'r') as f:
        datas = [data for data in f]
    print('len datas:{}'.format(len(datas)))
    test_prompt = '你好'
    messages = [{"role": "user", "content": test_prompt}]
    chat_completion = client.chat.completions.create(
        messages=messages,
        model=model_name,
        temperature = args.temperature,
        extra_body={"enable_thinking": False},
    )
    output = chat_completion.choices[0].message.content
    print('test prompt output:{}'.format(output))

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
        texts = [inp_prompt.format(
            relation_list='，'.join(trip_types),
            entity_list='，'.join(ent_types),
            text=data['text'],
            icl = icl_str
        ) for data in datas]
    os.makedirs(output_dir, exist_ok=True)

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
