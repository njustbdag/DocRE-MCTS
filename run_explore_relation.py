import sys
from tqdm import tqdm
import json
import requests
import argparse
import os


def get_params():
    parser = argparse.ArgumentParser(description="Run inference script.")
    parser.add_argument("--node", type=int, required=False, help="node_num", default=0)
    parser.add_argument("--dataset", type=str, required=True, help="dataset name", default="docred")
    parser.add_argument("--do_sample", type=str, required=False, default="true")
    parser.add_argument("--temperature", type=str, required=False, default="0.95")
    parser.add_argument("--top_p", type=str, required=False, default="0.6")
    parser.add_argument("--top_k", type=str, required=False)
    parser.add_argument("--max_new_tokens", type=int, required=False)
    parser.add_argument("--llm_relation_name", type=str, help="Name of the llm", default="8103/relation")
    parser.add_argument("--base", type=str, help="base model", default="Llama-3.1-8B-Instruct")
    parser.add_argument("--task", required=False, default="test")

    args = parser.parse_args()
    return args

templates = {"relation_list_template": "Given a passage: \"{sentences}\"\nList any underlying relations.",}


inverse_relation_mapping = {
    "has part": "part of",
    "part of": "has part",
    "participant": "participant in",
    "participant in": "participant",
    "follows": "followed by",
    "followed by": "follows",
    "capital": "capital of",
    "capital of": "capital",
    "replaced by": "replaces",
    "replaces": "replaced by",
    "father": "child",
    "mother": "child",
    "spouse": "spouse",
    "members": "member of",
    "member of": "members",
    "ethnic group": "ethnicity of people",
    "ethnicity of people": "ethnic group",
    "sports team of location": "sports team location of teams",
    "sports team location of teams": "sports team of location"
}


def split_data_by_cuda_id(evaluation_data, cuda_id, node=0, worker_num=1):
    """
    :param evaluation_data:
    :param cuda_id:
    :param node:
    :param worker_num:
    :return:
    """
    import torch
    gpus_count = torch.cuda.device_count()
    total_cards = worker_num * gpus_count
    global_cuda_id = node * gpus_count + cuda_id
    data_size = len(evaluation_data)
    data_per_card, remainder = divmod(data_size, total_cards)
    start_idx = global_cuda_id * data_per_card
    if global_cuda_id < remainder:
        start_idx += global_cuda_id
        data_per_card += 1
    else:
        start_idx += remainder
    end_idx = start_idx + data_per_card
    cuda_data = evaluation_data[start_idx:end_idx]
    print(len(cuda_data))
    return cuda_data


def get_test_data(args):
    """
    :param cuda_id:
    :param data_path:
    :param node:
    :param save_path:
    :param worker_num:
    :return:
    """
    cuda_id, data_path, node, save_path, worker_num = args.local_rank, args.data_path, args.node, args.save_path, args.worker_num
    processed_data = []
    seen_passages = set()
    processed_ids = set(item['data_from'] for item in processed_data)
    data = json.load(open(data_path))
    to_process = [sample for sample in data if sample['data_from'] not in processed_ids]
    print(f"total: {len(data)}, remain {len(to_process)} to process")
    if to_process:
        data = split_data_by_cuda_id(to_process, cuda_id, node, worker_num)
        return data
    else:
        return []


relations_description = json.load(open("./Re-DocRED/data/relation_description_redocred.json"))


def get_fixed_relation(ori_relations_list):
    """
    :param ori_relations_list:
    :return:
    """
    relations = []
    for r in ori_relations_list.split("\n"):
        r = r.strip()
        if r not in relations_description:
            continue
        else:
            relations.append(r)
            if r in inverse_relation_mapping:
                relations.append(inverse_relation_mapping.get(r))
    relations = list(set(relations))
    return relations


def loras_RHF_desc(args):
    """
    :param model:
    :param tokenizer:
    :param cuda_id:
    :param node:
    :param worker_num:
    :param data_path:
    :param save_path:
    :param template_version:
    :return:
    """
    data = json.load(open(args.data_path, encoding='utf-8'))
    for sample in tqdm(data):
        sentence = sample['paragraph']
        print("sentence: ", sentence)
        relations_prompt = templates["relation_list_template"].format(sentences=sentence)
        ori_relations_list = requests.post(llm_relation, json={"input": relations_prompt, "output": []}).json()[0][0]
        print("ori relations: ", ori_relations_list)
        relations = get_fixed_relation(ori_relations_list)
        print("fixed relations: ", relations)
        with open(f"{args.base_dir}/relation_retrival/relation_predict.json", "a") as file:
            json.dump(relations, file)
            file.write('\n')


if __name__ == '__main__':
    args = get_params()
    llm_relation = f'http://localhost:{args.llm_relation_name}'
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    if args.datset == 'docred':
        args.base_dir = './DocRED/data'
    else:
        args.base_dir = './Re-DocRED/data'
    args.data_path = os.path.join(args.base_dir, '/train_preprocessed.json')

    loras_RHF_desc(args)


