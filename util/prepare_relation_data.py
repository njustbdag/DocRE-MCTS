import os
import json
import argparse
from tqdm import tqdm
import random

templates = {"relation_list_template": "Given a passage: \"{sentences}\"\nList all underlying relations.", }


def make_data(file_prefix, source_path, dataset_prefix, rel_info, split_index=0):
    """
    Generate intermediate data structure in memory.
    file_prefix: The actual file name prefix (e.g., 'train_annotated' or 'train_revised')
    """
    final_save = []
    # Load the preprocessed data dynamically based on the mapped file prefix
    file_path = os.path.join(source_path, f"{file_prefix}_preprocessed.json")
    data = json.load(open(file_path, encoding='utf-8'))

    for page_id, sample in enumerate(data):
        fact_list = []
        same_fact_list = []
        relations = set()
        sentence = " ".join([" ".join(sent) for sent in [s_ for index, s_ in enumerate(sample['sents'])]])

        for fact in sample['labels']:
            head_name = list(set([h['name'] for h in sample['vertexSet'][fact['h']]]))
            tail_name = list(set([t['name'] for t in sample['vertexSet'][fact['t']]]))
            relation = rel_info[fact['r']]
            same_fact = []

            for head in head_name:
                for tail in tail_name:
                    relations.add(relation)
                    if (head, relation, tail) not in same_fact:
                        same_fact.append([head, relation, tail])
                    if (head, relation, tail) not in fact_list:
                        fact_list.append(
                            [head, relation, tail],
                        )
            same_fact_list.append(same_fact)

        save = {
            "index": split_index,
            "page_id": page_id,
            "passage": sentence,
            "relations": list(relations),
            "fact_list": fact_list,
            "same_fact_list": same_fact_list,
            # Data source label (e.g., 'docred_train_annotated' or 'redocred_train_revised')
            "data_from": f"{dataset_prefix}_{file_prefix}"
        }
        final_save.append(save)

    return final_save


def lora_relation(data, logical_split, save_file, relations_description):
    """
    Format data for LoRA training.
    logical_split: Always 'train', 'dev', or 'test' (used to trigger augmentation logic)
    """
    train_data = []
    global_id = 0

    for sample in tqdm(data, desc=f"Processing {logical_split} for LoRA"):
        sentence = sample['passage']
        if any(relation not in relations_description for relation in sample['relations']):
            continue

        ori_relations = sample['relations'].copy()
        block_dict = {
            "id": f"identity_{global_id}",
            "instruction": templates["relation_list_template"].format(sentences=sentence),
            "input": "",
            "output": str("\n".join(sample['relations'])),
            "history": []
        }
        train_data.append(block_dict)
        global_id += 1

        # Data augmentation: Shuffle relations if it's the training set
        if len(sample['relations']) > 1 and "train" in logical_split:
            while True:
                random.shuffle(sample['relations'])
                if sample['relations'] != ori_relations:
                    ori_relations2 = sample['relations'].copy()
                    break
            block_dict = {
                "id": f"identity_{global_id}",
                "instruction": templates["relation_list_template"].format(sentences=sentence),
                "input": "",
                "output": str("\n".join(sample['relations'])),
                "history": []
            }
            train_data.append(block_dict)
            global_id += 1

        # Second round of data augmentation
        if len(sample['relations']) > 2 and "train" in logical_split:
            while True:
                random.shuffle(sample['relations'])
                if sample['relations'] != ori_relations and sample['relations'] != ori_relations2:
                    break
            block_dict = {
                "id": f"identity_{global_id}",
                "instruction": templates["relation_list_template"].format(sentences=sentence),
                "input": "",
                "output": str("\n".join(sample['relations'])),
                "history": []
            }
            train_data.append(block_dict)
            global_id += 1

    # Save the final results to disk
    os.makedirs(os.path.dirname(save_file), exist_ok=True)
    json.dump(train_data, open(save_file, "w"), indent=4)


if __name__ == '__main__':
    # 1. Setup argparse (Only requiring the dataset name now)
    parser = argparse.ArgumentParser(description="Process DocRED or Re-DocRED datasets for fine-tuning of the relation retrieval module.")
    parser.add_argument("--dataset", type=str, choices=["docred", "redocred"], default='docred',
                        help="Which dataset to process: 'docred' or 'redocred'")
    args = parser.parse_args()

    # 2. Configure paths and split mappings based on the chosen dataset
    if args.dataset == "docred":
        data_dir = "../DocRED/data/"
    elif args.dataset == "redocred":
        data_dir = "../Re-DocRED/data/"

    # 3. Load global relation mapping files dynamically based on configured data_dir
    relations_desc_path = os.path.join(data_dir, "relation_description.json")
    rel_info_path = os.path.join(data_dir, "rel_info.json")

    relations_description = json.load(open(relations_desc_path))
    with open(rel_info_path, 'rb') as file3:
        rel_info = json.load(file3)

    # 4. Unified splits list
    logical_splits = ["train", "dev", "test"]

    print(f"\n========== Starting Dataset: {args.dataset.upper()} ==========")
    print(f"Configured Data Directory: {data_dir}\n")

    # 5. Process each split
    for index, logical_split in enumerate(logical_splits):
        actual_file_prefix = logical_split
        print(
            f"--- Processing logical split: '{logical_split}' (File: {actual_file_prefix}_preprocessed.json) ---")

        # Generate intermediate data structure in memory
        processed_data = make_data(
            file_prefix=actual_file_prefix,
            source_path=data_dir,
            dataset_prefix=args.dataset,
            rel_info=rel_info,
            split_index=index
        )

        # Pass the in-memory data directly to lora_relation and save
        final_save_path = os.path.join(data_dir, f"sft_relation_{actual_file_prefix}.json")
        lora_relation(
            data=processed_data,
            logical_split=logical_split,
            save_file=final_save_path,
            relations_description=relations_description
        )

    print("\nProcessing complete!")