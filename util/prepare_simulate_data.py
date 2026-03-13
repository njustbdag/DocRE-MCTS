import json
import random
import os
import argparse
import ast
import pandas as pd
from util.prompt_construct import AGENT_PROMPT, PLAN_LIST


def extract_entity_mention(doc, idx):
    """
    Extracts unique entity names from a specific vertex set in a document.
    Sorts them first by sentence ID and then by position.
    """
    ver = doc["vertexSet"][idx]
    ver_sort = sorted(ver, key=lambda x: (x["sent_id"], x["pos"][0]))
    ent_ = list(dict.fromkeys([item["name"] for item in ver_sort]))
    return ent_


def extract_entity_cluster(doc, idx):
    """
    Groups unique entity names within a vertex set to form an entity cluster,
    provided there is more than one mention.
    """
    entity_clustering = []
    ver = doc["vertexSet"][idx]

    if len(ver) > 1:
        ver_sort = sorted(ver, key=lambda x: (x["sent_id"], x["pos"][0]))
        for sam in ver_sort:
            if sam['name'] not in entity_clustering:
                entity_clustering.append(sam['name'])
        return entity_clustering


def sft_data_to_json(input_text, output_text):
    """
    Formats the input and output text into a conversation structure suitable
    for Supervised Fine-Tuning (SFT).
    """
    sft_data_json = {
        "conversation": [
            {
                "from": "human",
                "value": input_text,
            },
            {
                "from": "gpt",
                "value": output_text
            }
        ]
    }
    return sft_data_json


def confidence_construct(data_path):
    """
    Loads the dataset and flags items with a 'Moderate Confidence' label
    if they are backed by more than two evidence sentences.
    """
    sample_evidence = 0
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for index, sample in enumerate(data):
        # Defensive programming for test sets which might not contain 'labels'
        if 'labels' not in sample:
            continue
        for i, item in enumerate(sample['labels']):
            if len(item.get('evidence', [])) > 2:
                sample_evidence += 1
                data[index]['labels'][i]['confidence'] = 'Moderate Confidence'
    return data


def make_simulate_data(dataset_name, base_dir, split):
    """
    Main function to construct simulated SFT dialogue prompts based on relation extraction rules,
    handling various clustering cases and edge cases (positive/negative examples).
    """
    print(f"========== Processing {dataset_name} | {split} ==========")

    # Get the file prefix for the corresponding dataset and split
    file_prefix = split

    # Construct paths dynamically
    data_path = os.path.join(base_dir, f"{file_prefix}_preprocessed.json")
    rel_info_path = os.path.join(base_dir, "rel_info.json")
    rel_desc_path = os.path.join(base_dir, "relation_description.json")

    # Construct prediction path (assumes PRR predictions are named relation_{split}_predict_id.json)
    pred_path = os.path.join(base_dir, "relation_retrival", f"relation_{split}_predict_id.json")
    output_path = os.path.join(base_dir, f"sft_simulate_{file_prefix}.json")

    # Check if the primary data file exists to prevent errors
    if not os.path.exists(data_path):
        print(f"Warning: {data_path} not found. Skipping...")
        return

    with open(rel_info_path, 'r', encoding='utf-8') as file:
        rel2id = json.load(file)

    with open(rel_desc_path, 'r', encoding='utf-8') as file1:
        rel_description = json.load(file1)

    with open(pred_path, 'r', encoding='utf-8') as file2:
        rel_pre_list = json.load(file2)

    docred_data = confidence_construct(data_path)
    prompt = []

    # Trackers for sample types
    sample_pe = 0  # Positive and easy to predict
    sample_ph = 0  # Positive but hard to predict
    sample_nh = 0  # Negative but hard to predict

    # Iterate through all relations
    for rel_id, rel in rel2id.items():
        relation = rel

        # Iterate through documents
        for doc_id, doc in enumerate(docred_data):
            # Construct the base instruction prefix
            input_prompt = AGENT_PROMPT.format(
                relation=relation,
                relation_desc=rel_description[relation],
                doc=doc["paragraph"],
                scratchpad=''
            )

            # Defensive check for test sets without labels
            doc_labels = doc.get('labels', [])
            matching_items = [item for item in doc_labels if item['r'] == rel_id]

            # Sort vertexSet globally by sentence ID and starting position
            sorted_vertexSet = [
                sorted(entity_mentions, key=lambda x: (x["sent_id"], x["pos"][0]))
                for entity_mentions in doc["vertexSet"]
            ]

            # Calculate minimum global positions for sorting head entities
            entity_index_to_min_global_pos = {}
            global_idx = 0
            for entity_mentions in sorted_vertexSet:
                if entity_mentions:
                    min_pos = min((m["sent_id"], m["pos"][0]) for m in entity_mentions)
                    entity_index_to_min_global_pos[global_idx] = min_pos
                global_idx += 1

            def get_global_pos(eid):
                return entity_index_to_min_global_pos.get(eid, float('inf'))

            matching_items_head_sort = sorted(
                matching_items,
                key=lambda x: (get_global_pos(x['h']), get_global_pos(x['t']))
            )

            # Re-calculate minimum global positions for sorting tail entities
            entity_index_to_min_global_pos = {}
            global_idx = 0
            for entity_mentions in sorted_vertexSet:
                if entity_mentions:
                    min_pos = min((m["sent_id"], m["pos"][0]) for m in entity_mentions)
                    entity_index_to_min_global_pos[global_idx] = min_pos
                global_idx += 1

            def get_global_pos_tail(eid):
                return entity_index_to_min_global_pos.get(eid, float('inf'))

            matching_items_tail_sort = sorted(
                matching_items,
                key=lambda x: (get_global_pos_tail(x['t']), get_global_pos_tail(x['h']))
            )

            all_head_mention = []
            all_tail_mention = []

            # Extract mentions for preceding (head) and succeeding (tail) entities
            for item in matching_items_head_sort:
                for sam in doc["vertexSet"][item['h']]:
                    if sam not in all_head_mention:
                        all_head_mention.append(sam)
                for sam in doc["vertexSet"][item['t']]:
                    if sam not in all_tail_mention:
                        all_tail_mention.append(sam)

            sorted_head_mention = sorted(all_head_mention, key=lambda x: (x["sent_id"], x["pos"][0]))
            head_mention = []
            for item in sorted_head_mention:
                if item['name'] not in head_mention:
                    head_mention.append(item['name'])

            sorted_tail_mention = sorted(all_tail_mention, key=lambda x: (x["sent_id"], x["pos"][0]))
            tail_mention = []
            for item in sorted_tail_mention:
                if item['name'] not in tail_mention:
                    tail_mention.append(item['name'])

            if matching_items:
                # Handle cases where multiple relations match
                if len(matching_items) > 1:
                    prompt_head_clustering = []
                    prompt_tail_clustering = []
                    prompt_triplet = []

                    # Determine confidence status based on prediction list
                    if rel_id not in rel_pre_list.get(str(doc_id),
                                                      rel_pre_list[doc_id] if isinstance(rel_pre_list, list) else []):
                        prompt_evi = "<Positive and hard to predict>"
                        sample_ph += 1
                    else:
                        prompt_evi = "<Positive and easy to predict>"
                        sample_pe += 1

                    prompt_head_entity = "<" + ", ".join(item for item in head_mention) + ">"
                    prompt_tail_entity = "<" + ", ".join(item for item in tail_mention) + ">"

                    # Process Head Entity Clustering
                    for item in matching_items_head_sort:
                        head_entity_clustering = extract_entity_cluster(doc, item['h'])
                        if head_entity_clustering and len(head_entity_clustering) > 1:
                            head_same = "(" + ", ".join(item for item in head_entity_clustering) + ")"
                            if head_same not in prompt_head_clustering:
                                prompt_head_clustering.append(head_same)

                        triplet = 'Relation triplet: ({}, {}, {})'.format(
                            extract_entity_mention(doc, item['h']),
                            relation,
                            extract_entity_mention(doc, item['t']),
                        )
                        prompt_triplet.append(triplet)

                    # Process Tail Entity Clustering
                    for item in matching_items_tail_sort:
                        tail_entity_clustering = extract_entity_cluster(doc, item['t'])
                        if tail_entity_clustering and len(tail_entity_clustering) > 1:
                            tail_same = "(" + ", ".join(item for item in tail_entity_clustering) + ")"
                            if tail_same not in prompt_tail_clustering:
                                prompt_tail_clustering.append(tail_same)

                    prompt_triplet = "<" + '\n'.join(prompt_triplet) + ">"

                    # Generate dynamic thought sequences depending on clustering presence
                    if prompt_head_clustering and prompt_tail_clustering:
                        prompt_head_clustering = "<" + ", ".join(prompt_head_clustering) + ">"
                        prompt_tail_clustering = "<" + ", ".join(prompt_tail_clustering) + ">"
                        prompt_act = [prompt_evi, prompt_head_entity, prompt_head_clustering, prompt_tail_entity,
                                      prompt_tail_clustering, prompt_triplet]
                        ordered_keys = list(PLAN_LIST.keys())
                        index_sequence = [0, 1, 3, 2, 3, 4]

                    elif prompt_head_clustering and not prompt_tail_clustering:
                        prompt_head_clustering = "<" + ", ".join(prompt_head_clustering) + ">"
                        prompt_act = [prompt_evi, prompt_head_entity, prompt_head_clustering, prompt_tail_entity,
                                      prompt_triplet]
                        ordered_keys = list(PLAN_LIST.keys())
                        index_sequence = [0, 1, 3, 2, 4]

                    elif prompt_tail_clustering and not prompt_head_clustering:
                        prompt_tail_clustering = "<" + ", ".join(prompt_tail_clustering) + ">"
                        prompt_act = [prompt_evi, prompt_head_entity, prompt_tail_entity, prompt_tail_clustering,
                                      prompt_triplet]
                        ordered_keys = list(PLAN_LIST.keys())
                        index_sequence = [0, 1, 2, 3, 4]

                    else:
                        prompt_act = [prompt_evi, prompt_head_entity, prompt_tail_entity, prompt_triplet]
                        ordered_keys = list(PLAN_LIST.keys())
                        index_sequence = [0, 1, 2, 4]

                    # Build and format the final steps for the conversation sequence
                    prompt_ = []
                    for idx, index in enumerate(index_sequence):
                        idx_ = idx + 1
                        output_prompt = PLAN_LIST[ordered_keys[index]].format(idx_, idx_) + prompt_act[idx]
                        prompt_.append(output_prompt)

                    # Append iterative sequences into the final prompt set
                    for i in range(len(prompt_)):
                        prompt.append(sft_data_to_json(input_prompt + '\n'.join(prompt_[:i]), '\n'.join(prompt_[i:])))

                # Handle single matching relation case
                else:
                    item = matching_items[0]
                    prompt_head_clustering = []
                    prompt_tail_clustering = []
                    prompt_triplet = []

                    current_doc_preds = rel_pre_list.get(str(doc_id),
                                                         rel_pre_list[doc_id] if isinstance(rel_pre_list, list) else [])

                    # Determine confidence status based on prediction list (Single item)
                    if rel_id not in current_doc_preds:
                        prompt_evi = "<Positive but hard to predict>"
                        sample_ph += 1
                    elif rel_id in current_doc_preds and 'confidence' in item:
                        prompt_evi = "<Positive but hard to predict>"
                        sample_ph += 1
                    else:
                        prompt_evi = "<Positive and easy to predict>"
                        sample_pe += 1

                    prompt_head_entity = "<" + ", ".join(item for item in head_mention) + ">"
                    prompt_tail_entity = "<" + ", ".join(item for item in tail_mention) + ">"

                    head_entity_clustering = extract_entity_cluster(doc, item['h'])
                    if head_entity_clustering and len(head_entity_clustering) > 1:
                        head_same = "(" + ", ".join(item for item in head_entity_clustering) + ")"
                        if head_same not in prompt_head_clustering:
                            prompt_head_clustering.append(head_same)

                    tail_entity_clustering = extract_entity_cluster(doc, item['t'])
                    if tail_entity_clustering and len(tail_entity_clustering) > 1:
                        tail_same = "(" + ", ".join(item for item in tail_entity_clustering) + ")"
                        if tail_same not in prompt_tail_clustering:
                            prompt_tail_clustering.append(tail_same)

                    triplet = 'Relation triplet: ({}, {}, {})'.format(
                        extract_entity_mention(doc, item['h']),
                        relation,
                        extract_entity_mention(doc, item['t']),
                    )
                    prompt_triplet.append(triplet)
                    prompt_triplet = "<" + '\n'.join(prompt_triplet) + ">"

                    # Generate dynamic thought sequences depending on clustering
                    if prompt_head_clustering and prompt_tail_clustering:
                        prompt_head_clustering = "<" + ", ".join(repr(item) for item in prompt_head_clustering) + ">"
                        prompt_tail_clustering = "<" + ", ".join(repr(item) for item in prompt_tail_clustering) + ">"
                        prompt_act = [prompt_evi, prompt_head_entity, prompt_head_clustering, prompt_tail_entity,
                                      prompt_tail_clustering, prompt_triplet]
                        ordered_keys = list(PLAN_LIST.keys())
                        index_sequence = [0, 1, 3, 2, 3, 4]

                    elif prompt_head_clustering and not prompt_tail_clustering:
                        prompt_head_clustering = "<" + ", ".join(repr(item) for item in prompt_head_clustering) + ">"
                        prompt_act = [prompt_evi, prompt_head_entity, prompt_head_clustering, prompt_tail_entity,
                                      prompt_triplet]
                        ordered_keys = list(PLAN_LIST.keys())
                        index_sequence = [0, 1, 3, 2, 4]

                    elif prompt_tail_clustering and not prompt_head_clustering:
                        prompt_tail_clustering = "<" + ", ".join(repr(item) for item in prompt_tail_clustering) + ">"
                        prompt_act = [prompt_evi, prompt_head_entity, prompt_tail_entity, prompt_tail_clustering,
                                      prompt_triplet]
                        ordered_keys = list(PLAN_LIST.keys())
                        index_sequence = [0, 1, 2, 3, 4]

                    else:
                        prompt_act = [prompt_evi, prompt_head_entity, prompt_tail_entity, prompt_triplet]
                        ordered_keys = list(PLAN_LIST.keys())
                        index_sequence = [0, 1, 2, 4]

                    prompt_ = []
                    for idx, index in enumerate(index_sequence):
                        idx_ = idx + 1
                        output_prompt = PLAN_LIST[ordered_keys[index]].format(idx_, idx_) + prompt_act[idx]
                        prompt_.append(output_prompt)

                    for i in range(len(prompt_)):
                        prompt.append(sft_data_to_json(input_prompt + '\n'.join(prompt_[:i]), '\n'.join(prompt_[i:])))

            # -------------------------------------------------------------------------
            # Handle Negative Examples:
            # Predicted by PRR, but not actually present in doc labels
            # -------------------------------------------------------------------------
            current_doc_preds = rel_pre_list.get(str(doc_id),
                                                 rel_pre_list[doc_id] if isinstance(rel_pre_list, list) else [])

            if rel_id in current_doc_preds and not any(item['r'] == rel_id for item in doc_labels):
                prompt_act1 = "<Negative but hard to predict>"
                sample_nh += 1
                prompt_act2 = "<Relation triplet: None>"
                prompt_act = [prompt_act1, prompt_act2]
                prompt_ = []
                index_ = 0

                # Execute a specialized 3-step sequence for negative cases
                for index, plan in enumerate(PLAN_LIST.keys()):
                    # Skip certain thought actions for negative cases
                    if index == 1 or index == 2 or index == 3:
                        continue
                    else:
                        index_ += 1
                        output_prompt = PLAN_LIST[plan].format(index_, index_) + prompt_act[index_ - 1]
                        prompt_.append(output_prompt)

                for i in range(len(prompt_)):
                    prompt.append(sft_data_to_json(input_prompt + '\n'.join(prompt_[:i]), '\n'.join(prompt_[i:])))

    # Output generation stats
    sample_num = sample_ph + sample_pe + sample_nh
    print(
        f'[{dataset_name} - {split}] sample num: {sample_num} (positive & easy: {sample_pe}, positive but hard: {sample_ph}, negative but hard: {sample_nh})')
    print(f'[{dataset_name} - {split}] Total sequences generated: {len(prompt)}')

    # Shuffle for robust training distribution
    random.shuffle(prompt)

    # Write the generated prompts to the final JSON file
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(prompt, f, ensure_ascii=False, indent=4)
    print(f"Saved to {output_path}\n")


if __name__ == '__main__':
    # Set up argparse for command-line arguments
    parser = argparse.ArgumentParser(description="Generate simulated SFT data for DocRED and Re-DocRED datasets.")

    # Only keep the dataset argument
    parser.add_argument("--dataset", type=str, default="docred", choices=["docred", "redocred"],
                        help="Specify which dataset to process: docred or re-docred")

    args = parser.parse_args()

    # Set the fixed splits and base directories internally
    splits_to_run = ["train", "dev", "test"]
    dir_mapping = {
        "docred": "../DocRED/data",
        "redocred": "../Re-DocRED/data"
    }

    # Determine which datasets to run based on the single argument

    # Execute the processing function

    base_dir = dir_mapping[args.dataset]
    for split in splits_to_run:
        make_simulate_data(dataset_name=args.dataset, base_dir=base_dir, split=split)