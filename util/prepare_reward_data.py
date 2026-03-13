import json
import random
import os
import argparse  # Imported argparse for command-line arguments


def sft_data_to_json(input_text, output_text):
    """
    Constructs the data into a conversational format suitable for
    Supervised Fine-Tuning (SFT) or Reward Modeling.
    """
    return {
        "conversation": [
            {"from": "human", "value": input_text},
            {"from": "gpt", "value": output_text}
        ]
    }


def make_reward_data(dataset_type="DocRED"):
    """
    Uniformly generates reward model / SFT data for the specified dataset.
    :param dataset_type: "DocRED" or "Re-DocRED"
    """
    print(f"========== Processing {dataset_type} ==========")
    base_dir = f"../{dataset_type}/data"


    # 1. Dynamically configure parameters based on the dataset type
    data_file = "train_preprocessed.json"
    desc_file = "relation_description.json"
    if dataset_type == "DocRED":
        # DocRED uses sentence ID and word position within the sentence
        def get_pos(m):
            return (m["sent_id"], m["pos"][0])
        inf_pos = (float('inf'), float('inf'))
    elif dataset_type == "Re-DocRED":
        # Re-DocRED uses a global absolute position within the entire document
        def get_pos(m):
            return m["global_pos"][0]

        inf_pos = float('inf')
    else:
        raise ValueError("Unsupported dataset type. Choose 'DocRED' or 'Re-DocRED'.")

    # 2. Safely read all resource files (using 'with' ensures files are closed properly)
    with open(os.path.join(base_dir, desc_file), 'r', encoding='utf-8') as f:
        relations_description = json.load(f)

    with open(os.path.join(base_dir, 'rel_info.json'), 'r', encoding='utf-8') as f:
        rel2id = json.load(f)

    with open(os.path.join(base_dir, 'relation_retrival/relation_predict.json'), 'r', encoding='utf-8') as f:
        rel_pre_list = json.load(f)

    with open(os.path.join(base_dir, data_file), 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    # 3. Helper function: Extract entity mentions and remove duplicates,
    # sorted dynamically by get_pos based on the dataset type.
    def extract_entity_mention(doc, idx):
        ver_sort = sorted(doc["vertexSet"][idx], key=get_pos)
        return list(dict.fromkeys([item["name"] for item in ver_sort]))

    prompt = []
    ing_sum = 0
    pos_sum = 0

    # 4. [Core Optimization] Iterate over documents FIRST, then relations.
    # This avoids recalculating and sorting entity positions repeatedly for the same document!
    for doc_id, doc in enumerate(dataset):

        # Calculate the minimum position for each entity in the current document (only done once per doc)
        entity_index_to_min_pos = {}
        for global_idx, entity_mentions in enumerate(doc["vertexSet"]):
            if entity_mentions:
                entity_index_to_min_pos[global_idx] = min(get_pos(m) for m in entity_mentions)
            else:
                entity_index_to_min_pos[global_idx] = inf_pos

        def get_min_pos(eid):
            return entity_index_to_min_pos.get(eid, inf_pos)

        # Pre-group ground-truth labels (positive samples) by relation ID to accelerate lookups to O(1)
        doc_labels_by_rel = {}
        # Add a defensive check in case 'labels' is missing
        for item in doc.get('labels', []):
            doc_labels_by_rel.setdefault(item['r'], []).append(item)

        # Convert predicted relations to a set for O(1) membership testing
        # Safely handle potential dictionary formats or missing IDs
        current_preds = rel_pre_list.get(str(doc_id), rel_pre_list[doc_id] if isinstance(rel_pre_list, list) else [])
        predicted_rels = set(current_preds)

        # Iterate over all possible relations to generate positive and negative samples
        for rel_id in rel2id.keys():
            # Resolve the relation name and its description
            relation_name = rel2id[rel_id]
            rel_desc = relations_description.get(relation_name, "")

            # Construct the input prompt using f-strings for efficiency
            input_prompt = f"Target relation is '{relation_name}', {rel_desc}\nDocument: {doc['paragraph']}\n"

            # Retrieve ground-truth triplets for this specific relation in the current document
            matching_items = doc_labels_by_rel.get(rel_id, [])

            # Generate Negative Sample: If the relation was predicted but isn't in the ground truth
            if rel_id in predicted_rels and not matching_items:
                prompt.append(sft_data_to_json(input_prompt, 'Relation triplet: None'))
                ing_sum += 1

            # Generate Positive Sample: If ground-truth triplets exist for this relation
            if matching_items:
                # Sort the triplets based on the first appearance of the head and tail entities
                matching_items_head_sort = sorted(
                    matching_items,
                    key=lambda x: (get_min_pos(x['h']), get_min_pos(x['t']))
                )

                triplets = []
                for item in matching_items_head_sort:
                    triplet = "Relation triplet: ({}, {}, {})".format(
                        extract_entity_mention(doc, item['h']),
                        relation_name,
                        extract_entity_mention(doc, item['t'])
                    )
                    triplets.append(triplet)

                triplets_str = '\n'.join(triplets)
                prompt.append(sft_data_to_json(input_prompt, triplets_str))
                pos_sum += len(matching_items)

    # Logging statistics
    print(f"[{dataset_type}] Negative samples (ing_sum): {ing_sum}, Positive samples (pos_sum): {pos_sum}")
    print(f"[{dataset_type}] Total prompts generated: {len(prompt)}")

    # Shuffle the final dataset to ensure a good distribution during training
    random.shuffle(prompt)

    # Save the processed data
    output_path = os.path.join(base_dir, 'sft_reward.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(prompt, f, ensure_ascii=False, indent=4)
    print(f"Saved to {output_path}\n")


if __name__ == '__main__':
    # Set up argparse for command-line arguments
    parser = argparse.ArgumentParser(description="Generate reward model data for DocRED and Re-DocRED datasets.")

    # Only keep the dataset argument
    parser.add_argument("--dataset", type=str, default="docred", choices=["docred", "redocred"],
                        help="Specify which dataset to process: 'docred' or 're-docred'")

    args = parser.parse_args()

    # Map command line arguments to the exact strings expected by the make_reward_data function
    dataset_mapping = {
        "docred": "DocRED",
        "redocred": "Re-DocRED"
    }
    make_reward_data(dataset_type=dataset_mapping[args.dataset])