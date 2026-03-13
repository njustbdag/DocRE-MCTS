import os
import json
import ast
import pandas as pd
import argparse
import re
from tqdm import tqdm


def get_params():
    parser = argparse.ArgumentParser(description="Evaluation module parameters")


    parser.add_argument("--dataset", type=str, choices=["docred", "redocred"], default="docred",
                        help="Which dataset to process: 'docred' or 'redocred'")
    parser.add_argument("--split", type=str, choices=["dev", "test"], default="test",
                        help="Which split to evaluate: 'dev' or 'test'")

    parser.add_argument("--save_path", type=str, required=True,
                        help="Path to save the prediction results (e.g., predict.json)")
    parser.add_argument("--ent_map", help="Post-processing implements entity mapping", action="store_true")

    args = parser.parse_args()
    return args


def extract_relation_triplets(text):
    pattern = r"Relation triplet:\s*\((.*?)\)"
    triplets = re.findall(pattern, text, re.DOTALL)
    return triplets


def count(sample):
    count = 0
    for sublist in sample:
        count += len(sublist)
    return count


def safe_parse_list(input_str):
    input_str = input_str.strip()
    if ';' in input_str:
        return sorted([item.strip() for item in input_str.split(';')])
    elif input_str.startswith('[') and input_str.endswith(']'):
        try:
            parsed = ast.literal_eval(input_str)
            return sorted(parsed)
        except SyntaxError:
            try:
                fixed_str = re.sub(r"'(.*?)'", lambda m: f'"{m.group(1)}"', input_str)
                return sorted(json.loads(fixed_str))
            except:
                content = input_str[1:-1]
                return sorted([item.strip(" '\"") for item in content.split(',')])
    else:
        return [input_str.strip()]


def parse_triplet(triplet_str):
    triplet_str = triplet_str.strip()
    if not triplet_str.startswith('['):
        first_comma = triplet_str.find(',')
        last_comma = triplet_str.rfind(',')

        if first_comma == -1 or last_comma == -1 or first_comma == last_comma:
            raise ValueError(f"Invalid triplet format: {triplet_str}")

        subj_ent = triplet_str[:first_comma].strip()
        rel = triplet_str[first_comma + 1:last_comma].strip()
        obj_ent = triplet_str[last_comma + 1:].strip()

        subj_list = safe_parse_list(subj_ent)
        obj_list = safe_parse_list(obj_ent)

        return {
            'subject': tuple(subj_list),
            'relation': rel,
            'object': tuple(obj_list),
        }
    else:
        parts = []
        current = []
        bracket_count = 0
        for char in triplet_str:
            if char == '[':
                bracket_count += 1
            elif char == ']':
                bracket_count -= 1
            if char == ',' and bracket_count == 0:
                parts.append(''.join(current).strip())
                current = []
            else:
                current.append(char)
        if current:
            parts.append(''.join(current).strip())
        subj_ent = parts[0].strip()
        rel = ', '.join(parts[1:-1]).strip()
        obj_ent = parts[-1].strip()

        subj_list = safe_parse_list(subj_ent)
        obj_list = safe_parse_list(obj_ent)

        return {
            'subject': tuple(subj_list),
            'relation': rel,
            'object': tuple(obj_list),
        }


def match_triplets(list1, list2):
    def get_tuple_rep(triplet):
        return (
            tuple(triplet["subject"]),
            triplet["relation"],
            tuple(triplet["object"]),
        )

    parsed1 = [parse_triplet(t) for t in list1]
    parsed2 = [parse_triplet(t) for t in list2]

    unique1 = {get_tuple_rep(t): t for t in parsed1}.values()
    unique2 = {get_tuple_rep(t): t for t in parsed2}.values()

    matched = []
    for t1 in unique1:
        for t2 in unique2:
            if (
                    t1['subject'] == t2['subject'] and
                    t1['relation'] == t2['relation'] and
                    t1['object'] == t2['object']
            ):
                matched.append(t1)
                break
    return matched


def get_subject_id(paragraph_id, subject_name, df):
    """
    Find the corresponding subject_id for a given subject_name within a known paragraph_id.
    """
    # Filter the DataFrame to the specified paragraph_id
    sub_df = df[df['paragraph_id'] == paragraph_id]

    # Iterate through the rows of the paragraph to find a matching subject_name
    for idx, row in sub_df.iterrows():
        if subject_name in row['subject_names']:
            return row['subject_id']

    # Return None if no match is found
    return None


def evaluate_model():
    args = get_params()

    dataset_mapping = {
        "docred": "DocRED",
        "redocred": "Re-DocRED"
    }
    base_dir = f"../{dataset_mapping[args.dataset]}/data"

    data_path = os.path.join(base_dir, f"{args.split}_preprocessed.json")
    info_path = os.path.join(base_dir, "rel_info.json")

    with open(info_path, 'r', encoding='utf-8') as f:
        rel2id = json.load(f)

    print(f"Loading ground truth data from {data_path}...")
    with open(data_path, 'r', encoding='utf-8') as f:
        doc_data = json.load(f)

    print(f"Loading prediction data from {args.save_path}...")
    with open(args.save_path, 'r', encoding='utf-8') as f:
        save_doc_data = json.load(f)

    assert len(doc_data) == len(save_doc_data), \
        f"Length mismatch! doc_data: {len(doc_data)}, save_doc_data: {len(save_doc_data)}"

    total_tp = 0
    total_pre = 0
    total_gold = 0
    total_ign = 0

    submission_data = []

    for rel_id, relation in tqdm(rel2id.items(), desc="Evaluating Relations"):
        pre_trip = [[] for _ in range(len(save_doc_data))]
        gold_trip = [[] for _ in range(len(doc_data))]

        for sample in save_doc_data:
            doc_id = sample[0]
            doc_tri = sample[1]
            result = extract_relation_triplets(doc_tri)

            for res in result:
                if res not in pre_trip[doc_id]:
                    pre_trip[doc_id].append(res)

        read_path_test = os.path.join(base_dir, 'relation_docs_test', f"{rel_id}.csv")
        raw_data_test = pd.read_csv(read_path_test)
        raw_data_test['subject_names'] = raw_data_test['subject_names'].apply(ast.literal_eval)
        raw_data_test['object_names'] = raw_data_test['object_names'].apply(ast.literal_eval)

        name_to_id = {}
        for idx, row in raw_data_test.iterrows():
            for name in row['subject_names']:
                name_to_id[name] = row['subject_id']
        name_to_id = {}
        for idx, row in raw_data_test.iterrows():
            for name in row['object_names']:
                name_to_id[name] = row['object_id']

        for index, sub_name, ob_name in zip(raw_data_test.paragraph_id,
                                            raw_data_test.subject_names,
                                            raw_data_test.object_names):
            triplet = f"{sub_name}, {relation}, {ob_name}"
            gold_trip[index].append(triplet)

        gold_trip_train = []
        read_path_train = os.path.join(base_dir, 'relation_docs', f"{rel_id}.csv")
        raw_data_train = pd.read_csv(read_path_train)
        raw_data_train['subject_names'] = raw_data_train['subject_names'].apply(ast.literal_eval)
        raw_data_train['object_names'] = raw_data_train['object_names'].apply(ast.literal_eval)

        for index, sub_name, ob_name in zip(raw_data_train.paragraph_id,
                                            raw_data_train.subject_names,
                                            raw_data_train.object_names):
            triplet = f"{sub_name}, {relation}, {ob_name}"
            gold_trip_train.append(triplet)

        count_tp = 0
        count_ign = 0

        count_gold = count(gold_trip)
        count_pre = count(pre_trip)

        for index, (pair1, pair2) in enumerate(zip(pre_trip, gold_trip)):
            doc_title = doc_data[index]["title"]
            if pair1 and pair2:
                matched_triplets = match_triplets(pair1, pair2)
                count_tp += len(matched_triplets)

                if args.ent_map:
                    if matched_triplets:
                        for tri in matched_triplets:
                            h_name = tri['subject']
                            t_name = tri['object']

                            gold_h_idx = get_subject_id(index, h_name, raw_data_test)
                            gold_t_idx = get_subject_id(index, t_name, raw_data_test)
                            submission_triple = {
                                "title": doc_title,
                                "h_idx": gold_h_idx,
                                "t_idx": gold_t_idx,
                                "r": rel_id
                            }
                            submission_data.append(submission_triple)
                    else:
                        for _ in pair1:
                            submission_triple = {
                                "title": doc_title,
                                "h_idx": "",
                                "t_idx": "",
                                "r": rel_id
                            }
                            submission_data.append(submission_triple)
            elif pair1 and not pair2:
                for _ in pair1:
                    submission_triple = {
                        "title": doc_title,
                        "h_idx": "",
                        "t_idx": "",
                        "r": rel_id
                    }
                    submission_data.append(submission_triple)
            for p in pair1:
                if p in gold_trip_train:
                    count_ign += 1

        total_tp += count_tp
        total_pre += count_pre
        total_gold += count_gold
        total_ign += count_ign

        print(f"\n--- Relation: {relation} ---")

        pre_score = count_tp / count_pre if count_pre > 0 else 0.0
        recall_score = count_tp / count_gold if count_gold > 0 else 0.0
        F1_score = 2 * (pre_score * recall_score) / (pre_score + recall_score) if (
                                                                                              pre_score + recall_score) > 0 else 0.0

        Ign_pre_denominator = count_pre - count_ign
        Ign_pre_score = (count_tp - count_ign) / Ign_pre_denominator if Ign_pre_denominator > 0 else 0.0
        Ign_F1_score = 2 * (Ign_pre_score * recall_score) / (Ign_pre_score + recall_score) if (
                                                                                                          Ign_pre_score + recall_score) > 0 else 0.0

        print(f"P: {pre_score:.4f} | R: {recall_score:.4f} | F1: {F1_score:.4f}")
        print(f"Ign P: {Ign_pre_score:.4f} | Ign F1: {Ign_F1_score:.4f}")
        print('-' * 30)

    print("\n" + "=" * 40)
    print("GLOBAL MICRO METRICS (All Relations)")
    print("=" * 40)
    print(f"Total Gold: {total_gold} | Total Predict: {total_pre} | Total TP: {total_tp}")

    micro_pre = total_tp / total_pre if total_pre > 0 else 0.0
    micro_recall = total_tp / total_gold if total_gold > 0 else 0.0
    micro_f1 = 2 * (micro_pre * micro_recall) / (micro_pre + micro_recall) if (micro_pre + micro_recall) > 0 else 0.0

    print(f"Micro Precision: {micro_pre:.4f}")
    print(f"Micro Recall:    {micro_recall:.4f}")
    print(f"Micro F1:        {micro_f1:.4f}")

    total_ign_pre_denominator = total_pre - total_ign
    micro_ign_pre = (total_tp - total_ign) / total_ign_pre_denominator if total_ign_pre_denominator > 0 else 0.0
    micro_ign_f1 = 2 * (micro_ign_pre * micro_recall) / (micro_ign_pre + micro_recall) if (
                                                                                                      micro_ign_pre + micro_recall) > 0 else 0.0

    print(f"\nMicro Ign Precision: {micro_ign_pre:.4f}")
    print(f"Micro Ign F1:        {micro_ign_f1:.4f}")
    print("=" * 40)

    if args.ent_map:
        with open(f'../{dataset_mapping[args.dataset]}/results.json', "w", encoding="utf8") as f:
            json.dump(submission_data, f, indent=4)


if __name__ == "__main__":
    evaluate_model()