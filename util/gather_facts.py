import argparse
import json
import os
import pandas as pd
from tqdm import tqdm


def process_label(raw_dataset, doc_id, label_id, rels, dict_rel_tables):
    # process the corresponding label and get the dataframe out of it.
    paragraph = raw_dataset[doc_id]["paragraph"]

    label = raw_dataset[doc_id]["labels"][label_id]
    predicate_id = label['r']
    predicate_name = rels[predicate_id]

    subject_id = label['h']
    list_dict_subject = raw_dataset[doc_id]["vertexSet"][subject_id]
    sorted_subjects = sorted(list_dict_subject, key=lambda d: (d["sent_id"], d["pos"]))


    subject_names = []
    seen = set()
    for item in sorted_subjects:
        name = item['name']
        if name not in seen:
            subject_names.append(name)
            seen.add(name)

    object_id = label['t']
    list_dict_object = raw_dataset[doc_id]["vertexSet"][object_id]
    sorted_objects = sorted(list_dict_object, key=lambda d: d["sent_id"])

    object_names = []
    seen_ = set()
    for item in sorted_objects:
        name = item['name']
        if name not in seen_:
            object_names.append(name)
            seen_.add(name)

    evidences = [x for x in label["evidence"]]

    ind_ = len(dict_rel_tables[predicate_id])
    dict_rel_tables[predicate_id][ind_] = [doc_id, paragraph, predicate_name, subject_names, subject_id, object_names,
                                           object_id, evidences]


def main(args):
    # Dynamically select base directory based on dataset argument
    if args.dataset == 'docred':
        base_dir = "../DocRED"
    else:
        base_dir = "../Re-DocRED"  # Adjust this if your folder is named differently (e.g., ReDocRED)

    rel_info = os.path.join(base_dir, "data/rel_info.json")

    # Dynamically construct data paths based on the split
    if args.doc_split == "train":
        data_path = os.path.join(base_dir, "data/train_preprocessed.json")
        save_dir = os.path.join(base_dir, "data/relation_docs")
    elif args.doc_split == "dev":
        data_path = os.path.join(base_dir, "data/dev_preprocessed.json")
        save_dir = os.path.join(base_dir, "data/relation_docs_dev")
    elif args.doc_split == "test":
        data_path = os.path.join(base_dir, "data/test_preprocessed.json")
        save_dir = os.path.join(base_dir, "data/relation_docs_test")
    else:
        print(f"Given doc split '{args.doc_split}' is not supported!")
        return

    with open(data_path, encoding='utf-8') as f:
        data = json.load(f)

    with open(rel_info) as f:
        rels = json.load(f)

    # initialize empty dict of tables
    dict_rel_tables = {}
    count = 0
    for rel in rels.keys():
        dict_rel_tables[rel] = {}

    for i, doc in enumerate(tqdm(data, desc=f"Processing {args.dataset} - {args.doc_split}")):
        # Safeguard: Test sets occasionally omit 'labels'. This prevents a KeyError.
        if "labels" not in doc:
            continue

        labels = doc["labels"]
        for j in range(len(labels)):
            count += 1
            process_label(data, i, j, rels, dict_rel_tables)

    print(f'Count for {args.doc_split}:', count)

    for rel in rels.keys():
        dict_rel_tables[rel] = pd.DataFrame.from_dict(dict_rel_tables[rel], orient='index',
                                                      columns=["paragraph_id", "paragraph", "predicate_name",
                                                               "subject_names", "subject_id", "object_names",
                                                               "object_id", "evidences"])

    # Safely create directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)

    for k in dict_rel_tables.keys():
        write_path = os.path.join(save_dir, k + ".csv")
        # Optional: Only save if the dataframe isn't empty (saves disk space if a relation isn't in a specific split)
        if not dict_rel_tables[k].empty:
            dict_rel_tables[k].to_csv(write_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str, default="docred", choices=['docred', 'redocred'],
                        help="Choices are: {docred, redocred}. Default is 'docred'.")
    args = parser.parse_args()
    if args.dataset == 'docred':
        for split in ['train', 'dev']:
            args.doc_split = split
            main(args)
    else:
        for split in ['train', 'dev', 'test']:
            args.doc_split = split
            main(args)
