# Original DocRED doesn't have the full paragraphs of documents, so we create them here.
# This script also refines entity names to ensure they exactly match the document text.
import os
import json
from tqdm import tqdm
import argparse


def load_data(data_path):
    """Loads JSON data from the specified path."""
    try:
        with open(data_path, 'r', encoding='utf-8') as file:
            return json.load(file)
    except FileNotFoundError:
        print(f"Error: File not found at {data_path}")
        exit()
    except json.JSONDecodeError:
        print(f"Error: Failed to decode JSON from {data_path}")
        exit()


def save_data(data, save_path):
    """Saves the processed data to the specified JSON path."""
    with open(save_path, 'w', encoding='utf-8') as fout:
        json.dump(data, fout, ensure_ascii=False)


def process_data(data):
    """Processes the input data, adds text fields, and refines entity names."""
    processed_data = []

    for item in tqdm(data, desc="Processing data"):
        # 1. Create full paragraph and sents_text
        sents_text = [" ".join(map(str, words)) for words in item["sents"]]
        item["sents_text"] = sents_text

        # We use this as the reference string (equivalent to `sentence` in refine_data)
        paragraph = " ".join(sents_text)
        item["paragraph"] = paragraph

        # 2. Refine entity names using sentence index and positions if labels exist
        if item.get('labels'):
            for fact in item['labels']:
                # Refine head entities
                for h in item['vertexSet'][fact['h']]:
                    if h['name'] not in paragraph:
                        # Extract the exact string from the original tokens
                        h['name'] = " ".join(item['sents'][h['sent_id']][h['pos'][0]:h['pos'][1]])

                # Refine tail entities
                for t in item['vertexSet'][fact['t']]:
                    if t['name'] not in paragraph:
                        t['name'] = " ".join(item['sents'][t['sent_id']][t['pos'][0]:t['pos'][1]])

            processed_data.append(item)
        else:
            # Retain items without labels (e.g., the test set) to prevent empty outputs
            processed_data.append(item)

    return processed_data


def get_paths(dataset, doc_split):
    """Returns the paths based on the dataset and document split."""

    # Define the base directory paths for different datasets
    # Modify this if your Re-DocRED dataset is located in a different directory
    base_dirs = {
        "docred": "../DocRED/data",
        "redocred": "../Re-DocRED/data"
    }

    # Define the file name mappings for different datasets
    file_mappings = {
        "docred": {
            "train": "train_annotated",
            "dev": "dev",
            "test": "test"
        },
        "redocred": {
            "train": "train_revised",
            "dev": "dev_revised",
            "test": "test_revised"
        }
    }

    if doc_split not in file_mappings[dataset]:
        print(f"Error: Given doc split '{doc_split}' is not supported!")
        exit()

    base_dir = base_dirs[dataset]
    file_name = file_mappings[dataset][doc_split]

    # Dynamically construct input and output paths
    data_path = os.path.join(base_dir, f"{file_name}.json")
    save_path = os.path.join(base_dir, f"{split}_preprocessed.json")

    return data_path, save_path


def main(args):
    """Main function to process the document split."""
    # Get paths based on dataset and doc_split
    data_path, save_path = get_paths(args.dataset, args.doc_split)

    # Load and process data
    print(f"Loading data from: {data_path}")
    data = load_data(data_path)

    processed_data = process_data(data)

    # Save processed data
    save_data(processed_data, save_path)
    print(f"Processed data saved to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess and refine DocRED / Re-DocRED datasets.")

    # Add --dataset argument
    parser.add_argument('--dataset', type=str, default="docred", choices=['docred', 'redocred'],
                        help="The dataset to process. Choices are: {docred, redocred}. Default is 'docred'.")

    args = parser.parse_args()
    for split in ['train', 'dev', 'test']:
        args.doc_split = split
        print(f"\n[{split.upper()}] Starting preprocessing...")
        main(args)

