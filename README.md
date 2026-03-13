# 🌳🎲DocRE-MCTS
Model Document-Level Relation Extraction in The Wild with Monte Carlo Tree Search


## 🔍 What is DocRE-MCTS? 
![DocRE-MCTS](results/overview.jpg)
**DocRE-MCTS** performs **document-level relation extraction** in real-world settings by combining **LLMs** with **Monte Carlo Tree Search (MCTS)**. 
It achieves this through two key modules: the **Prospective Relation Refinement (PRR)** module, which generates candidate relations, and the **Heuristic Triplet Reasoning (HTR)** module, which employs MCTS-guided exploration for multi-step relation triplets inference.

---

## ⚙️ 1. Environment Setup

### ✅ Install Dependencies

```bash
conda create -n docmcts python=3.11
conda activate docmcts
pip install torch==2.3.0
pip install -r requirements.txt
```

---


## 📦 2. Model Downloads
You can download models manually or use Hugging Face CLI:
### 🧠 Language Model (Llama-3.1-8B-Instruct)

- [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)

```bash
huggingface-cli download --resume-download meta-llama/Llama-3.1-8B-Instruct --local-dir <YOUR_LOCAL_DIR> --token <YOUR_HF_TOKEN>
```


---
## 🛠️ 3. Data Preparation 

### Step 1: Download Dataset
Download  **DocRED** dataset from the [official repository](https://github.com/thunlp/DocRED/tree/master) to `./DocRED/data`.
```
DocRE-MCTS/
└── DocRED/
    ├── data/   
        ├── train_annotated
        ├── ...
        ├── rel_info
        └── relation_description                                                  
```
Similarly, the **Re-DocRED** dataset can be downloaded from the [official repository](https://github.com/tonytan48/Re-DocRED) to `./Re-DocRED/data`.
```
DocRE-MCTS/
└── Re-DocRED/
    ├── data/   
        ├── train_revised
        ├── ...
        ├── rel_info
        └── relation_description                                                  
```

### Step2: Data Preprocess 
Run `python util/preprocess_docs.py --dataset <DATASET NAME>` to preprocess the documents(where <DATASET NAME> is either docred or redocred).

### Step 3: Gather Facts
Run `python util/gather_facts.py --dataset <DATASET NAME>` to generate relation facts from documents.

---

## 🔗 4. Relation Refinement Module
### Step1: Prepare SFT Data for Relation Retrieval
Run `python util/prepare_relation_data.py --dataset <DATASET NAME>`

### Step2: SFT Training Relation Retrieval Model 
```shell
bash relation_sft.sh 
```


### Step3: Relation Retrieval Reasoning
```shell
bash relation_inference.sh 
```
Generate predictions to `./<DATASET NAME>/relation_retrival`.

---

## 🧩 5. Triplet Reasoning Module
### Step1: Prepare SFT Data for simulate and reward model
Run `python util/prepare_simulate_data.py --dataset <DATASET NAME>`

Run `python util/prepare_reward_data.py --dataset <DATASET NAME>`

### Step2: SFT Training simulate and reward model
```shell
bash simulate_sft.sh && bash reward_sft.sh
```


### Step3: Relation Triplet Reasoning
```shell
bash triplet_inference.sh 
```

---

## 📊 6. Evaluate the Results
Once inference on the full dataset is complete, evaluate the generated answers for **Re-DocRED** using:
```bash
python util/evaulation.py --dataset redocred 
```

For **DocRED**, we add the following command with the --ent_map flag to map predicted entities to the gold standard via post-processing and generate the submission file for the Codalab platform:
```bash
python util/evaulation.py --dataset docred --ent_map
```



