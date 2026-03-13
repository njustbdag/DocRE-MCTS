import os
import argparse
import json
from tqdm import tqdm
from reasoners.algorithm import MCTS
from reasoners.action.agent import AgentWorldModel, AgentConfig
from reasoners import Reasoner
from util.prompt_construct import AGENT_PROMPT
import numpy as np
from datetime import datetime


def get_params():
    parser = argparse.ArgumentParser(description='Parsing the input of agents, llms and llm context length.')
    parser.add_argument("--dataset", type=str, help="Name of the dataset", default="DocRED")
    parser.add_argument("--data_path", type=str, help="Dataset Path", default="")
    parser.add_argument("--des_path", type=str, help="Relation description path", default="")
    parser.add_argument("--info_path", type=str, help="Relation info path", default="")
    parser.add_argument("--pre_path", type=str, help="Relation predict path", default="")

    parser.add_argument("--llm_simulate_name", type=str, help="Name of the llm", default="8101/simulate")
    parser.add_argument("--llm_reward_name", type=str, help="Name of the llm", default="8102/reward")
    parser.add_argument("--base", type=str, help="Llama-3.1-8B-Instruct", default="test")
    args = parser.parse_args()
    return args

para_configs = {
    "Re-DocRED":{
        "mcts_iters": 7,
        "deapth_limit": 7,
        "beam_size": 2,
        "limit_topk": 10,
        "explore_rate": 50,
        "reward_alpha": 0.5,
        "limit_threshold": 0.0,
        "step_topk": 3,
        "step_threshold": -np.inf,
        "noway_panelty": -100.0,
        "entity_topk": 2,
        "entity_threshold": 0.0,
        "relation_topk": 3,
        "relation_threshold": 0.0,
    },
    "DocRED": {
        "mcts_iters": 7,
        "deapth_limit": 7,
        "beam_size": 2,
        "limit_topk": 10,
        "explore_rate": 50,
        "reward_alpha": 0.5,
        "limit_threshold": 0.0,
        "step_topk": 3,
        "step_threshold": -np.inf,
        "noway_panelty": -100.0,
        "entity_topk": 2,
        "entity_threshold": 0.0,
        "relation_topk": 3,
        "relation_threshold": 0.0,
    },
}


def run_mcts():
    args = get_params()

    llm_simulate = f'http://localhost:{args.llm_simulate_name}'
    llm_reward = f'http://localhost:{args.llm_reward_name}'

    base_model = {'simulate': llm_simulate, 'reward': llm_reward}
    dataset = args.dataset
    relations_description = json.load(open(args.des_path, encoding='utf-8'))
    doc_data = json.load(open(args.data_path))
    save_doc_data = []
    save_path = f'expr/docre/{args.base}/{dataset}/output'
    os.makedirs(save_path, exist_ok=True)
    rel2id = json.load(open(args.info_path))
    rel_pre_list = json.load(open(args.pre_path))
    prompt = para_configs[dataset].copy()

    for rel_id, rel in tqdm(rel2id.items()):
        relation = rel
        for doc_id, row in tqdm(enumerate(doc_data)):
            if rel_id in rel_pre_list[doc_id]:
                row['doc_id'] = doc_id
                print(f'Document {doc_id} is in progress')
                prompt['docre_icl_prefix'] = (
                            "Target relation is '{relation}', " + '{relation_desc}\n' + 'Document: {doc}' + '\n').format(
                    relation=relation, relation_desc=relations_description.get(relation), doc=row["paragraph"])
                prompt['docre_icl'] = AGENT_PROMPT.format(relation=relation,
                                                          relation_desc=relations_description[relation],
                                                          doc=row["paragraph"], scratchpad='')
                row['dataset'] = dataset
                world_model = AgentWorldModel(base_model=base_model, prompt=prompt, max_steps=prompt['deapth_limit'])
                config = AgentConfig(base_model=base_model, prompt=prompt, reward_alpha=prompt['reward_alpha'])
                algorithm = MCTS(depth_limit=prompt['deapth_limit'], disable_tqdm=False, output_trace_in_each_iter=True,
                                 n_iters=prompt['mcts_iters'], w_exp=prompt['explore_rate'], cum_reward=np.mean,
                                 calc_q=max)
                reasoner_rap = Reasoner(world_model=world_model, search_config=config, search_algo=algorithm)
                result_rap = reasoner_rap(row)
                row['pred_answer'] = result_rap.terminal_state.blocks_state
                print(f'Document {doc_id} is finish, the final prediction is: \n', row['pred_answer'])

                save_doc_data.append([row['doc_id'], row['pred_answer']])
        current_time = datetime.now()
        save_path = os.path.join(save_path, f'{dataset}_{rel_id}.json')
        with open(save_path, "w", encoding="utf8") as f:
            json.dump(save_doc_data, f)


if __name__ == '__main__':
    run_mcts()