from reasoners import WorldModel, LanguageModel, SearchConfig
from typing import NamedTuple
import copy
import requests
import re
import time
from tqdm import tqdm
AgentAction = str


class AgentState(NamedTuple):
    step_idx: int
    last_blocks_state: str
    blocks_state: str
    buffered_action: AgentAction


def llama_factory_inference(chat_model, query):
    responses = []
    response = chat_model.chat([{"role": "user", "content": query}])
    for res in response:
        responses.append(res.response_text)
    return responses


class AgentWorldModel(WorldModel):
    def __init__(self,
                 base_model: LanguageModel,
                 prompt: dict,
                 max_steps: int = 4,
                 batch_size: int = 1) -> None:
        super().__init__()
        self.max_steps = max_steps
        self.base_model = base_model
        self.prompt = prompt
        self.batch_size = batch_size

    def init_state(self) -> AgentState:
        return AgentState(step_idx=0, 
                          last_blocks_state="", 
                          blocks_state="", 
                          buffered_action="")

    def step(self, state: AgentState, action: AgentAction) -> tuple[AgentState, dict]:
        step_idx = state.step_idx
        blocks_state = state.blocks_state + action
        new_buffered_action = action

        state = AgentState(step_idx=step_idx + 1,
                        last_blocks_state=state.blocks_state,
                        blocks_state=blocks_state,
                        buffered_action=new_buffered_action)
        return state

    def update_blocks(self, block_states: str, action: AgentAction) -> str:
        new_state = block_states + action
        return new_state

    def is_terminal(self, state: AgentState) -> bool:
        if 'Conclude' in state.blocks_state or 'Finish' in state.blocks_state:
            return True
        elif state.step_idx == self.max_steps:
            return True
        return False

    
class AgentConfig(SearchConfig):
    def __init__(self,
                 base_model: LanguageModel,
                 prompt: dict,
                 batch_size: int = 1,
                 reward_alpha: float = 0.5,
                 goal_reward_default: float = 0.,
                 goal_reached_reward: float = 100.) -> None:
        super().__init__()
        self.base_model = base_model
        self.example = None
        self.prompt = prompt
        self.batch_size = batch_size
        self.reward_alpha = reward_alpha
        self.goal_reward_default = goal_reward_default
        self.goal_reached_reward = goal_reached_reward

    def get_actions(self, state: AgentState):
        scratchpads_list = []
        step_n = state.step_idx + 1

        # X1
        inputs = self.prompt["docre_icl"] + state.blocks_state
        # inputs = self.prompt['docre_icl_prefix']
        print('Inputs: ', inputs)
        if self.prompt['beam_size'] > 1:
            # 获得输出
            # start_time = time.time()
            # outputs = llama_factory_inference(self.base_model['simulate'],inputs)
            # end_time = time.time()
            # execution_time = end_time - start_time
            # print(execution_time)
            # print(outputs)
            start_time = time.time()
            # X2
            outputs_dict = requests.post(self.base_model['simulate'], json={"input": inputs, "output": ["BEAM", f"{self.prompt['beam_size']}"]}).json()
            # outputs_dict = requests.post(self.base_model['reward'],
            #                                 json={"input": inputs,
            #                                       "output": []}).json()[0]

            # print(outputs_dict)
            end_time = time.time()
            execution_time = end_time - start_time
            print(execution_time)
            outputs = list(outputs_dict.keys())
            # X3
            # outputs = outputs_dict
            # outputs[0] = 'Conclude: ' + outputs[0]
            print(outputs)
        else:
            outputs = llama_factory_inference(self.base_model['simulate'], inputs)[0]
        # if 'High Confidence' in outputs[0]:
        #     scratchpads_scores_list = [(outputs[0], 100)]
        #     return scratchpads_scores_list
        # if 'Positive and easy to predict' in outputs[0]:
        #     scratchpads_scores_list = [(outputs[0], 100)]
        #     return scratchpads_scores_list
        # vanilla
        scratchpads_scores_list = [(outputs[0], 100)]
        return scratchpads_scores_list
        step_outputs = []
        for output in outputs:
            output_list = output.split('\n')
            if 'Conclude' not in output_list[1]:
                step_output = '\n'.join(output.split('\n')[:2])+'\n'
                if step_output not in step_outputs:
                    step_outputs.append(step_output)
                    scratchpads_list.append(step_output)
            else:
                step_output = '\n'.join(output.split('\n', maxsplit=1)[:2])+'\n'
                if step_output not in step_outputs:
                    step_outputs.append(step_output)
                    scratchpads_list.append(step_output)
        # if len(scratchpads_list) == 1:
        #     result = scratchpads_list[0]
        #     if 'High Confidence' in result:
        #         return result

        scratchpads_scores_list = []
        for scratchpad in scratchpads_list:
            if "Finsh" in scratchpad or "Conclude" in scratchpad:
                simulate_output = ""
            else:
                # simulate_output = llama_factory_inference(self.base_model['simulate'], state.blocks_state + scratchpad)[0]
                # start_time = time.time()
                simulate_output = requests.post(self.base_model['simulate'], json={"input": self.prompt["docre_icl"] + state.blocks_state + scratchpad, "output": []}).json()
                # end_time = time.time()
                # execution_time = end_time - start_time
                # print(execution_time)
                simulate_output = simulate_output[0][0]
            simulate_output = state.blocks_state + scratchpad + simulate_output
            # print('[simulate_output]', [simulate_output])
            score = requests.post(self.base_model['simulate'], json={"input": self.prompt["docre_icl"], "output": [simulate_output]}).json()[0]
            # score = requests.post(self.base_model['reward'], json={ "input": self.example["question"], "output": [simulate_sexpr]}).json()[0]
            # print('score', score)
            if score > 99:
                scratchpads_scores_list = [(simulate_output, 100)]
                return scratchpads_scores_list
            scratchpads_scores_list.append((scratchpad, score))
        scratchpads_scores_list = [(a,min(r,100.0)) for a,r in scratchpads_scores_list]
        scratchpads_scores_list = sorted(scratchpads_scores_list, key=lambda x: x[1], reverse=True)
        scratchpads_scores_list = scratchpads_scores_list[:self.prompt['step_topk']]
        scratchpads_scores_list = [ssl for ssl in scratchpads_scores_list if ssl[1]>=self.prompt['step_threshold']]
        if scratchpads_scores_list == []:
            panel_score = self.prompt['noway_panelty']
            scratchpads_scores_list = [("None", panel_score)]
        print('scratchpads_scores_list', scratchpads_scores_list)
        return scratchpads_scores_list        

    def fast_reward(self, state: AgentState, action: AgentAction) -> tuple[float, dict]:
        intuition = action[1]
        self_eval = intuition

        return (self.calculate_reward(intuition, self_eval),
                {'intuition': intuition, "self_eval": self_eval})

    def calculate_reward(self, intuition, goal_reached=None) -> float:
        # to provide a unified interface for reward and fast_reward
        if goal_reached is None:
            goal_reward = self.goal_reward_default
        elif goal_reached[0]:
            goal_reward = goal_reached[1]
        else:
            goal_reward = goal_reached[1]
        print(goal_reward)
        print('finish reward', intuition * self.reward_alpha + goal_reward * (1 - self.reward_alpha))
        return intuition * self.reward_alpha + goal_reward * (1 - self.reward_alpha)

    def reward(self, state: AgentState, action: AgentAction,
               intuition: float = None) -> tuple[float, dict]:
        if 'Finish' in action or 'Conclude' in action:
            predict_triplet = ''
            pattern = r"Relation triplet:\s*\((.*?)\)"
            triplets = re.findall(pattern, action, re.DOTALL)
            for idx, tri in enumerate(triplets):
                if idx == 0:
                    predict_triplet = predict_triplet + 'Relation triplet: (' + tri + ')'
                else:
                    predict_triplet = predict_triplet + '\n' + 'Relation triplet: ' + tri
            if not predict_triplet:
                predict_triplet = 'Relation triplet: None'
            print('triplets', triplets)
            goal_reached_if = True
            print(self.prompt['docre_icl_prefix'], predict_triplet)
            goal_reached_score = requests.post(self.base_model['reward'], json={"input": self.prompt['docre_icl_prefix'], "output": [predict_triplet]}).json()[0]
            print('goal_reached_score', goal_reached_score)
            goal_reached = (goal_reached_if, goal_reached_score)
        else:
            goal_reached = (False, 0.0)
        return (self.calculate_reward(intuition, goal_reached),
                {'intuition': intuition, 'goal_reached': goal_reached})




