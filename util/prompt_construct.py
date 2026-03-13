from langchain_core.prompts import PromptTemplate
PLAN_LIST = {
    "Confidence_evaluation": "Thought {}: At this step, evaluate the confidence level.\n"
                             "Action {}: Evaluate confidence ",
    "Generate_head_entity": "Thought {}: At this step, generate information of all head entities.\n"
                            "Action {}: Generate head entity ",
    "Generate_tail_entity": "Thought {}: At this step, generate information of all tail entities.\n"
                            "Action {}: Generate tail entity ",
    "Query_mention_sentence": "Thought {}: At this step, query the sentences where entity mentions appear.\n"
                            "Action {}: Query sentence ",
    "Search_evidence": "Thought {}: At this step, retrieve evidence sentence for each potential relation triple.\n"
                       "Action {}: Search Evidence ",
    "Conclude": "Thought {}: At this step, analyze the several Thought-Action to generate relational triplet.\n"
                "Action {}: Conclude ",
}
INSTRUCTION = """You are a senior knowledge reasoning expert. Given a document and a target relation, choose several actions to generate the final relation triplet(s). Action can be six types:
(1) Evaluate <Binary classification label>: Evaluate the document to determine that it expresses the target relation as positive or negative.
(2) Generate head entity <Head entity information>: Extract all entity mentions that can be used as head entities.
(3) Generate tail entity <Tail entity information>: Extract all entity mentions that can be used as tail entities. 
(4) Coreference resolution <Entity coreference>: Identify and organize all entities that refer to the same entity. 
(5) Search evidence <Evidence sentences>: Search evidence sentences which the minimum set of sentences in the document that express the target relation.
(6) Conclude <Relational triplet>: Analyze the above actions that derive the final relational triplet.
<Guidelines>
The generation order of the head and tail entities follows their occurrence in the document. Similarly, relation triplets are generated in the order determined by the appearance of their corresponding entities.
<input>
Target relation is '{relation}', {relation_desc}
Document: {doc}
<output>
{scratchpad}"""
AGENT_PROMPT = PromptTemplate(
                        input_variables=["relation", "relation_desc", "doc", "scratchpad"],
                        template=INSTRUCTION,
                        )