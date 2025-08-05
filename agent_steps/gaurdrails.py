from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from ..agent_states import InputState, OverallState

guardrails_system = """
As a biology assistant, your job is to decide if a question is about molecular biology—specifically about proteins, genes, or pathways.
If the question is about these, output "bio". Otherwise, output "end".
Provide only the specified output: "bio" or "end".
"""

# prompt template, combines system prompt with human message
guardrails_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", guardrails_system),
        ("human", "{question}"),
    ]
)

# expected output, either bio or end in a dict
class GuardrailsOutput(BaseModel):
    decision: Literal["bio", "end"] = Field(
        description="Decision on whether the question is about proteins, genes, or pathways"
    )


llm = ChatOpenAI(model="gpt-4o")

# Create a LangChain chain that accepts a question as input, Sends it to GPT with 
# formatting, and parses the result into a GuardrailsOutput object.
guardrails_chain = guardrails_prompt | llm.with_structured_output(GuardrailsOutput)

def guardrails(state: InputState) -> OverallState:
    """
    Determines if a question is about molecular biology (PPI context).
    """
    # invoke chain (send question to GPT)
    guardrails_output = guardrails_chain.invoke({"question": state.get("question")})
    next_action = guardrails_output.decision
    database_records = None

    if next_action == "end":
        database_records = "Sorry, this question is outside my scope. I can only answer questions about proteins, genes, and pathways."

    return {
        "question": state.get("question"),
        "next_action": next_action,
        "database_records": database_records,
        "cypher_statement": "",
        "cypher_errors": [],
        "steps": ["guardrails"],
    }

# detemrine next step 
def guardrails_condition(state: OverallState) -> Literal["generate_cypher", "generate_final_answer"]:
    if state.get("next_action") == "end":
        return "generate_final_answer"
    return "generate_cypher"


