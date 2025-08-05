from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from types import OverallState
from enhanced_graph import enhanced_graph

llm = ChatOpenAI(model="gpt-4o")

# Prompt template for correcting Cypher
correct_cypher_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a Cypher expert reviewing a statement written by a junior developer. "
                "You need to correct the Cypher statement based on the provided errors. No preamble. "
                "Do not wrap the response in any backticks or anything else. Respond with a Cypher statement only!"
            ),
        ),
        (
            "human",
            (
                """Check for invalid syntax or semantics and return a corrected Cypher statement.

Schema:
{schema}

Note: Do not include any explanations or apologies in your responses.
Do not wrap the response in any backticks or anything else.
Respond with a Cypher statement only!

The question is:
{question}

The Cypher statement is:
{cypher}

The errors are:
{errors}

Corrected Cypher statement:"""
            ),
        ),
    ]
)

# Chain to connect prompt + LLM + parser
correct_cypher_chain = correct_cypher_prompt | llm | StrOutputParser()

# LangGraph node function
def correct_cypher(state: OverallState) -> OverallState:
    """
    Corrects the Cypher statement using the original question and list of validation errors.
    """
    corrected = correct_cypher_chain.invoke({
        "question": state["question"],
        "cypher": state["cypher_statement"],
        "errors": state["cypher_errors"],
        "schema": enhanced_graph.schema,
    })

    return {
        **state,
        "cypher_statement": corrected,
        "next_action": "validate_cypher",  # loop back for re-validation
        "steps": state.get("steps", []) + ["correct_cypher"],
    }
