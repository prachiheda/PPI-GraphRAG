from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

from types import OverallState, OutputState

llm = ChatOpenAI(model="gpt-4o")

# Prompt template for final answer generation
generate_final_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful biology assistant."),
    (
        "human",
        """Use the following database results to directly and clearly answer the user's question.

Question: {question}

Results: {results}"""
    ),
])

# Chain that generates the answer
generate_final_chain = generate_final_prompt | llm | StrOutputParser()

# LangGraph node
def generate_final_answer(state: OverallState) -> OutputState:
    """
    Uses the results from the Cypher query to generate a user-facing answer.
    """
    final_answer = generate_final_chain.invoke({
        "question": state.get("question"),
        "results": state.get("database_records"),
    })

    return {
        "answer": final_answer,
        "steps": state.get("steps", []) + ["generate_final_answer"],
        "cypher_statement": state.get("cypher_statement"),
    }
