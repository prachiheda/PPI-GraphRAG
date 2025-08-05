from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from types import OverallState
from graph_schema import get_example_selector, ppi_schema
from enhanced_graph import EnhancedPPI

# load dynamic example selector and schema
example_selector = get_example_selector()
llm = ChatOpenAI(model="gpt-4o")

# prompt generate Cypher query using schema + similar examples
text2cypher_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "Given an input question, convert it to a Cypher query. No pre-amble."
                "Do not wrap the response in any backticks or anything else. Respond with a Cypher statement only!"
            ),
        ),
        (
            "human",
            (
                """You are a Neo4j expert. Given an input question, create a syntactically correct Cypher query to run.
Do not wrap the response in any backticks or anything else. Respond with a Cypher statement only!
Here is the schema information:
{schema}

Below are a number of examples of questions and their corresponding Cypher queries:

{fewshot_examples}

User input: {question}
Cypher query:"""
            ),
        ),
    ]
)

# chain 
text2cypher_chain = text2cypher_prompt | llm | StrOutputParser()

# 
def generate_cypher(state: OverallState) -> OverallState:
    """
    Generates a Cypher query from the user question using PPI schema + few-shot examples.
    """
    question = state["question"]
    schema = ppi_schema  # from graph_schema.py

    # Build few-shot examples dynamically based on semantic similarity
    fewshot_examples = "\n\n".join(
        [
            f"Question: {ex['question']}\nCypher: {ex['query']}"
            for ex in example_selector.select_examples({"question": question})
        ]
    )

    cypher_query = text2cypher_chain.invoke({
        "question": question,
        "schema": schema,
        "fewshot_examples": fewshot_examples,
    })

    return {
        **state,
        "cypher_statement": cypher_query,
        "steps": state.get("steps", []) + ["generate_cypher"],
    }
