from typing import List, Optional
from neo4j.exceptions import CypherSyntaxError
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from langchain_core.output_parsers import StrOutputParser
from langchain_neo4j.chains.graph_qa.cypher_utils import CypherQueryCorrector, Schema

from ..agent_states import OverallState
from ..enhanced_graph import enhanced_graph  

# Creates a list of all relationship triples in your schema
# Example: "Protein" -[:INTERACTS_WITH]-> "Protein"
#Passes that to LangChain’s CypherQueryCorrector
corrector_schema = [
    Schema(rel["start"], rel["type"], rel["end"])
    for rel in enhanced_graph.structured_schema["relationships"]
]
cypher_query_corrector = CypherQueryCorrector(corrector_schema)

# LLM and prompt to validate logic errors in the Cypher
llm = ChatOpenAI(model="gpt-4o")

validate_cypher_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a Cypher expert reviewing a statement written by a junior developer.",
    ),
    (
        "human",
        """You must check the following:
* Are there any syntax errors in the Cypher statement?
* Are any node labels/relationships/properties missing from the schema?
* Are there undefined variables?
* Is the query sufficient to answer the question?

Schema:
{schema}

Question:
{question}

Cypher:
{cypher}

Make sure you don't make any mistakes!"""
    )
])

# output schema for LLM 
# filter model, how cypher queries work with nodes like MATCH (p:Protein {name: "TP53"}) ...
class Property(BaseModel):
    node_label: str
    property_key: str
    property_value: str

class ValidateCypherOutput(BaseModel):
    errors: Optional[List[str]]
    filters: Optional[List[Property]]

validate_cypher_chain = validate_cypher_prompt | llm.with_structured_output(ValidateCypherOutput)

#  LangGraph step: validate generated Cypher query
def validate_cypher(state: OverallState) -> OverallState:
    errors = []
    mapping_errors = []

    cypher = state.get("cypher_statement")
    question = state.get("question")

    # dont execute anything, but checks if the syntax is valid
    try:
        enhanced_graph.query(f"EXPLAIN {cypher}")
    except CypherSyntaxError as e:
        errors.append(e.message)

    #  Use query corrector for direction fixes
    # If the corrector changes the query, we use the new version. 
    # If it fails completely, we record an error
    corrected_cypher = cypher_query_corrector(cypher)
    if corrected_cypher != cypher:
        print("✅ Relationship direction was corrected")
    if not corrected_cypher:
        errors.append("The generated Cypher statement doesn't fit the graph schema")

    # sends the schema, question, and corrected Cypher to GPT-4o. 
    # It returns: A list of high-level semantic errors
    # A list of filters (e.g., Protein.name = 'TP53') we can validate in the next step
    llm_output = validate_cypher_chain.invoke({
        "schema": enhanced_graph.schema,
        "question": question,
        "cypher": corrected_cypher,
    })

    if llm_output.errors:
        errors.extend(llm_output.errors)

    # verifies that any property value the query is filtering
    #  on actually exists in the database
    if llm_output.filters:
        for f in llm_output.filters:
            is_string_type = next(
                prop for prop in enhanced_graph.structured_schema["node_props"][f.node_label]
                if prop["property"] == f.property_key
            )["type"] == "STRING"

            if is_string_type:
                mapping = enhanced_graph.query(
                    f"""
                    MATCH (n:{f.node_label})
                    WHERE toLower(n.`{f.property_key}`) = toLower($value)
                    RETURN 'yes' LIMIT 1
                    """,
                    {"value": f.property_value}
                )
                if not mapping:
                    print(f"❌ Property value not found: {f.property_key} = {f.property_value}")
                    mapping_errors.append(
                        f"Missing mapping for {f.node_label}.{f.property_key} = {f.property_value}"
                    )

    #  Decide what to do next
    if mapping_errors:
        next_action = "end"
    elif errors:
        next_action = "correct_cypher"
    else:
        next_action = "execute_cypher"

    return {
        **state,
        "cypher_statement": corrected_cypher,
        "cypher_errors": errors,
        "next_action": next_action,
        "steps": state.get("steps", []) + ["validate_cypher"]
    }