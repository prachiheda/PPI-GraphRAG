from types import OverallState
from enhanced_graph import enhanced_graph

# Fallback message if the query returns no results
no_results = "I couldn't find any relevant information in the database."

def execute_cypher(state: OverallState) -> OverallState:
    """
    Executes the Cypher statement and stores the results.
    """

    cypher = state.get("cypher_statement")
    results = enhanced_graph.query(cypher)

    return {
        **state,
        "database_records": results if results else no_results,
        "next_action": "end",
        "steps": state.get("steps", []) + ["execute_cypher"],
    }
