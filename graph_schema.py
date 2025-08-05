# graph_schema.py
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_openai import OpenAIEmbeddings
from langchain_neo4j import Neo4jVector

ppi_schema = """
Node properties:
Protein {name: STRING}
Pathway {name: STRING}

Relationships:
(:Protein)-[:INTERACTS_WITH]->(:Protein)
(:Protein)-[:INVOLVED_IN]->(:Pathway)
"""

examples = [
    {
        "question": "Which proteins does TP53 interact with?",
        "query": "MATCH (p:Protein {name: 'TP53'})-[:INTERACTS_WITH]->(interactingProtein:Protein) RETURN DISTINCT interactingProtein.name",
    },
    {
        "question": "Through which proteins can TP53 influence the Apoptosis pathway?",
        "query": "MATCH (src:Protein {name: 'TP53'})-[:INTERACTS_WITH*1..4]-(intermediate:Protein)-[:INVOLVED_IN]->(p:Pathway {name: 'Apoptosis'}) RETURN DISTINCT intermediate.name",
    },
    {
        "question": "What pathways is AKT1 involved in?",
        "query": "MATCH (p:Protein {name: 'AKT1'})-[:INVOLVED_IN]->(pathway:Pathway) RETURN DISTINCT pathway.name",
    },
]

def get_example_selector():
    return SemanticSimilarityExampleSelector.from_examples(
        examples, OpenAIEmbeddings(), Neo4jVector, k=2, input_keys=["question"]
    )
