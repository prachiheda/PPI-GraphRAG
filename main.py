# ppi_text2cypher.py
# -----------------------------------------------------------
# Graph-RAG demo: “Text ➜ Cypher ➜ Neo4j ➜ Answer” for a
# protein-protein-interaction (PPI) graph.
# -----------------------------------------------------------

import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.retrievers import Text2CypherRetriever
from neo4j_graphrag.llm import OpenAILLM

load_dotenv()                                    # loads .env into os.environ
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
NEO4J_URI       = "bolt://localhost:7687"
NEO4J_USER      = "neo4j"
NEO4J_PASSWORD  = "Praveen@40"

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USER, NEO4J_PASSWORD),
    connection_timeout=15_000   # ms
)

ppi_schema = """
Node properties:
Protein {name: STRING}
Pathway {name: STRING}

Relationship properties:

The relationships:
(:Protein)-[:INTERACTS_WITH]->(:Protein)
(:Protein)-[:INVOLVED_IN]->(:Pathway)
"""

examples = [
    "USER INPUT: 'Through which proteins can TP53 influence the Apoptosis pathway?' "
    "QUERY: MATCH (src:Protein {name:'TP53'})-[:INTERACTS_WITH*1..4]-"
    "(:Protein)-[:INVOLVED_IN]->(p:Pathway {name:'Apoptosis'}) "
    "RETURN DISTINCT p.name"
]

llm = OpenAILLM(
    model_name="gpt-4o",
    api_key=OPENAI_API_KEY,
)

retriever = Text2CypherRetriever(
    driver=driver,
    llm=llm,                     
    neo4j_schema=ppi_schema,
    examples=examples,                  
)

questions = [
    "Which proteins does TP53 interact with?",
    "Through which proteins can TP53 influence the Apoptosis pathway?"
]

for q in questions:
    print(f"\n🟡 Q: {q}")
    result = retriever.search(query_text=q)
    cypher_query = result.metadata.get("cypher", "N/A")
    if hasattr(result, "items"):
        answer_items = [item.content for item in result.items]
        cleaned_answers = []
        for item in answer_items:
            if "'" in item:
                cleaned = item.split("'")[1]
            elif "=" in item:
                cleaned = item.split("=")[-1].strip(">")
            else:
                cleaned = item
            cleaned_answers.append(cleaned)

        if cleaned_answers:
            print(f"🟢 A: {', '.join(cleaned_answers)}")
        else:
            print("🟢 A: No results found.")
    else:
        print("🟢 A: No answer items returned.")

    print(f"🧠 (Cypher used: {cypher_query})")
