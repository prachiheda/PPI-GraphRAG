# enhanced_graph.py
from graph_schema import ppi_schema

class EnhancedPPI:
    def __init__(self, driver):
        self.driver = driver
        self.schema = ppi_schema
        self.structured_schema = {
            "node_props": {
                "Protein": [{"property": "name", "type": "STRING"}],
                "Pathway": [{"property": "name", "type": "STRING"}],
            },
            "relationships": [
                {"start": "Protein", "type": "INTERACTS_WITH", "end": "Protein"},
                {"start": "Protein", "type": "INVOLVED_IN", "end": "Pathway"},
            ],
        }

    def query(self, cypher, params=None):
        with self.driver.session() as session:
            return [dict(record) for record in session.run(cypher, params or {})]

# makea random change here
