from neo4j import GraphDatabase
from typing import List, Dict, Any, Set, Tuple
import os
from dotenv import load_dotenv
import spacy
import json
import re
from decimal import Decimal

load_dotenv()

# Load SpaCy model for entity and relation extraction
try:
    nlp = spacy.load("en_core_web_sm")
except:
    os.system("python -m spacy download en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

class KnowledgeGraphBuilder:
    def __init__(self):
        """Initialize Neo4j connection using credentials from .env file"""
        uri = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
        user = os.getenv("NEO4J_USER", "neo4j")
        password = os.getenv("NEO4J_PASSWORD")
        
        if not password:
            raise ValueError("NEO4J_PASSWORD not found in .env file")
            
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        
        # Financial entity patterns
        self.financial_patterns = {
            'MONEY': r'\$\s*\d+(?:\.\d{1,2})?\s*(?:million|billion|trillion|M|B|T)?',
            'PERCENTAGE': r'\d+(?:\.\d+)?%',
            'METRIC': r'revenue|profit|earnings|margin|growth|sales|income|expense',
            'TIME_PERIOD': r'Q[1-4]|quarter|fiscal year|FY\d{2,4}|year'
        }

    def close(self):
        """Close the Neo4j connection"""
        self.driver.close()

    def extract_financial_entities(self, text: str) -> List[Dict[str, str]]:
        """Extract financial entities using regex patterns"""
        entities = []
        
        for entity_type, pattern in self.financial_patterns.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.append({
                    'text': match.group(),
                    'type': entity_type,
                    'start': match.start(),
                    'end': match.end()
                })
        
        return entities

    def extract_entities_relations(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities and relations from text using SpaCy and custom patterns"""
        doc = nlp(text)
        triples = []
        
        # Get financial entities
        financial_entities = self.extract_financial_entities(text)
        
        # Combine SpaCy entities with financial entities
        all_entities = [(ent.text, ent.label_) for ent in doc.ents]
        all_entities.extend([(fe['text'], fe['type']) for fe in financial_entities])
        
        # Extract relationships
        for sent in doc.sents:
            sent_doc = nlp(sent.text)
            
            # Extract subject-verb-object triples
            for token in sent_doc:
                if token.dep_ == "ROOT" and token.pos_ == "VERB":
                    for subject in token.lefts:
                        if subject.dep_ in ["nsubj", "nsubjpass"]:
                            for obj in token.rights:
                                if obj.dep_ in ["dobj", "pobj"]:
                                    # Check if entities are involved
                                    triple = {
                                        "subject": subject.text,
                                        "predicate": token.text,
                                        "object": obj.text,
                                        "sentence": sent.text
                                    }
                                    triples.append(triple)
            
            # Extract financial relationships
            for i, (ent1_text, ent1_type) in enumerate(all_entities):
                for ent2_text, ent2_type in all_entities[i+1:]:
                    if ent1_type in ['MONEY', 'PERCENTAGE'] and ent2_type in ['METRIC', 'TIME_PERIOD']:
                        triple = {
                            "subject": ent2_text,
                            "predicate": "has_value",
                            "object": ent1_text,
                            "sentence": sent.text
                        }
                        triples.append(triple)

        return triples

    def add_triple(self, triple: Dict[str, str]):
        """Add a subject-predicate-object triple to Neo4j with sentence context"""
        with self.driver.session() as session:
            cypher_query = """
            MERGE (s:Entity {name: $subject})
            MERGE (o:Entity {name: $object})
            MERGE (s)-[r:RELATION {name: $predicate}]->(o)
            SET r.sentence = $sentence
            """
            session.run(cypher_query, 
                       subject=triple["subject"],
                       predicate=triple["predicate"],
                       object=triple["object"],
                       sentence=triple.get("sentence", ""))

    def process_chunk(self, text: str, metadata: Dict[str, str] = None):
        """Process a chunk of text and add extracted knowledge to graph"""
        triples = self.extract_entities_relations(text)
        
        # Add metadata as additional context
        if metadata:
            for key, value in metadata.items():
                triple = {
                    "subject": text[:50] + "...",  # Use first 50 chars as identifier
                    "predicate": f"has_{key}",
                    "object": value,
                    "sentence": f"Metadata: {key}={value}"
                }
                triples.append(triple)
        
        for triple in triples:
            self.add_triple(triple)

    def query_graph(self, query: str) -> List[Dict[str, Any]]:
        """Query the knowledge graph"""
        with self.driver.session() as session:
            result = session.run(query)
            return [record.data() for record in result]
            
    def get_related_info(self, entity: str, max_depth: int = 2) -> List[Dict[str, Any]]:
        """Get related information for an entity up to max_depth hops away"""
        query = f"""
        MATCH path = (start:Entity {{name: $entity}})-[*1..{max_depth}]-(related)
        RETURN path, relationships(path) as rels
        LIMIT 10
        """
        
        with self.driver.session() as session:
            result = session.run(query, entity=entity)
            return [record.data() for record in result]

def build_knowledge_graph(chunks: List[str], metadata: Dict[str, str] = None):
    """Build knowledge graph from document chunks"""
    kg = KnowledgeGraphBuilder()
    
    try:
        for chunk in chunks:
            kg.process_chunk(chunk, metadata)
    finally:
        kg.close()

if __name__ == "__main__":
    # Test the knowledge graph builder
    test_text = "NVIDIA reported revenue of $18.12 billion in Q4, with a growth rate of 265%. Gaming revenue reached $2.87 billion."
    kg = KnowledgeGraphBuilder()
    try:
        kg.process_chunk(test_text, {"source": "Q4 2024 Earnings Report"})
        
        # Test querying
        print("\nQuerying for revenue information:")
        results = kg.query_graph("""
        MATCH (m:Entity)-[r:RELATION]->(n:Entity)
        WHERE m.name CONTAINS 'revenue'
        RETURN m.name, r.name, n.name, r.sentence
        """)
        print(json.dumps(results, indent=2))
        
        print("\nGetting related information for 'revenue':")
        related = kg.get_related_info("revenue")
        print(json.dumps(related, indent=2))
    finally:
        kg.close() 