from neo4j import GraphDatabase
from dotenv import load_dotenv
import os

def test_connection():
    load_dotenv()
    
    # Force bolt protocol
    uri = "bolt://localhost:7687"
    user = os.getenv("NEO4J_USER")
    password = os.getenv("NEO4J_PASSWORD")
    
    print("Debug Info:")
    print(f"URI: {uri}")
    print(f"User: {user}")
    print(f"Password length: {len(password) if password else 0}")
    print("\nAttempting connection...")
    
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session() as session:
            result = session.run("RETURN 1 as test")
            print("\n✅ Successfully connected to Neo4j!")
        driver.close()
    except Exception as e:
        print("\n❌ Failed to connect to Neo4j:")
        print(str(e))

if __name__ == "__main__":
    test_connection() 