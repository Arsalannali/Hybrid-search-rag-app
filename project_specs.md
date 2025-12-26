✅ Final Tech Stack (All Free & Local-Friendly)
Part	Tool
LLM	Mistral 
Dense Search	FAISS
Sparse Search	Whoosh (BM25)
Knowledge Graph	Neo4j Community
Chunking/Parsing	langchain.text_splitter or custom
Frontend	Streamlit

project structure
rag-app/
├── app.py                     # Streamlit UI + core logic
├── preprocess.py              # Chunking, embedding, indexing
├── kg_builder.py              # Extract triples + populate Neo4j
├── search.py                  # Hybrid search logic (BM25 + FAISS)
├── llm_response.py            # Calls Mistral (via Ollama)
├── data/
│   └── docs/                  # Store PDFs or text files
├── faiss_index/
├── whoosh_index/
├── .env                       # Neo4j credentials
├── requirements.txt
