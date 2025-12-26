# Hybrid Search RAG System

A powerful Retrieval-Augmented Generation (RAG) system that combines multiple search approaches:
- Dense Vector Search (FAISS)
- Sparse Search (Whoosh/BM25)
- Knowledge Graph (Neo4j)

## 🌟 Features

- **Hybrid Search**: Combines BM25 and dense vector search for better retrieval
- **Knowledge Graph**: Extracts entities and relationships from documents using Neo4j
- **LLM Integration**: Uses Mistral API for intelligent response generation
- **Local-First**: All components can run locally
- **Modern UI**: Built with Streamlit for easy interaction
- **Document Processing**: Supports PDF and text files
- **Entity Extraction**: Automatic extraction of entities and relationships from documents

## 📋 Prerequisites

- Python 3.8+ (tested with Python 3.12)
- Neo4j Community Edition or Neo4j Desktop
- Mistral API key
- Git

## 🚀 Installation

1. Clone the repository:
```bash
git clone https://github.com/Arsalannali/Hybrid-search-rag-app.git
cd hybrid-search-rag-app
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements_fixed.txt
# Note: requirements_fixed.txt includes compatible versions for Python 3.12
```

4. Set up environment variables:
Create a `.env` file in the root directory:
```bash
NEO4J_URI=neo4j://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password_here
MISTRAL_API_KEY=your_mistral_api_key_here
```

5. Install SpaCy model:
```bash
python -m spacy download en_core_web_sm
```

6. Start Neo4j database:
   - If using Neo4j Desktop: Start your instance
   - If using Neo4j Community Edition: `brew services start neo4j` (macOS) or start the service

7. Preprocess documents (optional - if you want to index documents):
```bash
python preprocess.py
```

## 💻 Usage

1. Start the application:
```bash
source venv/bin/activate  # Activate virtual environment
streamlit run app.py
```

2. Open your browser and navigate to the URL shown (usually `http://localhost:8501`)

3. Ask questions about your documents in the web interface

## 🏗️ Architecture

The system follows this pipeline:

```
User Query
    ↓
Extract Entities/Intents
    ↓
Hybrid Search Engine (BM25 + FAISS)
    ↓
Top Chunks
    ↓
Knowledge Graph Lookup
    ↓
Combine All Data
    ↓
LLM (Mistral) → Final Answer
```

1. **Hybrid Search**: Combines BM25 (sparse) and FAISS (dense) vector search
2. **Knowledge Graph**: Queries Neo4j for related entities and relationships
3. **Context Combination**: Merges search results with KG insights
4. **LLM Generation**: Uses Mistral API to generate comprehensive answers

## 📁 Project Structure

```
hybrid-search-rag-app/
├── app.py                     # Streamlit UI + main application logic
├── preprocess.py              # Document chunking, embedding, indexing
├── kg_builder.py              # Knowledge graph extraction and Neo4j population
├── search.py                  # Hybrid search logic (BM25 + FAISS)
├── llm_response.py            # Mistral API integration for response generation
├── test_neo4j_connection.py   # Neo4j connection testing utility
├── data/
│   └── docs/                  # Store PDFs or text files to process
├── faiss_index/               # FAISS vector indices (generated)
├── whoosh_index/              # Whoosh search indices (generated)
├── requirements.txt           # Original requirements
├── requirements_fixed.txt     # Fixed requirements for Python 3.12
├── .env                       # Environment variables (create this)
└── README.md                  # This file
```

## 🔧 Configuration

### Environment Variables (.env)
- `NEO4J_URI`: Neo4j connection URI (default: `neo4j://127.0.0.1:7687`)
- `NEO4J_USER`: Neo4j username (default: `neo4j`)
- `NEO4J_PASSWORD`: Neo4j password
- `MISTRAL_API_KEY`: Your Mistral API key

## 📚 Example Queries

Once the app is running, you can ask questions like:
- "What was NVIDIA's revenue in Q1 2025?"
- "How did NVIDIA perform in Q2 compared to Q1?"
- "What are the key growth drivers mentioned?"

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Neo4j for graph database
- FAISS for efficient vector similarity search
- Whoosh for full-text search
- Mistral AI for LLM capabilities
- Streamlit for the web interface

## 📧 Contact

For questions or support, please open an issue on GitHub.

**Repository**: https://github.com/Arsalannali/Hybrid-search-rag-app 