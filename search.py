import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from whoosh.index import open_dir
from whoosh.qparser import QueryParser
from typing import List, Dict, Tuple
import json
import os

def load_vectorizer():
    """Load the saved TF-IDF vectorizer"""
    with open('faiss_index/vectorizer.json', 'r') as f:
        data = json.load(f)
        vectorizer = TfidfVectorizer(max_features=100)
        vectorizer.vocabulary_ = {k: int(v) for k, v in data['vocabulary'].items()}
        vectorizer.idf_ = np.array(data['idf'])
    return vectorizer

def bm25_search(query: str, top_k: int = 5) -> List[Dict[str, str]]:
    """Perform BM25 search using Whoosh"""
    ix = open_dir("whoosh_index")
    
    with ix.searcher() as searcher:
        query_parser = QueryParser("content", ix.schema)
        q = query_parser.parse(query)
        results = searcher.search(q, limit=top_k)
        
        return [
            {
                'doc_id': hit['doc_id'],
                'content': hit['content'],
                'score': hit.score
            }
            for hit in results
        ]

def dense_search(query: str, top_k: int = 5) -> List[Tuple[int, float]]:
    """Perform dense vector search using FAISS"""
    # Load FAISS index and vectorizer
    index = faiss.read_index('faiss_index/index.faiss')
    vectorizer = load_vectorizer()
    
    # Encode query
    query_vector = vectorizer.transform([query]).toarray()
    
    # Search
    distances, indices = index.search(query_vector.astype('float32'), top_k)
    
    return list(zip(indices[0], distances[0]))

def load_chunk_by_index(index: int) -> Dict[str, str]:
    """Load the actual text chunk given its index"""
    total_chunks = 0
    
    # Iterate through all document chunks to find the right one
    for filename in os.listdir('data/docs'):
        if filename.endswith('.json'):
            with open(f'data/docs/{filename}', 'r') as f:
                doc_data = json.load(f)
                chunks = doc_data['chunks']
                if index < total_chunks + len(chunks):
                    return {
                        'content': chunks[index - total_chunks],
                        'source': doc_data['file_name']
                    }
                total_chunks += len(chunks)
    return {'content': '', 'source': ''}

def hybrid_search(query: str, top_k: int = 5) -> List[Dict[str, str]]:
    """Combine BM25 and dense search results"""
    # Get results from both search methods
    sparse_results = bm25_search(query, top_k)
    dense_results = dense_search(query, top_k)
    
    # Combine results
    combined_results = []
    seen_chunks = set()
    
    # Add BM25 results
    for result in sparse_results:
        chunk = result['content']
        if chunk not in seen_chunks:
            combined_results.append({
                'content': chunk,
                'source': 'BM25 Search'
            })
            seen_chunks.add(chunk)
    
    # Add dense search results
    for idx, score in dense_results:
        result = load_chunk_by_index(idx)
        if result['content'] and result['content'] not in seen_chunks:
            combined_results.append(result)
            seen_chunks.add(result['content'])
    
    # Return unique results, prioritizing order from sparse search
    return combined_results[:top_k] 