import os
from typing import List, Dict, Any
from pathlib import Path
import faiss
import numpy as np
from whoosh.index import create_in, open_dir
from whoosh.fields import Schema, TEXT, ID
from whoosh.analysis import StandardAnalyzer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer
import pypdf
import json
import sys
import traceback
import gc

def create_indices():
    """Create necessary directories and indices if they don't exist"""
    try:
        # Create directories if they don't exist
        for dir_name in ['data/docs', 'faiss_index', 'whoosh_index']:
            Path(dir_name).mkdir(parents=True, exist_ok=True)
        
        # Initialize Whoosh schema and index
        schema = Schema(
            doc_id=ID(stored=True),
            content=TEXT(analyzer=StandardAnalyzer(), stored=True)
        )
        
        if not os.path.exists("whoosh_index/MAIN_WRITELOCK"):
            os.makedirs("whoosh_index", exist_ok=True)
            create_in("whoosh_index", schema)
        
        print("✓ Indices created successfully")
        return True
    except Exception as e:
        print(f"Error creating indices: {str(e)}")
        traceback.print_exc()
        return False

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from PDF file"""
    try:
        with open(pdf_path, 'rb') as file:
            reader = pypdf.PdfReader(file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
        return text
    except Exception as e:
        print(f"Error extracting text from {pdf_path}: {str(e)}")
        traceback.print_exc()
        return ""

def chunk_text(text: str) -> List[str]:
    """Split text into chunks using LangChain's text splitter"""
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,  # Reduced chunk size
            chunk_overlap=50,  # Reduced overlap
            length_function=len
        )
        return text_splitter.split_text(text)
    except Exception as e:
        print(f"Error chunking text: {str(e)}")
        traceback.print_exc()
        return []

def process_single_document(filename: str) -> List[str]:
    """Process a single document and return its chunks"""
    try:
        file_path = os.path.join('data/docs', filename)
        print(f"\nProcessing {filename}...")
        
        # Extract text from PDF
        text = extract_text_from_pdf(file_path)
        if not text:
            print(f"⚠️ No text extracted from {filename}")
            return []
            
        # Create chunks
        chunks = chunk_text(text)
        if not chunks:
            print(f"⚠️ No chunks created from {filename}")
            return []
            
        print(f"✓ Generated {len(chunks)} chunks from {filename}")
        
        # Store chunks for reference
        chunk_data = {
            'chunks': chunks,
            'file_name': filename
        }
        
        with open(f"data/docs/{filename}.json", 'w') as f:
            json.dump(chunk_data, f)
            
        return chunks
    except Exception as e:
        print(f"Error processing {filename}: {str(e)}")
        traceback.print_exc()
        return []

def create_embeddings(chunks: List[str]) -> np.ndarray:
    """Create embeddings using TF-IDF"""
    try:
        print("\nGenerating TF-IDF embeddings...")
        vectorizer = TfidfVectorizer(max_features=100)  # Limit features for memory
        embeddings = vectorizer.fit_transform(chunks)
        
        # Save vectorizer for later use
        with open('faiss_index/vectorizer.json', 'w') as f:
            json.dump({
                'vocabulary': {k: int(v) for k, v in vectorizer.vocabulary_.items()},
                'idf': [float(x) for x in vectorizer.idf_]
            }, f)
        
        return embeddings.toarray()
        
    except Exception as e:
        print(f"Error creating embeddings: {str(e)}")
        traceback.print_exc()
        return None

def update_indices(all_chunks: List[str]) -> bool:
    """Update FAISS and Whoosh indices with the chunks"""
    try:
        if not all_chunks:
            print("No chunks to index!")
            return False
        
        # Create embeddings
        embeddings = create_embeddings(all_chunks)
        if embeddings is None:
            return False
            
        print("\nUpdating FAISS index...")
        np.save('faiss_index/vectors.npy', embeddings)
        vector_dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(vector_dimension)
        index.add(embeddings.astype('float32'))
        faiss.write_index(index, 'faiss_index/index.faiss')
        
        print("Updating Whoosh index...")
        whoosh_idx = open_dir("whoosh_index")
        with whoosh_idx.writer() as writer:
            for i, chunk in enumerate(all_chunks):
                writer.add_document(
                    doc_id=f"chunk_{i}",
                    content=chunk
                )
        
        print("✓ Indices updated successfully")
        return True
    except Exception as e:
        print(f"Error updating indices: {str(e)}")
        traceback.print_exc()
        return False

def process_documents():
    """Process all PDF documents in data/docs directory"""
    try:
        # Initialize indices
        if not create_indices():
            return
        
        # Get all PDF files
        pdf_files = [f for f in os.listdir('data/docs') if f.endswith('.pdf')]
        if not pdf_files:
            print("No PDF files found in data/docs directory!")
            return
            
        print(f"\nFound {len(pdf_files)} PDF files to process")
        
        # Process each document
        all_chunks = []
        for filename in pdf_files:
            chunks = process_single_document(filename)
            all_chunks.extend(chunks)
        
        # Update indices
        if update_indices(all_chunks):
            print(f"\n✓ Successfully processed {len(pdf_files)} documents with {len(all_chunks)} total chunks")
        else:
            print("\n⚠️ Failed to update indices")
            
    except Exception as e:
        print(f"Error in main process: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    process_documents() 