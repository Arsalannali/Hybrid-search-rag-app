import streamlit as st
from search import hybrid_search
from llm_response import get_llm_response
from kg_builder import KnowledgeGraphBuilder
import json
import os

st.set_page_config(
    page_title="NVIDIA Earnings Report QA",
    layout="wide"
)

def get_kg_insights(query: str, kg: KnowledgeGraphBuilder) -> dict:
    """Get relevant insights from knowledge graph"""
    insights = {}
    
    # Extract potential entities from query
    query_lower = query.lower()
    entity_keywords = ['revenue', 'profit', 'earnings', 'growth', 'q1', 'q2', 'q3', 'q4']
    
    for keyword in entity_keywords:
        if keyword in query_lower:
            # Get related information for the entity
            related_info = kg.get_related_info(keyword)
            if related_info:
                insights[keyword] = related_info
            
            # If it's a metric, try to find its values
            if keyword in ['revenue', 'profit', 'earnings', 'growth']:
                values = kg.query_graph(f"""
                MATCH (m:Entity)-[r:RELATION]->(v:Entity)
                WHERE m.name CONTAINS '{keyword}'
                AND r.name = 'has_value'
                RETURN m.name, v.name, r.sentence
                ORDER BY m.name
                """)
                if values:
                    insights[f"{keyword}_values"] = values
    
    return insights

def format_kg_insights(insights: dict) -> str:
    """Format knowledge graph insights for display"""
    if not insights:
        return ""
    
    formatted = "\n### Knowledge Graph Insights\n"
    for key, value in insights.items():
        if key.endswith('_values'):
            metric = key.replace('_values', '')
            formatted += f"\n**{metric.title()} Information:**\n"
            for item in value:
                formatted += f"- {item['m.name']} is {item['v.name']} ({item['r.sentence']})\n"
        else:
            formatted += f"\n**Related to {key}:**\n"
            for item in value[:3]:  # Limit to top 3 related items
                if 'path' in item:
                    formatted += f"- Connected through: {item['rels']}\n"
    
    return formatted

def main():
    st.title("NVIDIA Earnings Report QA")
    
    # Initialize knowledge graph
    kg = KnowledgeGraphBuilder()
    
    # Main chat interface
    st.write("Ask questions about NVIDIA's earnings reports (Q1-Q4 2025)")
    query = st.text_input("Enter your question:")
    
    if query:
        with st.spinner("Searching and generating response..."):
            # Get relevant documents through hybrid search
            relevant_docs = hybrid_search(query)
            
            # Get insights from knowledge graph
            kg_insights = get_kg_insights(query, kg)
            
            # Generate response using Mistral
            context = "\n".join([doc['content'] for doc in relevant_docs])
            kg_context = format_kg_insights(kg_insights)
            
            enhanced_context = f"{context}\n\nAdditional insights from knowledge graph:\n{kg_context}"
            response = get_llm_response(query, enhanced_context)
            
            # Display response
            st.write("### Answer")
            st.write(response)
            
            # Display knowledge graph insights if available
            if kg_insights:
                st.write(kg_context)
            
            # Option to view sources
            with st.expander("View Source Documents"):
                for i, doc in enumerate(relevant_docs, 1):
                    st.write(f"Source {i}:")
                    st.write(doc['content'])
                    st.write("---")

if __name__ == "__main__":
    main() 