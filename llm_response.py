import requests
from typing import List, Union
import os
from dotenv import load_dotenv

load_dotenv()

def get_llm_response(query: str, context: Union[str, List[str]]) -> str:
    """
    Get response from Mistral API using retrieved context
    Note: You'll need to set MISTRAL_API_KEY in your .env file
    """
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        return "Error: Mistral API key not found. Please set MISTRAL_API_KEY in your .env file."

    # Handle both string and list contexts
    if isinstance(context, list):
        context = "\n".join(context)
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": "mistral-medium",
        "messages": [
            {
                "role": "system",
                "content": """You are a financial analyst AI assistant specializing in NVIDIA's earnings reports. Your role is to:
1. Provide accurate information based on the given context
2. Focus on financial metrics, trends, and business insights
3. Use specific numbers and data points when available
4. Clearly indicate if information is not available in the context
5. Present information in a clear, structured manner
6. Highlight year-over-year or quarter-over-quarter changes when relevant"""
            },
            {
                "role": "user",
                "content": f"""Please analyze the following information and answer the question:

Context:
{context}

Question: {query}

Please provide a clear, structured answer based on the context above. If specific numbers or metrics are mentioned in the context, include them in your response."""
            }
        ]
    }
    
    try:
        response = requests.post(
            "https://api.mistral.ai/v1/chat/completions",
            headers=headers,
            json=data
        )
        
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        else:
            error_msg = f"Error: Failed to get response from Mistral API. Status code: {response.status_code}"
            try:
                error_details = response.json()
                error_msg += f"\nDetails: {error_details}"
            except:
                pass
            return error_msg
            
    except Exception as e:
        return f"Error: Failed to connect to Mistral API: {str(e)}" 