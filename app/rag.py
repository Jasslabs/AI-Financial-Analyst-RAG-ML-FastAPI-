# app/rag.py

from embeddings import search
from openai import OpenAI

client = OpenAI()

def ask(query):
    context = search(query)
    
    prompt = f"""
    Context: {context}
    Question: {query}
    Answer:
    """
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response.choices[0].message.content