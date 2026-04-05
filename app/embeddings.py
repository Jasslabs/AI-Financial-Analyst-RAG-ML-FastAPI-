# app/embeddings.py

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

texts = [
    "Revenue increased by 20%",
    "Company profit declined",
    "Expenses are rising"
]

embeddings = model.encode(texts)

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(np.array(embeddings))

def search(query):
    q_emb = model.encode([query])
    D, I = index.search(np.array(q_emb), k=2)
    return [texts[i] for i in I[0]]