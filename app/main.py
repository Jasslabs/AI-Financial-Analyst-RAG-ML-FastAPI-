# app/main.py

from fastapi import FastAPI
from fraud_model import predict
from rag import ask

app = FastAPI()

@app.get("/")
def home():
    return {"message": "AI Financial Analyst API"}

@app.get("/fraud")
def fraud_check(amount: float):
    return {"result": predict(amount)}

@app.get("/ask")
def ask_ai(query: str):
    return {"response": ask(query)}