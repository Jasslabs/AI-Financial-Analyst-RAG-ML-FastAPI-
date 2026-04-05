# app/fraud_model.py

import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib

def train_model():
    df = pd.read_csv("data/transactions.csv")
    
    model = IsolationForest(contamination=0.02)
    model.fit(df[['amount']])
    
    joblib.dump(model, "models/fraud.pkl")

def predict(amount):
    model = joblib.load("models/fraud.pkl")
    pred = model.predict([[amount]])
    return "Fraud" if pred[0] == -1 else "Normal"