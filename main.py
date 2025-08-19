from json import encoder
import numpy as np
from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel
import joblib

test_app = FastAPI()

scaler = joblib.load('scaler (1).pkl')
model = joblib.load('loan_model.pkl')

class LoanFeatures(BaseModel):
    no_of_dependents: int
    education: str
    self_employed: str
    income_annum: float
    loan_amount: float
    loan_term: float
    cibil_score: float
    residential_assets_value: float
    commercial_assets_value: float
    luxury_assets_value: float
    bank_asset_value: float


@test_app.post("/predict")
def predict(features: LoanFeatures, pd=None):
    df = pd.DataFrame([features.dict()])

    cat_cols = ["education", "self_employed"]
    df_cat = encoder.transform(df[cat_cols])

    num_cols = ["no_of_dependents", "income_annum", "loan_amount", "loan_term",
                "cibil_score", "residential_assets_value", "commercial_assets_value",
                "luxury_assets_value", "bank_asset_value"]

    df_num = scaler.transform(df[num_cols])
    X = np.hstack([df_num, df_cat])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X).max()

    return {"loan_status": int(pred), "probability": float(prob)}


if __name__ == '__main__':
    uvicorn.run(test_app, host='127.0.0.1', port=8001)