# Jalankan: uvicorn app:app --reload
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Pipeline dari notebook (StandardScaler + LinearRegression)
model = joblib.load(Path(__file__).parent / "model.joblib")

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Student(BaseModel):
    StudyTimeWeekly: float = Field(ge=0, le=20)
    Absences: int = Field(ge=0, le=30)
    Gender: int = Field(ge=0, le=1)
    Tutoring: int = Field(ge=0, le=1)
    Extracurricular: int = Field(ge=0, le=1)
    Music: int = Field(ge=0, le=1)

@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "index.html")

@app.post("/predict")
def predict(s: Student):
    data = s.model_dump()
    df = pd.DataFrame([data])
    prep, reg = model.named_steps["prep"], model.named_steps["model"]
    x = prep.transform(df)[0]
    scaler = prep.named_transformers_["num"]
    scaling = {n: (m, sd) for n, m, sd in zip(scaler.feature_names_in_, scaler.mean_, scaler.scale_)}

    terms = []
    for name, value, coef in zip(prep.get_feature_names_out(), x, reg.coef_):
        feature = name.split("__")[1]
        term = {"feature": feature, "raw": data[feature], "x": float(value), "coef": float(coef)}
        if feature in scaling:
            term["mean"], term["scale"] = map(float, scaling[feature])
        terms.append(term)

    raw = float(model.predict(df)[0])
    return {"gpa": min(4.0, max(0.0, raw)), "raw": raw,
            "intercept": float(reg.intercept_), "terms": terms}