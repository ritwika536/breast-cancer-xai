from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent.parent

saved = joblib.load(ROOT / "models" / "xgb.joblib")
model, x_test = saved["model"], saved["x_test"]
breslow = joblib.load(ROOT / "models" / "breslow.joblib")
clinical = pd.read_csv(ROOT / "data" / "metabric_clean.csv").set_index("patient_id")
explainer = shap.TreeExplainer(model)

LABELS = {"age": "Age", "t_stage": "Tumour size stage", "n_stage": "Lymph node stage"}

app = FastAPI()

def label(name, value):
    if name in LABELS:
        return LABELS[name]
    if name.startswith(("subtype_", "histology_")):
        kind, group = name.split("_", 1)
        return f"{kind.title()}: {group} ({'yes' if value == 1 else 'no'})"
    return f"{name} ({'above' if value > 0 else 'below'} average)"
@app.get("/")
def home():
    return FileResponse(ROOT / "app" / "index.html")


@app.get("/patients")
def patients():
    return list(x_test.index)


@app.get("/predict/{patient_id}")
def predict(patient_id: str):
    if patient_id not in x_test.index:
        raise HTTPException(404, "Patient not found")

    row = x_test.loc[[patient_id]]
    risk = model.predict(row, output_margin=True)
    curve = breslow.get_survival_function(risk)[0]
    months = np.arange(0, 121, 6)
    survival = [1.0 if m < curve.x[0] else float(curve(m)) for m in months]

    values = pd.Series(explainer(row).values[0], index=x_test.columns)
    top = values.sort_values(key=abs, ascending=False).head(8)
    details = clinical.loc[patient_id]

    def show(value):
        return "unknown" if pd.isna(value) else value

    return {
        "five_year": round(survival[10] * 100),
        "curve": [{"month": int(m), "survival": s} for m, s in zip(months, survival)],
        "details": {
            "Age": show(round(details["age"]) if pd.notna(details["age"]) else None),
            "Tumour size stage": show(None if pd.isna(details["t_stage"]) else f"T{details['t_stage']:.0f}"),
            "Lymph node category": show(None if pd.isna(details["n_stage"]) else f"N{details['n_stage']:.0f}"),
            "Histology": show(details["histology"]),
            "Subtype": show(details["subtype"]),
        },
        "reasons": [
            {"feature": label(k, row[k].iloc[0]), "effect": float(v)}
            for k, v in top.items()
        ],
    }
@app.get("/examples")
def examples():
    ordered = pd.Series(model.predict(x_test, output_margin=True), index=x_test.index).sort_values()
    return {"lower": ordered.index[len(ordered) // 10], "higher": ordered.index[len(ordered) * 9 // 10]}