import joblib
import pandas as pd
from sksurv.metrics import concordance_index_censored

data = joblib.load("models/risk.joblib")

for name, label in [("test", "metabric"), ("tcga", "tcga")]:
    d = data[name]
    df = pd.read_csv(f"data/{label}_clean.csv").set_index("patient_id").loc[d["ids"]]
    df["risk"], df["event"], df["time"] = d["risk"], d["event"], d["time"]
    df["age_group"] = pd.cut(df["age"], [0, 50, 65, 120], labels=["50 or under", "51-65", "over 65"])

    print(f"\n{label.upper()}")
    for column in ["subtype", "age_group"]:
        for group, g in df.groupby(column, observed=True):
            deaths = int(g["event"].sum())
            if deaths < 20:
                print(f"  {group}: {len(g)} patients, {deaths} deaths (too few to judge)")
                continue
            score = concordance_index_censored(g["event"], g["time"], g["risk"])[0]
            print(f"  {group}: {len(g)} patients, {deaths} deaths, C-index {score:.3f}")
            