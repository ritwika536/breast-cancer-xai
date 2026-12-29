import numpy as np
import pandas as pd

HISTOLOGY = {
    "Breast Invasive Ductal Carcinoma": "ductal",
    "Breast Invasive Lobular Carcinoma": "lobular",
    "Breast Mixed Ductal and Lobular Carcinoma": "mixed",
}
SUBTYPES = ["LumA", "LumB", "Her2", "Basal", "Normal"]


def common_columns(df):
    out = pd.DataFrame()
    out["patient_id"] = df["Patient ID"]
    out["time"] = df["Overall Survival (Months)"]
    out["event"] = df["Overall Survival Status"].str.startswith("1", na=False).astype(int)
    out["histology"] = df["Cancer Type Detailed"].map(HISTOLOGY).fillna("other")
    return out


def finish(out, df):
    keep = (df["Sex"] == "Female") & df["Overall Survival Status"].notna() & (out["time"] > 0)
    return out[keep].reset_index(drop=True)


def clean_metabric(path):
    df = pd.read_csv(path, sep="\t")
    out = common_columns(df)
    out["age"] = df["Age at Diagnosis"]
    out["t_stage"] = pd.cut(df["Tumor Size"], [0, 20, 50, np.inf], labels=False) + 1
    nodes = df["Lymph nodes examined positive"]
    out["n_stage"] = pd.cut(nodes, [-1, 0, 3, 9, np.inf], labels=False)
    subtype = df["Pam50 + Claudin-low subtype"]
    out["subtype"] = subtype.where(subtype.isin(SUBTYPES))
    return finish(out, df)


def clean_tcga(path):
    df = pd.read_csv(path, sep="\t")
    out = common_columns(df)
    out["age"] = df["Diagnosis Age"]
    t = df["American Joint Committee on Cancer Tumor Stage Code"].str.extract(r"^T(\d)")[0]
    out["t_stage"] = t.astype(float).clip(upper=3).replace(0, np.nan)
    n = df["Neoplasm Disease Lymph Node Stage American Joint Committee on Cancer Code"]
    out["n_stage"] = n.str.extract(r"^N(\d)")[0].astype(float)
    out["subtype"] = df["Subtype"].str.replace("BRCA_", "")
    return finish(out, df)


if __name__ == "__main__":
    data = {
        "metabric": clean_metabric("data/metabric_clinical.tsv"),
        "tcga": clean_tcga("data/tcga_clinical.tsv"),
    }
    for name, d in data.items():
        d.to_csv(f"data/{name}_clean.csv", index=False)
        print(f"\n{name}: {len(d)} patients, {d['event'].sum()} deaths")
        print("Missing values:")
        print(d.isna().sum()[lambda s: s > 0])