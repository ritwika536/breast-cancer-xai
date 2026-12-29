import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

NUMERIC = ["age", "t_stage", "n_stage"]
CATEGORICAL = ["histology", "subtype"]

metabric = pd.read_csv("data/metabric_clean.csv")
tcga = pd.read_csv("data/tcga_clean.csv")

train, test = train_test_split(
    metabric, test_size=0.2, stratify=metabric["event"], random_state=42
)

preprocess = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
    ("cat", make_pipeline(
        SimpleImputer(strategy="constant", fill_value="unknown"),
        OneHotEncoder(handle_unknown="ignore"),
    ), CATEGORICAL),
])
model = make_pipeline(preprocess, CoxPHSurvivalAnalysis(alpha=0.1))


def target(d):
    return Surv.from_arrays(d["event"].astype(bool), d["time"])


model.fit(train, target(train))

for name, d in [("METABRIC train", train), ("METABRIC test", test), ("TCGA", tcga)]:
    print(f"{name}: C-index = {model.score(d, target(d)):.3f}")