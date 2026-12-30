import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.nonparametric import nelson_aalen_estimator
from sksurv.util import Surv
from sksurv.metrics import concordance_index_censored

METABRIC_RNA = "data/metabric/brca_metabric/data_mrna_illumina_microarray.txt"
TCGA_RNA = "data/tcga/brca_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt"

NUMERIC = ["age", "t_stage", "n_stage"]
CATEGORICAL = ["histology", "subtype"]


def load_rna(path):
    """Return a table with one row per patient and one column per gene."""
    df = pd.read_csv(path, sep="\t")
    df = df.dropna(subset=["Hugo_Symbol"]).drop(columns=["Entrez_Gene_Id"])
    return df.groupby("Hugo_Symbol").mean().T.astype("float32")


class TopGenes(BaseEstimator, TransformerMixin):
    """Keep the k genes most associated with survival in the training data."""

    def __init__(self, k=50):
        self.k = k

    def fit(self, X, y):
        event, time = y["event"], y["time"]
        times, hazard = nelson_aalen_estimator(event, time)
        residual = event.astype(float) - hazard[np.searchsorted(times, time)]
        values = np.asarray(X, dtype=float)
        scores = np.abs(residual @ (values - values.mean(axis=0))) / (values.std(axis=0) + 1e-8)
        self.keep_ = np.argsort(scores)[::-1][: self.k]
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_]


def clinical_steps():
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), CATEGORICAL),
    ])


def target(d):
    return Surv.from_arrays(d["event"].astype(bool), d["time"], name_event="event", name_time="time")


metabric = pd.read_csv("data/metabric_clean.csv")
tcga = pd.read_csv("data/tcga_clean.csv")

# Same split as the clinical baseline
train, test = train_test_split(
    metabric, test_size=0.2, stratify=metabric["event"], random_state=42
)

print("Loading RNA data...")
rna_m = load_rna(METABRIC_RNA)
rna_t = np.log2(load_rna(TCGA_RNA).clip(lower=0) + 1)
rna_t.index = rna_t.index.str[:12]  # sample ID to patient ID
rna_t = rna_t[~rna_t.index.duplicated()]

# Keep only patients that have RNA data
train = train[train["patient_id"].isin(rna_m.index)]
test = test[test["patient_id"].isin(rna_m.index)]
tcga = tcga[tcga["patient_id"].isin(rna_t.index)]

# Genes measured for everyone in both cohorts
genes = rna_m.columns.intersection(rna_t.columns)
x_train = rna_m.loc[train["patient_id"], genes]
x_test = rna_m.loc[test["patient_id"], genes]
x_tcga = rna_t.loc[tcga["patient_id"], genes]

complete = x_train.notna().all() & x_test.notna().all() & x_tcga.notna().all()
varies = (x_train.std() > 0) & (x_tcga.std() > 0)
genes = genes[complete & varies]
print(f"Patients: train {len(train)}, test {len(test)}, TCGA {len(tcga)}. Genes: {len(genes)}")

# Scale METABRIC with training statistics, TCGA with its own (no outcomes used)
mean, std = x_train[genes].mean(), x_train[genes].std()
scaled = [
    (x_train[genes] - mean) / std,
    (x_test[genes] - mean) / std,
    (x_tcga[genes] - x_tcga[genes].mean()) / x_tcga[genes].std(),
]


def combine(clinical, expression):
    expression = expression.add_prefix("gene_")
    return pd.concat([clinical.set_index("patient_id"), expression], axis=1)


sets = [combine(d, x) for d, x in zip([train, test, tcga], scaled)]
targets = [target(d) for d in [train, test, tcga]]
gene_columns = [f"gene_{g}" for g in genes]

preprocess = ColumnTransformer([
    ("clinical", clinical_steps(), NUMERIC + CATEGORICAL),
    ("rna", TopGenes(), gene_columns),
])
model = Pipeline([("features", preprocess), ("cox", CoxPHSurvivalAnalysis())])
search = GridSearchCV(
    model,
        {"features__rna__k": [5, 10, 25, 50], "cox__alpha": [30, 100, 300, 1000]},
    cv=list(StratifiedKFold(5, shuffle=True, random_state=42).split(sets[0], targets[0]["event"])),
)
print("Tuning...")
search.fit(sets[0], targets[0])

clinical_only = Pipeline([
    ("features", clinical_steps()),
    ("cox", CoxPHSurvivalAnalysis(alpha=0.1)),
]).fit(sets[0], targets[0])

print("Best settings:", search.best_params_)
print(f"Cross-validation C-index: {search.best_score_:.3f}")
for name, x, y in zip(["METABRIC test", "TCGA"], sets[1:], targets[1:]):
    print(f"{name}: clinical = {clinical_only.score(x, y):.3f}, "
          f"clinical + RNA = {search.score(x, y):.3f}")
# 95% confidence interval for the gain from adding RNA
rng = np.random.default_rng(42)
for name, x, y in zip(["METABRIC test", "TCGA"], sets[1:], targets[1:]):
    base, full = clinical_only.predict(x), search.predict(x)
    gains = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        gains.append(
            concordance_index_censored(y["event"][i], y["time"][i], full[i])[0]
            - concordance_index_censored(y["event"][i], y["time"][i], base[i])[0]
        )
    low, high = np.percentile(gains, [2.5, 97.5])
    print(f"{name}: RNA gain 95% CI = {low:+.3f} to {high:+.3f}")    
    # ---------- Random Survival Forest and XGBoost ----------
from sksurv.ensemble import RandomSurvivalForest
from xgboost import XGBRegressor


class XGBCox(BaseEstimator):
    """XGBoost with Cox loss, usable inside GridSearchCV."""

    def __init__(self, max_depth=2, n_estimators=200):
        self.max_depth = max_depth
        self.n_estimators = n_estimators

    def fit(self, X, y):
        # XGBoost's Cox format: a negative time means censored
        signed_time = np.where(y["event"], y["time"], -y["time"])
        self.model_ = XGBRegressor(
            objective="survival:cox", max_depth=self.max_depth,
            n_estimators=self.n_estimators, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
        ).fit(X, signed_time)
        return self

    def predict(self, X):
        return self.model_.predict(X, output_margin=True)

    def score(self, X, y):
        return concordance_index_censored(y["event"], y["time"], self.predict(X))[0]


others = {
    "Random Survival Forest": (
        RandomSurvivalForest(n_estimators=200, random_state=42, n_jobs=-1),
        {"features__rna__k": [25, 50], "cox__min_samples_leaf": [15, 30]},
    ),
    "XGBoost": (
        XGBCox(),
        {"features__rna__k": [25, 50], "cox__max_depth": [2, 3],
         "cox__n_estimators": [100, 300]},
    ),
}

for label, (estimator, grid) in others.items():
    print(f"\nTuning {label}...")
    s = GridSearchCV(
        Pipeline([("features", preprocess), ("cox", estimator)]), grid, cv=search.cv
    )
    s.fit(sets[0], targets[0])
    print("Best settings:", s.best_params_)
    print(f"Cross-validation C-index: {s.best_score_:.3f}")
    for name, x, y in zip(["METABRIC test", "TCGA"], sets[1:], targets[1:]):
        print(f"{name}: {s.score(x, y):.3f}")
# ---------- Save the XGBoost model for explanations ----------
import joblib

features = s.best_estimator_.named_steps["features"]
clinical_names = [
    n.split("__", 1)[1] for n in features.named_transformers_["clinical"].get_feature_names_out()
]
gene_names = [gene_columns[i][5:] for i in features.named_transformers_["rna"].keep_]
names = clinical_names + gene_names

joblib.dump({
    "model": s.best_estimator_.named_steps["cox"].model_,
    "x_test": pd.DataFrame(features.transform(sets[1]), columns=names, index=sets[1].index),
}, "models/xgb.joblib")
print("Saved models/xgb.joblib")
# ---------- Fair comparison: clinical-only XGBoost ----------
base = GridSearchCV(
    Pipeline([("features", clinical_steps()), ("cox", XGBCox())]),
    {"cox__max_depth": [2, 3], "cox__n_estimators": [100, 300]},
    cv=search.cv,
)
base.fit(sets[0], targets[0])
print("\nClinical-only XGBoost")
print(f"Cross-validation C-index: {base.best_score_:.3f}")

rng = np.random.default_rng(42)
for name, x, y in zip(["METABRIC test", "TCGA"], sets[1:], targets[1:]):
    without, with_rna = base.predict(x), s.predict(x)
    gains = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        gains.append(
            concordance_index_censored(y["event"][i], y["time"][i], with_rna[i])[0]
            - concordance_index_censored(y["event"][i], y["time"][i], without[i])[0]
        )
    low, high = np.percentile(gains, [2.5, 97.5])
    print(f"{name}: clinical = {base.score(x, y):.3f}, clinical + RNA = {s.score(x, y):.3f}, "
          f"gain 95% CI = {low:+.3f} to {high:+.3f}")        

# ---------- Save risk scores for survival curves and calibration ----------
joblib.dump({
    name: {
        "ids": list(x.index),
        "risk": s.predict(x),
        "event": y["event"],
        "time": y["time"],
    }
    for name, x, y in zip(["train", "test", "tcga"], sets, targets)
}, "models/risk.joblib")
print("Saved models/risk.joblib")
