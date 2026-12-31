import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.metrics import concordance_index_censored
from sksurv.nonparametric import nelson_aalen_estimator
from sksurv.util import Surv
from xgboost import XGBRegressor

METABRIC = "data/metabric/brca_metabric"
TCGA = "data/tcga/brca_tcga_pan_can_atlas_2018"
NUMERIC = ["age", "t_stage", "n_stage"]
CATEGORICAL = ["histology", "subtype"]


def load_genes(path):
    """One row per patient (or sample), one column per gene."""
    df = pd.read_csv(path, sep="\t")
    df = df.dropna(subset=["Hugo_Symbol"]).drop(columns=["Entrez_Gene_Id", "Cytoband"], errors="ignore")
    return df.groupby("Hugo_Symbol").mean().T.astype("float32")


def by_patient(table):
    table.index = table.index.str[:12]
    return table[~table.index.duplicated()]


class TopGenes(BaseEstimator, TransformerMixin):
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


class XGBCox(BaseEstimator):
    def __init__(self, max_depth=2, n_estimators=200):
        self.max_depth = max_depth
        self.n_estimators = n_estimators

    def fit(self, X, y):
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
train, test = train_test_split(metabric, test_size=0.2, stratify=metabric["event"], random_state=42)

print("Loading data...")
rna_m = load_genes(f"{METABRIC}/data_mrna_illumina_microarray.txt")
rna_t = by_patient(np.log2(load_genes(f"{TCGA}/data_mrna_seq_v2_rsem.txt").clip(lower=0) + 1))
cna_m = load_genes(f"{METABRIC}/data_cna.txt")
cna_t = by_patient(load_genes(f"{TCGA}/data_cna.txt"))

# Keep patients that have both RNA and copy number data
both_m = rna_m.index.intersection(cna_m.index)
both_t = rna_t.index.intersection(cna_t.index)
train = train[train["patient_id"].isin(both_m)]
test = test[test["patient_id"].isin(both_m)]
tcga = tcga[tcga["patient_id"].isin(both_t)]
parts = [(train, rna_m, cna_m), (test, rna_m, cna_m), (tcga, rna_t, cna_t)]

rna_genes = rna_m.columns.intersection(rna_t.columns)
x_m = rna_m.loc[train["patient_id"], rna_genes]
x_t = rna_t.loc[tcga["patient_id"], rna_genes]
rna_genes = rna_genes[x_m.notna().all() & x_t.notna().all() & (x_m.std() > 0) & (x_t.std() > 0)]
cna_genes = cna_m.columns.intersection(cna_t.columns)
print(f"Patients: train {len(train)}, test {len(test)}, TCGA {len(tcga)}")
print(f"RNA genes {len(rna_genes)}, copy number genes {len(cna_genes)}")

mean = rna_m.loc[train["patient_id"], rna_genes].mean()
std = rna_m.loc[train["patient_id"], rna_genes].std()

sets, targets = [], []
for i, (clinical, rna, cna) in enumerate(parts):
    ids = clinical["patient_id"]
    x = rna.loc[ids, rna_genes]
    x = (x - x.mean()) / x.std() if i == 2 else (x - mean) / std
    c = cna.loc[ids, cna_genes].fillna(0)  # missing is treated as no change
    sets.append(pd.concat(
        [clinical.set_index("patient_id"), x.add_prefix("rna_"), c.add_prefix("cna_")], axis=1))
    targets.append(target(clinical))

rna_columns = [f"rna_{g}" for g in rna_genes]
cna_columns = [f"cna_{g}" for g in cna_genes]
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(sets[0], targets[0]["event"]))

blocks = [("clinical", clinical_steps(), NUMERIC + CATEGORICAL), ("rna", TopGenes(), rna_columns)]
experiments = {
    "Clinical + RNA": (blocks, {}),
    "Clinical + RNA + copy number": (
        blocks + [("cna", TopGenes(), cna_columns)], {"features__cna__k": [10, 25, 50]}),
}

for label, (transformers, extra) in experiments.items():
    print(f"\nTuning {label}...")
    grid = {"features__rna__k": [50], "model__max_depth": [3],
            "model__n_estimators": [300], **extra}
    search = GridSearchCV(
        Pipeline([("features", ColumnTransformer(transformers)), ("model", XGBCox())]),
        grid, cv=folds)
    search.fit(sets[0], targets[0])
    print("Best settings:", search.best_params_)
    print(f"Cross-validation C-index: {search.best_score_:.3f}")
    for name, x, y in zip(["METABRIC test", "TCGA"], sets[1:], targets[1:]):
        print(f"{name}: {search.score(x, y):.3f}")
