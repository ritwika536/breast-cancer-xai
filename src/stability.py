from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor

# Reuse the data loading from rna_cox.py, stopping before any model is trained
code = open("src/rna_cox.py", encoding="utf-8-sig").read()
exec(code.split("preprocess = ColumnTransformer([")[0])

RUNS = 20
train_x, test_x = sets[0], sets[1]
train_y = targets[0]
rng = np.random.default_rng(42)
importance, top5 = [], []

for run in range(RUNS):
    rows = rng.integers(0, len(train_x), len(train_x))  # resample patients
    x, y = train_x.iloc[rows], train_y[rows]

    features = ColumnTransformer([
        ("clinical", clinical_steps(), NUMERIC + CATEGORICAL),
        ("rna", TopGenes(k=50), gene_columns),
    ]).fit(x, y)
    names = [n.split("__", 1)[1] for n in
             features.named_transformers_["clinical"].get_feature_names_out()]
    names += [gene_columns[i][5:] for i in features.named_transformers_["rna"].keep_]

    model = XGBRegressor(
        objective="survival:cox", max_depth=3, n_estimators=300, learning_rate=0.02,
        subsample=0.8, colsample_bytree=0.8, random_state=run,
    ).fit(features.transform(x), np.where(y["event"], y["time"], -y["time"]))

    values = shap.TreeExplainer(model).shap_values(features.transform(test_x))
    importance.append(pd.Series(np.abs(values).mean(axis=0), index=names))
    order = np.argsort(-np.abs(values), axis=1)[:, :5]
    top5.append([{names[i] for i in row} for row in order])
    print(f"Run {run + 1}/{RUNS} done")

table = pd.DataFrame(importance).fillna(0)  # 0 = feature not selected in that run
in_top10 = (table.rank(axis=1, ascending=False) <= 10) & (table > 0)
summary = pd.DataFrame({
    "in_top10_percent": in_top10.mean() * 100,
    "mean_importance": table.mean(),
}).sort_values(["in_top10_percent", "mean_importance"], ascending=False)
summary.to_csv("stability_features.csv")
print("\nMost consistent features:")
print(summary.head(15).round(3))

# For each patient: how many of the top 5 factors do two runs share?
shared = np.array([
    [len(a & b) for a, b in zip(top5[i], top5[j])]
    for i, j in combinations(range(RUNS), 2)
])
print(f"\nPer patient, two runs share on average {shared.mean():.2f} of their top 5 factors")

summary.head(15)["in_top10_percent"][::-1].plot.barh(color="#176f7d", figsize=(7, 5))
plt.xlabel("Runs where the feature was in the top 10 (%)")
plt.tight_layout()
plt.savefig("stability.png", dpi=200)