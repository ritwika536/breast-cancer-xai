import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sksurv.linear_model.coxph import BreslowEstimator
from sksurv.metrics import brier_score
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.util import Surv

data = joblib.load("models/risk.joblib")
train = data["train"]

# Turns a risk score into a survival curve, using training data only
breslow = BreslowEstimator().fit(train["risk"], train["event"], train["time"])
joblib.dump(breslow, "models/breslow.joblib")


def observed_survival(event, time, horizon):
    """Kaplan-Meier survival at the horizon."""
    times, surv = kaplan_meier_estimator(event, time)
    before = surv[times <= horizon]
    return before[-1] if len(before) else 1.0


fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (name, label, horizon) in zip(axes, [("test", "METABRIC test", 60), ("tcga", "TCGA", 36)]):
    d = data[name]
    predicted = np.array([f(horizon) for f in breslow.get_survival_function(d["risk"])])
    groups = pd.qcut(predicted, 5, labels=False, duplicates="drop")

    mean_pred, observed = [], []
    for g in np.unique(groups):
        m = groups == g
        mean_pred.append(predicted[m].mean())
        observed.append(observed_survival(d["event"][m], d["time"][m], horizon))

    y = Surv.from_arrays(d["event"], d["time"])
    model_score = brier_score(y, y, predicted, horizon)[1][0]
    same_for_all = np.full(len(predicted), observed_survival(d["event"], d["time"], horizon))
    reference = brier_score(y, y, same_for_all, horizon)[1][0]

    years = horizon // 12
    print(f"{label}, {years}-year: predicted {predicted.mean():.3f}, "
          f"observed {same_for_all[0]:.3f}, Brier {model_score:.3f} (no-model {reference:.3f})")

    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.plot(mean_pred, observed, "o-")
    ax.set_title(f"{label}: {years}-year survival")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Observed")

plt.tight_layout()
plt.savefig("calibration.png", dpi=200)