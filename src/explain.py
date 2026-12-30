import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap

saved = joblib.load("models/xgb.joblib")
model, x_test = saved["model"], saved["x_test"]

values = shap.TreeExplainer(model)(x_test)

# Which features matter most across all test patients
shap.plots.beeswarm(values, max_display=15, show=False)
plt.savefig("shap_summary.png", dpi=200, bbox_inches="tight")
plt.close()

# Why one patient (the highest-risk one) got this score
i = int(np.argmax(model.predict(x_test, output_margin=True)))
shap.plots.waterfall(values[i], max_display=10, show=False)
plt.savefig("shap_patient.png", dpi=200, bbox_inches="tight")
plt.close()

print("Explained patient:", x_test.index[i])
