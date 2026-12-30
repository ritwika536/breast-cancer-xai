# Personalised Breast Cancer Survival Prediction with Explainable AI

Estimates overall survival for breast cancer patients from clinical and gene expression data, and explains each prediction using SHAP.

**Research project only. Not for medical use.**

## Data
From [cBioPortal](https://www.cbioportal.org/datasets):
- METABRIC: training (1583 patients) and internal test (396)
- TCGA-BRCA PanCancer Atlas: external test (1057)

## Results (C-index)
| Model (XGBoost, Cox loss) | Cross-validation | METABRIC test | TCGA |
|---|---|---|---|
| Clinical only | 0.671 | 0.672 | 0.710 |
| Clinical + RNA | 0.683 | 0.685 | 0.713 |

Adding RNA gave a small gain that was not statistically clear (both 95% confidence intervals include zero).

**Survival estimates:** predicted vs observed was 76% vs 78% at 5 years (METABRIC) and 88% vs 90% at 3 years (TCGA). Some METABRIC risk groups differed by up to about 9 points.

## How to run (Windows, Python 3.12)
1. Install:
   ```
   py -3.12 -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Download each study's clinical table as `data/metabric_clinical.tsv` and `data/tcga_clinical.tsv`.
3. Download both full studies and extract them into `data/metabric/` and `data/tcga/`.
4. Create the models folder: `mkdir models`
5. Run:
   ```
   python src/clean_clinical.py
   python src/rna_cox.py
   python src/calibrate.py
   uvicorn app.main:app
   ```
6. Open http://127.0.0.1:8000

## Limitations
- Overall survival includes deaths from causes other than cancer.
- Performance was lowest in patients over 65.
- TCGA has short follow-up and few deaths.
- METABRIC (microarray) and TCGA (RNA-seq) measure expression differently.
- SHAP shows what the model uses, not what causes outcomes.
- The web app works only with METABRIC test patients.