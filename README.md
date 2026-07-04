# Breast Cancer Survival Analysis — Kaplan-Meier & Cox Proportional Hazards

End-to-end survival analysis on real clinical oncology data (METABRIC breast cancer
cohort), applying Kaplan-Meier estimation, log-rank testing, and multivariable Cox
Proportional Hazards regression to identify prognostic factors for patient survival.

## Dataset

**Source:** [Breast Cancer METABRIC dataset on Kaggle](https://www.kaggle.com/datasets/raghadalharbi/breast-cancer-gene-expression-profiles-metabric)
(Molecular Taxonomy of Breast Cancer International Consortium — a real, peer-reviewed
clinical research cohort of ~2,500 breast cancer patients, Curtis et al., *Nature* 2012).

**To get the data:**
1. Create a free Kaggle account (if you don't have one)
2. Go to the link above and click "Download"
3. Unzip and place `Breast Cancer METABRIC.csv` into the `data/` folder of this project

The dataset includes clinical variables (age, tumor size/stage, treatment history,
receptor status, lymph node involvement) and survival outcome (`Overall Survival (Months)`,
`Overall Survival Status`) — `data_preprocessing.py` normalizes both onto the
`overall_survival_months` / `overall_survival` names/encoding the rest of the pipeline
expects. This clinical-only file does not include gene expression/mutation data; a
separate Kaggle mirror (`gunesevitan/breast-cancer-metabric`) adds ~500 gene expression
columns if that extension is pursued later (see below).

## What this project does

1. **Data preprocessing** (`src/data_preprocessing.py`) — loads and cleans the raw
   clinical data, handles missing values, encodes categorical variables, and defines
   the time-to-event structure (duration = `overall_survival_months`, event = death).

2. **Kaplan-Meier survival analysis** (`src/survival_analysis.py`) — estimates
   overall survival probability over time, and compares survival curves across
   clinical subgroups (e.g., hormone therapy status, tumor stage) using the
   log-rank test to check whether differences are statistically significant.

3. **Cox Proportional Hazards modeling** (`src/cox_model.py`) — fits a multivariable
   Cox model to quantify how multiple clinical factors (age, tumor size/stage,
   treatment, receptor status) jointly affect mortality risk, reports hazard ratios
   with confidence intervals, evaluates model discrimination (concordance index),
   and formally tests the proportional hazards assumption using scaled Schoenfeld
   residuals — a step that's frequently skipped in beginner-level survival projects.

4. **Visualization** — Kaplan-Meier curves, a forest plot of hazard ratios, and
   diagnostic plots, saved to `outputs/`.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

Results (plots + a summary of findings) are written to the `outputs/` folder.

## Methodology notes

- **Kaplan-Meier** is non-parametric and estimates the survival function directly
  from observed (possibly censored) survival times, without assuming a distribution.
- **Log-rank test** compares survival curves between groups to check whether
  observed differences are statistically significant or could be due to chance.
- **Cox Proportional Hazards** is semi-parametric: it estimates the effect of
  multiple covariates on the hazard (instantaneous risk of death) without assuming
  a baseline hazard shape, under the assumption that hazard ratios between groups
  stay constant over time (the "proportional hazards assumption" — tested explicitly
  in this project via Schoenfeld residuals).

## Future extensions

- Random Survival Forest comparison (non-parametric alternative to Cox)
- Incorporating gene expression features (dimensionality reduction + Cox-Lasso)
- Time-varying covariate models if the PH assumption is violated for any variable

## Why this project

Built to apply predictive modeling and statistical rigor to real-world clinical
oncology data — including formal outcome definition, censoring-aware modeling,
and assumption testing — as a hands-on complement to general data science and
predictive analytics experience.
