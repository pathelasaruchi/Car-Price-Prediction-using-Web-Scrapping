# Cars24 Used-Car Price Prediction

This project turns the finalized Cars24 CSV into an auditable regression workflow.
The scraper is intentionally kept separate: `fetch_gurgaon_cars.py` is not imported,
rewritten, or modified by the training pipeline.

## What data is available

The current `gurgaon_cars.csv` has 1,382 rows and these eight columns:

| CSV column | Meaning in this project |
|---|---|
| `car_name` | Full scraped listing title; used as a categorical feature and as a source for title-token proxies |
| `year` | Vehicle year as supplied by the listing |
| `km_driven` | Odometer reading in kilometres |
| `fuel_type` | Fuel category |
| `transmission` | Transmission category |
| `city` | City; currently constant (`Gurgaon`), so it carries no predictive variation |
| `price` | Target in INR; never included in the model input matrix |
| `url` | Listing identifier; reported for duplicate checks, never used as a feature |

This CSV does **not** contain separate `brand`, `model`, `variant`, `registration_year`,
`owner_count`, `engine_cc`, `max_power`, `max_torque`, or `seats` fields. The pipeline
does not invent those values. It derives clearly named title-token proxies, and the
proxy names make their limitations visible. If reliable versions of the absent fields
become available later, add them to the schema and tests before training on them.

## Project layout

```text
Car Price Prediction/
├── gurgaon_cars.csv                # Existing final source; left in place
├── fetch_gurgaon_cars.py           # Existing scraper; left unchanged
├── Extract_cars_24data.ipynb       # Existing EDA notebook; left in place
├── data/
│   └── processed/                  # Engineered data created by the pipeline
├── src/
│   ├── config.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── data_splitting.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   ├── advanced_experiments.py
│   ├── tuning.py
│   ├── feature_selection.py
│   ├── target_transformation.py
│   ├── ensemble.py
│   ├── error_analysis.py
│   ├── explainability.py
│   ├── serialization.py
│   └── train.py
├── models/                         # Saved model bundles and metadata
├── reports/
│   ├── figures/
│   └── metrics/
├── tests/
├── requirements.txt
└── README.md
```

Generated files go under `data/processed/`, `reports/`, and `models/`; the input CSV
and scraper stay at their existing paths.

## File responsibilities and data flow

1. **`src/config.py`** centralizes paths, the target name, source schema, feature
   groups, reference year, random seed, split sizes, and CV settings. Change the
   reference year when the CSV represents a later collection snapshot.
2. **`src/data_cleaning.py`** checks required columns, converts numeric fields,
   normalizes category whitespace/case, reports exact duplicates and repeated URLs,
   identifies impossible values, and counts IQR outliers. Exact duplicate rows are
   removed; invalid/non-positive target prices are excluded because they cannot be
   regression labels. Missing feature values remain for fold-fitted imputers.
   Statistical outliers are reported and retained; they are not automatically deleted.
3. **`src/feature_engineering.py`** derives `car_age`, `km_per_year`,
   `brand_token_proxy`, `brand_model_prefix_proxy`, and a separate title group key.
   Same-year cars have undefined `km_per_year`, which is imputed inside the model
   pipeline. The title-token brand/model values are proxies, not verified fields.
   `city` is excluded because it is constant in the current CSV; `url` is an ID.
4. **`src/data_splitting.py`** creates one reproducible 80/20 holdout and development
   folds. KFold and RepeatedKFold shuffle rows. GroupKFold groups by normalized
   `car_name`, so repeated identical listing titles do not occur in both sides of a
   fold. This is a useful stricter check, but it does not guarantee that different
   titles for the same real vehicle are grouped together.
5. **`src/preprocessing.py`** builds a `ColumnTransformer` with median numeric
   imputation and categorical imputation plus `OneHotEncoder`. It adds
   `StandardScaler` only for Linear/Ridge models. All transformers live inside the
   estimator pipeline, so each CV fold learns preprocessing only from its training
   rows.
6. **`src/models.py`** defines Linear Regression, Ridge, Decision Tree, Random
   Forest, Gradient Boosting, XGBoost, and CatBoost baselines. Optional dependencies
   are imported only when that model is requested; a missing package raises a clear
   install error rather than silently skipping the model.
7. **`src/evaluation.py`** compares models using shared CV folds and reports MAE,
   RMSE, R², MAPE, and fit time. It ranks candidates by CV RMSE with CV MAE as the
   tie-breaker. The final holdout is used only after development experiments.
8. **`src/advanced_experiments.py`** orchestrates the opt-in advanced stage, calling
    the dedicated tuning, feature-selection, target-transformation, and ensemble
    modules.
9. **`src/tuning.py`** demonstrates RandomizedSearchCV and provides Optuna as the
   adaptive search. Search ranges are model-specific. Its early-stopping helper
   accepts a development fold's train/validation rows; the final holdout must never
   be passed as an early-stopping validation set. Optuna is often more efficient
   than a large grid because it can focus trials on promising parameter regions.
10. **`src/feature_selection.py`** compares all features, SelectKBest with mutual
   information, and RFECV when runtime permits. It also provides tree importance
   and validation-set permutation importance. RFECV is intentionally opt-in because
   nested estimator fits can be expensive.
11. **`src/target_transformation.py`** compares the original price target with
    `log1p(price)`. `TransformedTargetRegressor` applies `expm1` on predictions, so
    metrics stay in INR and can be compared fairly.
12. **`src/ensemble.py`** creates inverse-CV-RMSE-weighted Voting and
    StackingRegressor candidates from the top baseline pipelines. Stacking uses
    internal shuffled CV on development data.
13. **`src/error_analysis.py`** creates `actual_price`, `predicted_price`,
    `residual`, `absolute_error`, and `percentage_error`, then summarizes errors by
    vehicle age, mileage/price quantiles, title-token brand proxy, fuel, transmission,
    and city when available.
14. **`src/explainability.py`** uses SHAP TreeExplainer for fitted tree pipelines.
    It creates beeswarm and bar plots and ranks contributions for an individual
    prediction. A positive SHAP value raises the model prediction relative to its
    baseline; a negative value lowers it. With `--shap`, the plots are saved under
    `reports/figures/`.
15. **`src/serialization.py`** saves the full fitted preprocessing/model pipeline
    with joblib and writes a JSON sidecar containing features, metrics, data path,
    training size, and runtime versions.
16. **`src/train.py`** connects the default baseline workflow and provides an
    opt-in advanced run. It writes intermediate data, audits, CV tables, errors,
    model artifacts, and metadata. Individual modules remain importable so learning
    experiments can be run one at a time.

## ML workflow and safeguards

1. **Audit the raw CSV:** inspect schema, invalid numeric conversions, missing
   values, duplicate rows/URLs, category variants, impossible values, and IQR flags.
   Investigate flagged outliers; do not remove them only because they are far from
   the median.
2. **Engineer deterministic features:** derive age and annual mileage using the
   configured collection reference year. Learned transformations are deliberately
   deferred until after splitting.
3. **Split once:** `price` is the target `y`, not a feature in `X`. The final test
   set is created with `test_size=0.20` and `random_state=42`.
4. **Use development-only CV:** compare shuffled KFold, RepeatedKFold, and GroupKFold.
   KFold gives one shuffled partitioning; RepeatedKFold measures sensitivity to
   several shuffled partitionings; GroupKFold tests performance on titles absent
   from the corresponding training fold. These strategies answer different questions.
5. **Fit preprocessing inside pipelines:** imputation, scaling, and encoding are
   refitted per training fold, preventing validation/test leakage.
6. **Compare baselines:** use MAE and RMSE as primary price-error metrics. R² is
   supplementary; MAPE is useful only because this dataset's valid target prices
   are positive, and its percentage can be dominated by low-priced cars.
7. **Tune and experiment on development data only:** opt-in experiments include
   randomized search, Optuna, early stopping, feature selection, log target, and
   ensembles. RepeatedKFold and GroupKFold are robustness comparisons, not substitutes
   for the final test set.
8. **Evaluate final candidates:** the script records CV and test comparison metrics
   after experiments are finished. Do not change parameters after reviewing final
   test results; if you do, collect a new final test set or reserve another holdout.
9. **Analyze and explain:** inspect segment errors, feature importance, and SHAP
   explanations before deciding whether the model is ready for use.
10. **Serialize:** save a single bundle containing the preprocessing and model,
    plus a JSON sidecar for reproducibility.

## Setup

Run commands from this project folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS, XGBoost may also require the OpenMP runtime. If importing XGBoost reports
`libomp.dylib` missing, install the platform OpenMP runtime and reopen the terminal.

## Run

Run the baseline workflow:

```bash
python -m src.train
```

Run the more expensive advanced experiments:

```bash
python -m src.train --advanced --randomized-iterations 10 --optuna-trials 20
```

Add SHAP plots after selecting/fitting a tree-based model:

```bash
python -m src.train --shap
```

`--advanced` can take substantially longer because it runs multiple CV searches,
RFECV, target-scale comparisons, and ensembles. Lower trial counts are useful while
learning or debugging; increase them only after the workflow is verified.

## Expected outputs

- `data/processed/cars_features.csv`: cleaned and engineered rows with source
  columns retained for audit.
- `reports/metrics/data_quality_audit.json`: cleaning counts and outlier fences.
- `reports/metrics/baseline_cv_comparison.csv`: baseline CV ranking and variability.
- `reports/metrics/top3_models.csv`: top candidates by CV RMSE and MAE.
- `reports/metrics/cv_strategy_comparison.csv`: KFold/RepeatedKFold/GroupKFold check
  for the leading baseline when `--advanced` is used.
- `reports/metrics/final_model_comparison.csv`: CV/test metrics and timing.
- `reports/metrics/selected_model_errors.csv` and `errors_by_*.csv`: row and segment
  error analysis.
- `reports/metrics/feature_selection_comparison.csv`,
  `target_scale_comparison.csv`, and `hyperparameter_comparison.csv`: advanced
  experiment tables when `--advanced` is used.
- `reports/metrics/randomized_search_demonstration.csv` and
  `early_stopping_fold_check.csv`: search demonstration and fold-local early-stopping
  results when `--advanced` is used.
- `reports/figures/shap_summary.png` and `shap_global_importance.png`: SHAP plots
  when `--shap` is used with a selected tree-based pipeline.
- `models/*_pipeline.joblib` and `models/*_metadata.json`: serialized final model and
  training metadata.

## Common errors and debugging

- **Missing columns:** compare the CSV header with `REQUIRED_SOURCE_COLUMNS` in
  `src/config.py`. Do not rename or fabricate fields silently.
- **XGBoost/CatBoost/Optuna/SHAP import errors:** install from `requirements.txt`;
  advanced models load lazily and report which dependency is missing.
- **Different row counts:** inspect `data_quality_audit.json`; exact duplicates and
  rows without valid positive target prices are the only rows removed by default.
- **Unknown categories:** `OneHotEncoder(handle_unknown="ignore")` handles categories
  first seen at prediction time without refitting on test data.
- **High CV runtime:** start without `--advanced`; RFECV and hyperparameter search
  multiply the number of fits. Reduce trial counts before increasing them.
- **Weak or unstable test performance:** compare the CV standard deviations, inspect
  group-based CV and error segments, and check whether high-price outliers dominate
  the holdout. Do not repeatedly tune against the final test scores.
- **SHAP rejects the selected estimator:** SHAP TreeExplainer requires a tree-based
  pipeline. The current CLI reports a clear error if CV selects a non-tree model.

