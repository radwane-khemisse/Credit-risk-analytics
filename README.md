# Credit Risk Analytics

Credit analysts need a fast way to translate messy borrower data into lending decisions. This project packages the full LendingClub workflow into three notebooks, a reusable preprocessing pipeline, trained models in `models/`, and a Streamlit decision assistant (`app.py`). Together they answer:

1. Is this borrower risky?
2. What interest rate keeps the portfolio balanced?
3. Which LendingClub grade (A-G) does the profile resemble?

![Streamlit hero](images/1.png)

---

## Why it matters

Working through 880k+ loans, the notebooks document business-grade data cleaning, feature engineering, and model selection:

| Notebook | Focus | Highlights |
| --- | --- | --- |
| [`1_data_preprocessing.ipynb`](1_data_preprocessing.ipynb) | Data cleansing and feature engineering. | Builds the `LendingClubFeatureBuilder`, removes leakage fields, handles missingness, caps outliers, encodes employment length and verification order, and prepares column subsets for downstream tasks. |
| [`2_InterestRate_Prediction.ipynb`](2_InterestRate_Prediction.ipynb) | Regression for `int_rate`. | Evaluates Linear/Ridge/Lasso, Random Forest, Gradient Boosting, XGBoost, and LightGBM; tuned LightGBM wins with **MAE 2.10pp / RMSE 2.69pp / R^2 0.63**. |
| [`3_Grade_Prediction.ipynb`](3_Grade_Prediction.ipynb) | Multiclass grade + binary risk classification. | LightGBM grade model reaches **Accuracy 0.455 / Macro-F1 0.377 / Balanced Acc 0.436**. Binary LightGBM best model hits **Accuracy 0.80 / ROC-AUC 0.89** and is saved as `isrisky_lightgbm.pkl`. |

Reusable code from these notebooks lives in [`preprocessing_pipeline.py`](preprocessing_pipeline.py) and the serialized objects under `models/`.

---

## Repository layout

```
Credit risk analytics/
|-- app.py
|-- preprocessing_pipeline.py
|-- models/
|   |-- preprocessing_pipeline.pkl
|   |-- grade_xgboost.pkl
|   |-- isrisky_lightgbm.pkl
|   `-- lightgbm_tuned_model.pkl
|-- images/
|-- *.ipynb
|-- loan*.csv
```

---

## Streamlit decision assistant

![Borrower form](images/2.png)
![Inputs continued](images/3.png)
![Inputs continued](images/4.png)

1. Fill in all borrower and loan characteristics (loan amount, term, DTI, derogatories, etc.).
2. Click **Predict risk & grade**. The raw payload is converted to a full LendingClub row via `build_raw_dataframe`, processed by the cached pipeline (`preprocessing_pipeline.pkl`), and then scored by the three pickle files inside `models/`.
3. The dashboard surfaces the outputs and debugging panes.

![Predictions](images/5.png)
![Transformed features](images/6.png)
![Raw payload](images/7.png)

What you get:

- LendingClub letter grade plus the probability distribution across classes.
- Risk probability with a deterministic Yes/No badge (50% threshold by default).
- Expected interest rate from the tuned LightGBM regressor.
- Snapshots of the transformed feature vector and the raw borrower payload for auditing.

---

## Models folder

The `models/` directory contains all artifacts required by `app.py`:

- `preprocessing_pipeline.pkl` (~200 MB): scikit-learn pipeline composed of the feature builder, column transformer, and `ColumnTransformerToFrame` helper so that inference stays in pandas DataFrame form.
- `grade_xgboost.pkl`: multiclass gradient boosted trees trained in notebook 3.
- `isrisky_lightgbm.pkl`: binary LightGBM classifier (best ROC-AUC model) plus tuned parameters listed in notebook 3.
- `lightgbm_tuned_model.pkl`: LightGBM regressor from notebook 2 with Bayesian tuned hyperparameters.

Retrain the notebooks to refresh these files whenever the dataset evolves.

---

## Train (Colab) vs. Infer (local)

- **Training / refreshing models**: to run the notebooks on Google Colab without path errors, create a Drive folder named `Credit risk analytics` (same casing) and reproduce the structure referenced in [`1_data_preprocessing.ipynb`](1_data_preprocessing.ipynb), [`2_InterestRate_Prediction.ipynb`](2_InterestRate_Prediction.ipynb), and [`3_Grade_Prediction.ipynb`](3_Grade_Prediction.ipynb). At minimum, that folder should look like:
  ```
  Credit risk analytics/
  ├── loan.csv
  ├── models
  └── *.ipynb
  ```
  Check the notebooks’ `drive.mount` cells for the exact layout before running the training/export sections. Once Colab finishes training, download the refreshed `.pkl` files and overwrite the local `models/` directory.
- **Inference only**: if you just want to consume the existing models, skip Colab entirely and run the Streamlit app locally (instructions below). No notebook runtime is required in that scenario.

---

## Run locally

![Run locally](images/8.png)

```bash
# Install dependencies (venv recommended)
pip install streamlit xgboost lightgbm scikit-learn pandas numpy joblib

# Launch the dashboard from the project root
streamlit run "Credit risk analytics/app.py"
```

Open the URL that Streamlit prints (default http://localhost:8501) and explore borrower scenarios. The app keeps identifiers inside the preprocessing stage for feature engineering but drops them before hitting the legacy pickled models, guaranteeing compatibility.

---

## Next steps

1. Add SHAP or permutation importance plots to expose the drivers of each prediction.
2. Introduce monitoring hooks that log payloads and outputs for drift tracking.
3. Extend the UI with multi-scenario comparisons or capital allocation calculators to help portfolio managers reason about trade-offs.

Contributions and refinements are welcome!
