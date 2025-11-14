"""
Streamlit front-end for Credit Risk Analytics.

It loads the preprocessing pipeline plus the trained downstream models and lets a user
enter a borrower profile to obtain:
1. Probability of being risky (LightGBM binary classifier).
2. Expected interest rate (LightGBM regression).
3. Predicted loan grade (XGBoost classifier).
"""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Dict, List

import importlib
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st
import sys
from sklearn.base import BaseEstimator, TransformerMixin


def _ensure_numpy_pickle_compat() -> None:
    """Alias numpy._core modules expected by old pickles to numpy.core."""
    if "numpy._core" not in sys.modules:
        sys.modules["numpy._core"] = np.core
    if not hasattr(np, "_core"):
        np._core = np.core  # type: ignore[attr-defined]

    for module_name in ("multiarray", "_multiarray_umath", "umath", "numerictypes", "overrides"):
        source = f"numpy.core.{module_name}"
        target = f"numpy._core.{module_name}"
        try:
            module = importlib.import_module(source)
        except ModuleNotFoundError:
            continue
        if target not in sys.modules:
            sys.modules[target] = module


_ensure_numpy_pickle_compat()


class ColumnTransformerToFrame(BaseEstimator, TransformerMixin):
    """Sklearn helper: wrap ColumnTransformer output into a pandas DataFrame."""

    def __init__(self, transformer):
        self.transformer = transformer

    def fit(self, X, y=None):
        self.feature_names_ = self.transformer.get_feature_names_out()
        return self

    def transform(self, X):
        if sp.issparse(X):
            return pd.DataFrame.sparse.from_spmatrix(X, columns=self.feature_names_)
        return pd.DataFrame(X, columns=self.feature_names_)


# ---------------------------------------------------------------------------
# Constants and helpers
# ---------------------------------------------------------------------------

RAW_COLUMNS: List[str] = [
    "id",
    "member_id",
    "loan_amnt",
    "funded_amnt",
    "funded_amnt_inv",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_title",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "loan_status",
    "pymnt_plan",
    "url",
    "desc",
    "purpose",
    "title",
    "zip_code",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "initial_list_status",
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "collections_12_mths_ex_med",
    "mths_since_last_major_derog",
    "policy_code",
    "application_type",
    "annual_inc_joint",
    "dti_joint",
    "verification_status_joint",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "open_acc_6m",
    "open_il_6m",
    "open_il_12m",
    "open_il_24m",
    "mths_since_rcnt_il",
    "total_bal_il",
    "il_util",
    "open_rv_12m",
    "open_rv_24m",
    "max_bal_bc",
    "all_util",
    "total_rev_hi_lim",
    "inq_fi",
    "total_cu_tl",
    "inq_last_12m",
]

GRADE_LETTERS = list("ABCDEFG")
RISK_THRESHOLD = 0.5  # Probability cutoff for risky borrower label


def format_grade_label(value: object) -> str:
    """Map numeric grade encodings (1-7) back to LendingClub letter grades."""
    if value is None:
        return "-"
    str_value = str(value).strip()
    if str_value.upper() in GRADE_LETTERS:
        return str_value.upper()
    if str_value.isdigit():
        idx = int(str_value) - 1
        if 0 <= idx < len(GRADE_LETTERS):
            return GRADE_LETTERS[idx]
    try:
        idx = int(value) - 1
        if 0 <= idx < len(GRADE_LETTERS):
            return GRADE_LETTERS[idx]
    except (TypeError, ValueError):
        pass
    return str_value

STATE_CHOICES = sorted(
    [
        "AK",
        "AL",
        "AR",
        "AZ",
        "CA",
        "CO",
        "CT",
        "DC",
        "DE",
        "FL",
        "GA",
        "HI",
        "IA",
        "ID",
        "IL",
        "IN",
        "KS",
        "KY",
        "LA",
        "MA",
        "MD",
        "ME",
        "MI",
        "MN",
        "MO",
        "MS",
        "MT",
        "NC",
        "ND",
        "NE",
        "NH",
        "NJ",
        "NM",
        "NV",
        "NY",
        "OH",
        "OK",
        "OR",
        "PA",
        "RI",
        "SC",
        "SD",
        "TN",
        "TX",
        "UT",
        "VA",
        "VT",
        "WA",
        "WI",
        "WV",
        "WY",
    ]
)

HOME_OWNERSHIP = ["rent", "mortgage", "own", "other", "none"]
PURPOSE_OPTIONS = [
    "debt_consolidation",
    "credit_card",
    "home_improvement",
    "major_purchase",
    "small_business",
    "car",
    "wedding",
    "medical",
    "moving",
    "vacation",
    "house",
    "renewable_energy",
    "educational",
    "other",
]
EMP_LENGTH_OPTIONS = [
    "< 1 year",
    "1 year",
    "2 years",
    "3 years",
    "4 years",
    "5 years",
    "6 years",
    "7 years",
    "8 years",
    "9 years",
    "10+ years",
]
TERM_OPTIONS = ["36 months", "60 months"]
VERIFICATION_OPTIONS = ["not verified", "source verified", "verified"]
INITIAL_STATUS_OPTIONS = ["f", "w"]


DEFAULT_VALUES: Dict[str, object] = {
    "loan_status": "issued",
    "pymnt_plan": "n",
    "policy_code": 1,
    "application_type": "individual",
    "initial_list_status": "f",
    "verification_status": "source verified",
    "zip_code": "000xx",
    "addr_state": "CA",
    "purpose": "debt_consolidation",
    "emp_length": "5 years",
    "home_ownership": "rent",
    "issue_d": date.today().strftime("%b-%Y"),
    "earliest_cr_line": date(2010, 1, 1).strftime("%b-%Y"),
    "loan_amnt": 10000,
    "funded_amnt": 10000,
    "funded_amnt_inv": 10000,
    "term": "36 months",
    "annual_inc": 65000,
    "dti": 14.0,
    "inq_last_6mths": 1,
    "open_acc": 12,
    "revol_bal": 8000,
    "revol_util": 55.0,
    "total_acc": 20,
    "tot_coll_amt": 0,
    "tot_cur_bal": 25000,
    "total_rev_hi_lim": 15000,
    "acc_now_delinq": 0,
    "collections_12_mths_ex_med": 0,
    "delinq_2yrs": 0,
    "mths_since_last_delinq": 24,
    "mths_since_last_record": np.nan,
    "mths_since_last_major_derog": np.nan,
    "inq_last_12m": 1,
    "inq_fi": 0,
    "total_cu_tl": 2,
}


def format_month_year(value: date) -> str:
    """Convert a date picker value to LendingClub's %b-%Y format."""
    return value.strftime("%b-%Y") if isinstance(value, date) else value


def build_raw_dataframe(form_data: Dict[str, object]) -> pd.DataFrame:
    """Return a single-row DataFrame matching the raw LendingClub schema."""
    row: Dict[str, object] = {col: np.nan for col in RAW_COLUMNS}
    row.update(DEFAULT_VALUES)
    row.update(form_data)

    # Basic consistency tweaks
    row["funded_amnt"] = form_data.get("funded_amnt", row["loan_amnt"])
    row["funded_amnt_inv"] = form_data.get("funded_amnt", row["loan_amnt"])
    row["installment"] = form_data.get("installment") or round(
        row["loan_amnt"] * (0.05 / 12 + 1 / max(1, int(row["term"].split()[0]))), 2
    )
    row["int_rate"] = np.nan  # unknown for brand new applications
    row["grade"] = np.nan
    row["sub_grade"] = np.nan
    row["last_pymnt_d"] = row.get("issue_d")
    row["last_credit_pull_d"] = row.get("issue_d")
    row["next_pymnt_d"] = row.get("issue_d")

    if not row.get("id"):
        row["id"] = int(datetime.utcnow().timestamp())
    if not row.get("member_id"):
        row["member_id"] = row["id"]

    return pd.DataFrame([row])


@st.cache_resource
def load_artifacts():
    base = Path(__file__).resolve().parent
    models_dir = base / "models"
    preprocessing = joblib.load(models_dir / "preprocessing_pipeline.pkl")
    grade_model = joblib.load(models_dir / "grade_xgboost.pkl")
    risk_model = joblib.load(models_dir / "isrisky_lightgbm.pkl")
    interest_model = joblib.load(models_dir / "lightgbm_tuned_model.pkl")
    return preprocessing, grade_model, risk_model, interest_model


# ---------------------------------------------------------------------------
# Streamlit layout
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Credit Risk Decision Assistant",
    page_icon="🏦",
    layout="wide",
)
st.title("🏦 Credit Risk Decision Assistant")
st.write(
    "Feed a prospective loan application to reproduce the preprocessing pipeline and "
    "generate grade, risk and interest-rate predictions with the trained models."
)

with st.expander("ℹ️ How it works", expanded=False):
    st.markdown(
        """
        1. Fill in the borrower and loan characteristics below.
        2. Click **Predict** – the raw inputs are run through the saved preprocessing pipeline (`preprocessing_pipeline.pkl`).
        3. The transformed features feed the three trained models:
           - `grade_xgboost.pkl`: multiclass grade prediction (A–G).
           - `isrisky_lightgbm.pkl`: probability of default / risky borrower.
           - `lightgbm_tuned_model.pkl`: predicted interest rate.
        4. Use the visual output to compare scenarios or to embed into a workflow.
        """
    )

preprocessing_pipeline, grade_model, risk_model, interest_model = load_artifacts()

st.subheader("1️⃣ Borrower & Loan Inputs")
with st.form("loan_form"):
    col1, col2, col3 = st.columns(3)
    loan_amnt = col1.number_input("Requested amount (loan_amnt)", min_value=500, max_value=80000, value=DEFAULT_VALUES["loan_amnt"], step=500)
    term = col2.selectbox("Term", TERM_OPTIONS, index=TERM_OPTIONS.index(DEFAULT_VALUES["term"]))
    purpose = col3.selectbox("Purpose", PURPOSE_OPTIONS, index=PURPOSE_OPTIONS.index(DEFAULT_VALUES["purpose"]))

    col4, col5, col6 = st.columns(3)
    annual_inc = col4.number_input("Annual income", min_value=10000, max_value=500000, value=int(DEFAULT_VALUES["annual_inc"]), step=1000)
    home_ownership = col5.selectbox("Home ownership", HOME_OWNERSHIP, index=HOME_OWNERSHIP.index(DEFAULT_VALUES["home_ownership"]))
    verification_status = col6.selectbox("Verification status", VERIFICATION_OPTIONS, index=VERIFICATION_OPTIONS.index(DEFAULT_VALUES["verification_status"]))

    emp_title = st.text_input("Job title (emp_title)", value="Analyst")
    emp_length = st.selectbox("Years in job (emp_length)", EMP_LENGTH_OPTIONS, index=EMP_LENGTH_OPTIONS.index(DEFAULT_VALUES["emp_length"]))

    col7, col8, col9 = st.columns(3)
    dti = col7.number_input("Debt-to-income ratio (dti)", min_value=0.0, max_value=60.0, value=float(DEFAULT_VALUES["dti"]), step=0.5)
    open_acc = col8.number_input("Open credit lines (open_acc)", min_value=0, max_value=50, value=int(DEFAULT_VALUES["open_acc"]))
    total_acc = col9.number_input("Total credit lines (total_acc)", min_value=0, max_value=100, value=int(DEFAULT_VALUES["total_acc"]))

    col10, col11, col12 = st.columns(3)
    revol_bal = col10.number_input("Revolving balance", min_value=0, max_value=200000, value=int(DEFAULT_VALUES["revol_bal"]), step=500)
    revol_util = col11.number_input("Revolving utilization (%)", min_value=0.0, max_value=150.0, value=float(DEFAULT_VALUES["revol_util"]), step=1.0)
    inq_last_6mths = col12.number_input("Credit inquiries (6m)", min_value=0, max_value=20, value=int(DEFAULT_VALUES["inq_last_6mths"]))

    col13, col14, col15 = st.columns(3)
    delinq_2yrs = col13.number_input("Delinquencies (2 yrs)", min_value=0, max_value=20, value=int(DEFAULT_VALUES["delinq_2yrs"]))
    mths_since_last_delinq = col14.number_input("Months since last delinquency", min_value=0, max_value=200, value=int(DEFAULT_VALUES["mths_since_last_delinq"]))
    mths_since_last_major_derog = col15.number_input("Months since last major derogatory", min_value=0, max_value=200, value=0)

    col16, col17, col18 = st.columns(3)
    tot_cur_bal = col16.number_input("Current total balance (tot_cur_bal)", min_value=0, max_value=1000000, value=int(DEFAULT_VALUES["tot_cur_bal"]), step=1000)
    tot_coll_amt = col17.number_input("Total collections (tot_coll_amt)", min_value=0, max_value=200000, value=int(DEFAULT_VALUES["tot_coll_amt"]), step=100)
    total_rev_hi_lim = col18.number_input("Total revolving high credit limit", min_value=0, max_value=500000, value=int(DEFAULT_VALUES["total_rev_hi_lim"]), step=1000)

    col19, col20, col21 = st.columns(3)
    collections_12_mths_ex_med = col19.number_input("Collections last 12m", min_value=0, max_value=10, value=int(DEFAULT_VALUES["collections_12_mths_ex_med"]))
    acc_now_delinq = col20.number_input("Accounts currently delinquent", min_value=0, max_value=10, value=int(DEFAULT_VALUES["acc_now_delinq"]))
    addr_state = col21.selectbox("Borrower state", STATE_CHOICES, index=STATE_CHOICES.index(DEFAULT_VALUES["addr_state"]))

    col22, col23, col24 = st.columns(3)
    issue_date = col22.date_input("Issue date", value=date.today())
    earliest_cr_line = col23.date_input("Earliest credit line", value=date(2010, 1, 1))
    zip_code = col24.text_input("Zip code (mask with xx)", value="123xx")

    initial_list_status = st.selectbox("Initial list status", INITIAL_STATUS_OPTIONS, index=INITIAL_STATUS_OPTIONS.index(DEFAULT_VALUES["initial_list_status"]))
    application_type = st.selectbox("Application type", ["individual", "joint"], index=0)
    title = st.text_input("Loan title", value="Debt consolidation")
    desc = st.text_area("Short description", value="Working capital / debt consolidation.")

    submitted = st.form_submit_button("Predict risk & grade")

if not submitted:
    st.info("Fill in the form and press **Predict** to see the model outputs.")
    st.stop()


payload = {
    "loan_amnt": loan_amnt,
    "funded_amnt": loan_amnt,
    "term": term,
    "purpose": purpose,
    "annual_inc": annual_inc,
    "home_ownership": home_ownership,
    "verification_status": verification_status,
    "emp_title": emp_title,
    "emp_length": emp_length,
    "dti": dti,
    "open_acc": open_acc,
    "total_acc": total_acc,
    "revol_bal": revol_bal,
    "revol_util": revol_util,
    "inq_last_6mths": inq_last_6mths,
    "delinq_2yrs": delinq_2yrs,
    "mths_since_last_delinq": mths_since_last_delinq,
    "mths_since_last_major_derog": mths_since_last_major_derog or np.nan,
    "tot_cur_bal": tot_cur_bal,
    "tot_coll_amt": tot_coll_amt,
    "total_rev_hi_lim": total_rev_hi_lim,
    "collections_12_mths_ex_med": collections_12_mths_ex_med,
    "acc_now_delinq": acc_now_delinq,
    "addr_state": addr_state,
    "zip_code": zip_code,
    "issue_d": format_month_year(issue_date),
    "earliest_cr_line": format_month_year(earliest_cr_line),
    "initial_list_status": initial_list_status,
    "application_type": application_type,
    "title": title,
    "desc": desc,
}

raw_app = build_raw_dataframe(payload)
processed = preprocessing_pipeline.transform(raw_app)
# Some legacy models were trained without identifier columns, so drop them if present.
processed_for_models = (
    processed.drop(columns=["id"], errors="ignore")
    if isinstance(processed, pd.DataFrame)
    else processed
)

grade_pred = grade_model.predict(processed_for_models)[0]
grade_proba = grade_model.predict_proba(processed_for_models)[0]
risk_proba = risk_model.predict_proba(processed_for_models)[0][1]
interest_pred = float(interest_model.predict(processed_for_models)[0])
is_risky_flag = risk_proba >= RISK_THRESHOLD

col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Predicted Grade", format_grade_label(grade_pred))
col_b.metric("Risk Probability", f"{risk_proba*100:.1f} %")
col_c.metric("Expected Interest Rate", f"{interest_pred:.2f} %")
col_d.metric("Is Risky?", "Yes" if is_risky_flag else "No")
col_d.caption(f"Threshold: {RISK_THRESHOLD:.0%}")

st.subheader("Grade class probabilities")
grade_labels_raw = getattr(grade_model, "classes_", GRADE_LETTERS)
grade_labels = [format_grade_label(label) for label in grade_labels_raw]
grade_df = pd.DataFrame({"Grade": grade_labels, "Probability": grade_proba})
grade_df["Grade"] = pd.Categorical(grade_df["Grade"], categories=GRADE_LETTERS, ordered=True)
grade_df = grade_df.sort_values("Grade")
st.bar_chart(data=grade_df.set_index("Grade"))

st.subheader("Transformed feature snapshot")
st.dataframe(processed.head(1).T, height=400)

st.subheader("Raw borrower payload")
st.dataframe(raw_app.T, height=400)

st.divider()
st.subheader("🚀 Run this app locally")
st.markdown(
    """
    1. **Install dependencies** (ideally in a virtual environment):
       ```bash
       pip install streamlit xgboost lightgbm scikit-learn pandas numpy
       ```
    2. **Launch Streamlit** from the project root:
       ```bash
       streamlit run "Credit risk analytics/app.py"
       ```
    3. Streamlit prints a local URL (e.g. http://localhost:8501). Open it in your browser.
    4. Adjust the sliders / inputs and explore different borrower scenarios.
    """
)
