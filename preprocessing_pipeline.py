"""Reusable preprocessing components for credit-risk analytics."""
from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


EXPECTED_FEATURE_ORDER = [
    "id",
    "loan_amnt",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "mths_since_last_major_derog",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "total_rev_hi_lim",
    "term",
    "emp_length",
    "verification_status",
    "loan_issue_year",
    "credit_history_length",
    "home_ownership_mortgage",
    "home_ownership_none",
    "home_ownership_other",
    "home_ownership_own",
    "home_ownership_rent",
    "purpose_credit_card",
    "purpose_debt_consolidation",
    "purpose_educational",
    "purpose_home_improvement",
    "purpose_house",
    "purpose_major_purchase",
    "purpose_medical",
    "purpose_moving",
    "purpose_other",
    "purpose_renewable_energy",
    "purpose_small_business",
    "purpose_vacation",
    "purpose_wedding",
    "application_type_joint",
    "initial_list_status_w",
]

TEXT_COLUMNS = [
    "issue_d",
    "earliest_cr_line",
    "last_pymnt_d",
    "last_credit_pull_d",
    "emp_title",
    "purpose",
    "home_ownership",
    "term",
    "emp_length",
    "verification_status",
    "initial_list_status",
    "application_type",
]

DATE_COLUMNS = [
    "issue_d",
    "earliest_cr_line",
    "last_pymnt_d",
    "last_credit_pull_d",
]

NOMINAL_COLUMNS = ["home_ownership", "purpose", "application_type", "initial_list_status"]

LEAKAGE_COLUMNS = [
    "out_prncp",
    "total_pymnt",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_amnt",
]

EMP_LENGTH_ORDER = {
    "< 1 year": 0,
    "1 year": 1,
    "2 years": 2,
    "3 years": 3,
    "4 years": 4,
    "5 years": 5,
    "6 years": 6,
    "7 years": 7,
    "8 years": 8,
    "9 years": 9,
    "10+ years": 10,
}

VERIFICATION_STATUS_ORDER = {"not verified": 0, "source verified": 1, "verified": 2}


class LendingClubFeatureBuilder(BaseEstimator, TransformerMixin):
    """Engineer numeric and categorical features with consistent business rules."""

    def __init__(
        self,
        missing_threshold: float = 0.8,
        rare_thresh: float = 0.01,
        corr_threshold: float = 0.85,
        whisker: float = 1.5,
    ) -> None:
        self.missing_threshold = missing_threshold
        self.rare_thresh = rare_thresh
        self.corr_threshold = corr_threshold
        self.whisker = whisker
        self.high_missing_cols_: List[str] = []
        self.rare_category_sets_: Dict[str, set] = {}
        self.outlier_bounds_: Dict[str, tuple] = {}
        self.high_corr_cols_: List[str] = []
        self.credit_history_median_: float = 0.0

    def fit(self, X: pd.DataFrame, y=None):
        df = self._validate_input(X)
        self.feature_names_in_ = df.columns.tolist()
        engineered = self._engineer(df, is_fit=True)
        self.feature_names_after_engineering_ = engineered.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame):
        df = self._validate_input(X)
        engineered = self._engineer(df, is_fit=False)

        missing_cols = [
            col for col in self.feature_names_after_engineering_ if col not in engineered.columns
        ]
        for col in missing_cols:
            engineered[col] = 0.0

        extra_cols = [col for col in engineered.columns if col not in self.feature_names_after_engineering_]
        if extra_cols:
            engineered = engineered.drop(columns=extra_cols)

        return engineered[self.feature_names_after_engineering_]

    def _validate_input(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input must be provided as a pandas DataFrame.")
        if "id" not in X.columns:
            raise KeyError("The dataset must contain an 'id' column.")
        return X.copy()

    def _engineer(self, df: pd.DataFrame, is_fit: bool) -> pd.DataFrame:
        df = self._drop_sparse_columns(df, is_fit=is_fit)
        df_numeric, df_text = self._split_blocks(df)
        df_numeric = self._process_numeric_block(df_numeric, is_fit=is_fit)
        df_text = self._process_text_block(df_text, is_fit=is_fit)

        merged = pd.merge(df_numeric, df_text, on="id", how="inner")
        if "credit_history_length" in merged.columns:
            if is_fit:
                self.credit_history_median_ = merged["credit_history_length"].median()
            merged["credit_history_length"] = merged["credit_history_length"].fillna(
                self.credit_history_median_
            )
        return merged

    def _drop_sparse_columns(self, df: pd.DataFrame, is_fit: bool) -> pd.DataFrame:
        work = df.copy()
        if is_fit:
            missing_ratio = work.drop(columns=["id"], errors="ignore").isnull().mean()
            self.high_missing_cols_ = missing_ratio[missing_ratio > self.missing_threshold].index.tolist()

        drop_cols = [col for col in getattr(self, "high_missing_cols_", []) if col in work.columns]
        if drop_cols:
            work = work.drop(columns=drop_cols)
        return work

    def _split_blocks(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        available_text = [col for col in TEXT_COLUMNS if col in df.columns]
        df_text = df[["id"] + available_text].copy()
        df_numeric = df.drop(columns=available_text, errors="ignore")
        return df_numeric, df_text

    def _process_text_block(self, df_text: pd.DataFrame, is_fit: bool) -> pd.DataFrame:
        work = df_text.copy()
        if work.shape[1] == 1:
            return work

        for col in DATE_COLUMNS:
            if col in work.columns:
                work[col] = pd.to_datetime(work[col], format="%b-%Y", errors="coerce")

        if "issue_d" in work.columns:
            work["loan_issue_year"] = work["issue_d"].dt.year

        if "issue_d" in work.columns and "earliest_cr_line" in work.columns:
            work["credit_history_length"] = (
                (work["issue_d"] - work["earliest_cr_line"]).dt.days / 365
            ).round(1)

        if "credit_history_length" in work.columns:
            work["credit_history_length"] = work["credit_history_length"].mask(
                work["credit_history_length"] < 0
            )

        work.drop(columns=DATE_COLUMNS, inplace=True, errors="ignore")

        cat_cols = [col for col in work.columns if work[col].dtype == object and col != "id"]
        for col in cat_cols:
            work[col] = (
                work[col]
                .astype(str)
                .str.strip()
                .str.lower()
                .replace({"nan": np.nan})
            )

        work.drop(columns=["emp_title"], inplace=True, errors="ignore")

        if "emp_length" in work.columns:
            work["emp_length"] = work["emp_length"].map(EMP_LENGTH_ORDER)

        if "term" in work.columns:
            extracted = work["term"].str.extract(r"(\d+)")
            work["term"] = pd.to_numeric(extracted[0], errors="coerce")

        if "verification_status" in work.columns:
            work["verification_status"] = work["verification_status"].map(VERIFICATION_STATUS_ORDER)

        if is_fit or not hasattr(self, "rare_category_sets_"):
            self.rare_category_sets_ = {}

        for col in NOMINAL_COLUMNS:
            if col in work.columns:
                series = work[col].fillna("missing")
                if is_fit:
                    freq = series.value_counts(normalize=True, dropna=False)
                    keep = freq[freq >= self.rare_thresh].index.tolist()
                    self.rare_category_sets_[col] = set(keep)
                valid = self.rare_category_sets_.get(col, set())
                work[col] = series.where(series.isin(valid), other="other")

        return work

    def _process_numeric_block(self, df_numeric: pd.DataFrame, is_fit: bool) -> pd.DataFrame:
        work = df_numeric.copy()
        numeric_cols = [
            col for col in work.select_dtypes(include=[np.number]).columns if col != "id"
        ]

        if is_fit or not hasattr(self, "outlier_bounds_"):
            self.outlier_bounds_ = {}

        for col in numeric_cols:
            series = work[col]
            if series.dropna().empty:
                continue

            if is_fit:
                q1, q3 = series.quantile([0.25, 0.75])
                iqr = q3 - q1
                if iqr == 0:
                    lower, upper = series.min(), series.max()
                else:
                    lower = q1 - self.whisker * iqr
                    upper = q3 + self.whisker * iqr
                self.outlier_bounds_[col] = (lower, upper)

            lower, upper = self.outlier_bounds_.get(col, (series.min(), series.max()))
            work[col] = series.clip(lower=lower, upper=upper)

        corr_candidates = [col for col in numeric_cols if col in work.columns]
        if corr_candidates:
            if is_fit or not hasattr(self, "high_corr_cols_"):
                corr = work[corr_candidates].corr().abs()
                upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
                drop = [column for column in upper.columns if any(upper[column] > self.corr_threshold)]
                self.high_corr_cols_ = drop
            drop_cols = [col for col in getattr(self, "high_corr_cols_", []) if col in work.columns]
            if drop_cols:
                work = work.drop(columns=drop_cols)

        leakage = [col for col in LEAKAGE_COLUMNS if col in work.columns]
        if leakage:
            work = work.drop(columns=leakage)

        return work


class FeatureOrderEnforcer(BaseEstimator, TransformerMixin):
    """Ensure the transformed feature matrix respects a fixed column order."""

    def __init__(self, expected_columns: Iterable[str]) -> None:
        self.expected_columns = list(expected_columns)

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureOrderEnforcer expects pandas DataFrame input during fit.")
        self.feature_names_in_ = X.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureOrderEnforcer expects pandas DataFrame input.")
        df = X.copy()
        df = df[[col for col in df.columns if col in self.expected_columns]]
        for col in self.expected_columns:
            if col not in df.columns:
                df[col] = 0.0
        return df[self.expected_columns]


def select_numeric_columns(df: pd.DataFrame) -> List[str]:
    """Return the numeric predictor columns except the identifier."""
    return [col for col in df.select_dtypes(include=[np.number]).columns if col != "id"]


def select_categorical_columns(df: pd.DataFrame) -> List[str]:
    """Return the categorical predictor columns."""
    return df.select_dtypes(include=["object"]).columns.tolist()


__all__ = [
    "EXPECTED_FEATURE_ORDER",
    "FeatureOrderEnforcer",
    "LendingClubFeatureBuilder",
    "select_numeric_columns",
    "select_categorical_columns",
]
