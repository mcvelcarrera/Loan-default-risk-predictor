"""Shared preprocessing for the Loan Default Risk Predictor.

Order used by the notebooks:

    load_raw -> remove_outliers -> remove_duplicates -> add_missing_flags -> encode
             -> Imputer (fit / transform) -> add_features

Everything up to `encode` is deterministic row-by-row work, so it is safe to run on the
whole dataset before any train/test split. `Imputer` LEARNS values from the data
(group means and a median), so in the supervised notebook it is fitted on the training
set only and then applied to the test set, which avoids data leakage. In the EDA and the
unsupervised notebooks there is no test set, so it is fitted on the full data.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "credit_risk_dataset.csv"

TARGET = "loan_status"

# Variables kept for modelling after the correlation analysis of the unsupervised notebook
# (the loan_intent_* and person_home_ownership_* dummies are added by `model_features`)
BASE_FEATURES = [
    "person_income", "person_emp_length", "loan_amnt", "loan_int_rate",
    "cb_person_default_on_file", "cb_person_cred_hist_length",
    "int_rate_missing", "emp_length_missing",
    "Interest_to_Income", "prior_default_low_grade",
]


def load_raw(path=DATA_PATH):
    """Raw loan applications (the file uses ';' as separator)."""
    return pd.read_csv(path, sep=";")


def remove_outliers(df):
    """Drop impossible values: ages above 100 and employment lengths above 60 years.
    Rows with a missing employment length are kept (they are imputed later)."""
    keep = (df["person_age"] <= 100) & (
        (df["person_emp_length"] <= 60) | df["person_emp_length"].isna()
    )
    return df[keep].copy()


def remove_duplicates(df):
    """Drop exact duplicate rows, keeping the first copy. Done BEFORE imputation, so that
    imputing missing values cannot make two different rows look identical."""
    return df.drop_duplicates(keep="first").copy()


def add_missing_flags(df):
    """0/1 flags that record which values were missing before imputation."""
    df = df.copy()
    df["int_rate_missing"] = df["loan_int_rate"].isna().astype(int)
    df["emp_length_missing"] = df["person_emp_length"].isna().astype(int)
    return df


def grade_order(df):
    """Loan grades from best to worst (A, B, ..., G)."""
    return sorted(df["loan_grade"].dropna().unique())


def encode(df):
    """Binary, ordinal and one-hot encoding of the categorical variables."""
    df = df.copy()
    # Binary
    df["cb_person_default_on_file"] = df["cb_person_default_on_file"].map({"N": 0, "Y": 1})
    # Ordinal: A = 0, ..., G = 6
    grade_map = {g: i for i, g in enumerate(grade_order(df))}
    df["loan_grade_num"] = df["loan_grade"].astype(str).map(grade_map)
    # One-hot (first category dropped to avoid perfect collinearity)
    intent_dummies = pd.get_dummies(df["loan_intent"], prefix="loan_intent",
                                    drop_first=True, dtype=int)
    home_dummies = pd.get_dummies(df["person_home_ownership"], prefix="person_home_ownership",
                                  drop_first=True, dtype=int)
    return pd.concat([df, intent_dummies, home_dummies], axis=1)


def dummy_columns(df):
    """Names of the one-hot columns created by `encode`: (loan intent, home ownership)."""
    intent_cols = [c for c in df.columns if c.startswith("loan_intent_")]
    home_cols = [c for c in df.columns if c.startswith("person_home_ownership_")]
    return intent_cols, home_cols


class Imputer:
    """Fills the two variables with missing values, using values learned in `fit`:
    - loan_int_rate: mean interest rate of loans with the same grade (overall mean as fallback)
    - person_emp_length: median employment length
    """

    def fit(self, df):
        self.grade_means_ = df.groupby("loan_grade", observed=True)["loan_int_rate"].mean()
        self.rate_mean_ = df["loan_int_rate"].mean()
        self.emp_median_ = df["person_emp_length"].median()
        return self

    def transform(self, df):
        df = df.copy()
        df["loan_int_rate"] = (df["loan_int_rate"]
                               .fillna(df["loan_grade"].map(self.grade_means_))
                               .fillna(self.rate_mean_))
        df["person_emp_length"] = df["person_emp_length"].fillna(self.emp_median_)
        return df


def add_features(df):
    """Engineered variables (needs imputed loan_int_rate and the encoded columns)."""
    df = df.copy()
    # Loan detail ratios
    df["Annual_Interest"] = (df["loan_amnt"] * df["loan_int_rate"]) / 100
    df["Interest_to_Income"] = df["Annual_Interest"] / df["person_income"]
    # Age ratio
    df["cred_hist_to_age"] = df["cb_person_cred_hist_length"] / df["person_age"]
    # Interaction: previous default AND a low grade (D or worse)
    df["prior_default_low_grade"] = (df["cb_person_default_on_file"]
                                     * (df["loan_grade_num"] >= 3).astype(int))
    return df


def model_features(df):
    """Final list of explanatory variables for the supervised models."""
    intent_cols, home_cols = dummy_columns(df)
    return BASE_FEATURES + intent_cols + home_cols
