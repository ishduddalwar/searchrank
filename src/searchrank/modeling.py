"""Unit II: Patsy design matrices, statsmodels GLM & diagnostics, and leak-free sklearn LTR pipeline."""

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.arima.model import ARIMA
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "bm25_score",
    "popularity",
    "rating",
    "price_fit",
    "freshness",
    "query_len",
    "n_results",
]
CATEGORICAL_FEATURES = ["category", "query_intent"]


def build_patsy_matrices(df):
    """Build Patsy click-model design matrix with log rank decay, interaction, and contrast coding."""
    ranked = df[(df["position"] > 0) & df["category"].notna()].copy()
    formula_main = "clicked ~ np.log(position + 1) * query_len + C(category)"
    y, X = patsy.dmatrices(formula_main, data=ranked, return_type="dataframe")

    # Contrast-coding example: Sum (deviation) coding for category.
    formula_contrast = "clicked ~ np.log(position + 1) + C(category, Sum)"
    y_sum, X_sum = patsy.dmatrices(formula_contrast, data=ranked, return_type="dataframe")
    return {
        "y": y,
        "X": X,
        "y_contrast": y_sum,
        "X_contrast": X_sum,
        "formula_main": formula_main,
        "formula_contrast": formula_contrast,
    }


def fit_click_glm(df):
    """Fit a statsmodels Binomial GLM on the Patsy design matrix."""
    mats = build_patsy_matrices(df)
    glm_model = sm.GLM(mats["y"], mats["X"], family=sm.families.Binomial())
    glm_result = glm_model.fit()

    contrast_model = sm.GLM(mats["y_contrast"], mats["X_contrast"], family=sm.families.Binomial())
    contrast_result = contrast_model.fit()
    return {
        "glm_result": glm_result,
        "contrast_result": contrast_result,
        "summary_text": str(glm_result.summary()),
        "contrast_summary_text": str(contrast_result.summary()),
        "design_columns": list(mats["X"].columns),
        "contrast_columns": list(mats["X_contrast"].columns),
    }


def daily_ctr_diagnostics(df):
    """Run OLS trend + Durbin-Watson/Breusch-Pagan diagnostics and ARIMA on daily CTR."""
    work = df[df["position"] > 0].copy()
    work["date"] = pd.to_datetime(work["ts"]).dt.floor("D")
    daily = (
        work.groupby("date", as_index=False)
        .agg(impressions=("clicked", "count"), clicks=("clicked", "sum"))
        .assign(
            ctr=lambda d: d["clicks"] / d["impressions"],
            day_idx=lambda d: np.arange(len(d), dtype=float),
        )
    )

    X_ols = sm.add_constant(daily["day_idx"])
    ols_res = sm.OLS(daily["ctr"], X_ols).fit()
    dw_stat = float(durbin_watson(ols_res.resid))
    bp_lm, bp_lm_pval, bp_f, bp_f_pval = het_breuschpagan(ols_res.resid, X_ols)

    arima_aic = None
    if len(daily) >= 5:
        arima_res = ARIMA(daily["ctr"].to_numpy(), order=(1, 0, 0)).fit()
        arima_aic = float(arima_res.aic)

    return {
        "daily": daily,
        "ols_result": ols_res,
        "durbin_watson": dw_stat,
        "breusch_pagan_lm_pval": float(bp_lm_pval),
        "breusch_pagan_f_pval": float(bp_f_pval),
        "arima_aic": arima_aic,
    }


def session_group_split(df, test_size=0.2, seed=42):
    """Split ranked impressions into train/test keeping entire sessions together."""
    ranked = df[df["position"] > 0].copy().reset_index(drop=True)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(ranked, ranked["clicked"], groups=ranked["session_id"]))
    train_df = ranked.iloc[train_idx].reset_index(drop=True)
    test_df = ranked.iloc[test_idx].reset_index(drop=True)
    return train_df, test_df


def build_ltr_pipeline():
    """Build a leak-free scikit-learn ColumnTransformer + LogisticRegression pipeline."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preproc = ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocess", preproc),
        ("clf", LogisticRegression(max_iter=500, C=1.0)),
    ])


def train_pointwise_ranker(df, test_size=0.2, seed=42, train_df=None, test_df=None):
    """Train leak-free pointwise click model on session-grouped split."""
    if train_df is None or test_df is None:
        train_df, test_df = session_group_split(df, test_size=test_size, seed=seed)

    # Assert zero session overlap to guard against data leakage.
    overlap = set(train_df["session_id"]).intersection(set(test_df["session_id"]))
    if overlap:
        raise RuntimeError(f"Session leakage detected across split: {len(overlap)} shared sessions")

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    pipe = build_ltr_pipeline()
    pipe.fit(train_df[feature_cols], train_df["clicked"])

    test_probs = pipe.predict_proba(test_df[feature_cols])[:, 1]
    auc = float(roc_auc_score(test_df["clicked"], test_probs))
    ll = float(log_loss(test_df["clicked"], test_probs))

    return {
        "pipeline": pipe,
        "train_df": train_df,
        "test_df": test_df,
        "test_probs": test_probs,
        "roc_auc": auc,
        "log_loss": ll,
    }


def run_unit2(df):
    """Run Patsy GLM, daily CTR diagnostics, and sklearn pointwise LTR pipeline."""
    glm_out = fit_click_glm(df)
    diag_out = daily_ctr_diagnostics(df)
    ltr_out = train_pointwise_ranker(df)

    log_pos_coef = float(glm_out["glm_result"].params["np.log(position + 1)"])
    print(
        f"[Unit II] GLM log(position+1) coef={log_pos_coef:.4f}, "
        f"DW={diag_out['durbin_watson']:.3f}, BP_p={diag_out['breusch_pagan_lm_pval']:.3f}, "
        f"sklearn ROC-AUC={ltr_out['roc_auc']:.4f}"
    )
    return {
        "glm": glm_out,
        "diagnostics": diag_out,
        "ltr": ltr_out,
    }
