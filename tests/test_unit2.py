"""Unit II tests: Patsy design matrices, statsmodels GLM & diagnostics, leak-free sklearn Pipeline."""

import numpy as np
import pandas as pd

from searchrank.modeling import (
    build_patsy_matrices,
    daily_ctr_diagnostics,
    fit_click_glm,
    session_group_split,
    train_pointwise_ranker,
)


def _make_joined_sample(n_sessions=40, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    cats = ["electronics", "apparel", "home", "books"]
    intents = ["navigational", "exploratory"]
    base = pd.Timestamp("2026-01-01 09:00:00")

    for s_idx in range(n_sessions):
        day_offset = s_idx % 8
        ts = base + pd.Timedelta(days=day_offset, minutes=s_idx * 3)
        cat = cats[s_idx % len(cats)]
        intent = intents[s_idx % 2]
        q_len = 2 + (s_idx % 3)
        sid = f"u_{s_idx // 2:03d}_s{s_idx % 2 + 1:04d}"
        for pos in range(1, 6):
            bm25 = float(rng.uniform(0.2, 0.95))
            pop = float(rng.uniform(0.1, 0.9))
            p_click = np.clip((0.7 / np.log(pos + 1.5)) * (0.4 * bm25 + 0.4 * pop), 0.02, 0.95)
            rows.append({
                "user_id": f"u_{s_idx // 2:03d}",
                "session_id": sid,
                "ts": ts,
                "query": f"query_{cat}",
                "query_len": q_len,
                "n_results": 50,
                "position": pos,
                "doc_id": f"d_{pos:03d}",
                "clicked": int(rng.random() < p_click),
                "add_to_cart": 0,
                "category": cat,
                "query_intent": intent,
                "bm25_score": bm25,
                "popularity": pop,
                "rating": float(rng.uniform(3.0, 5.0)),
                "price_fit": float(rng.uniform(0.2, 0.9)),
                "freshness": float(rng.uniform(0.2, 0.9)),
            })
    return pd.DataFrame(rows)


def test_patsy_and_glm():
    df = _make_joined_sample()
    mats = build_patsy_matrices(df)
    assert "np.log(position + 1):query_len" in mats["X"].columns
    assert any("C(category, Sum)" in c for c in mats["X_contrast"].columns)

    res = fit_click_glm(df)
    assert "np.log(position + 1)" in res["glm_result"].params.index
    assert res["contrast_result"].params["np.log(position + 1)"] < 0


def test_daily_diagnostics():
    df = _make_joined_sample(n_sessions=60)
    diag = daily_ctr_diagnostics(df)
    assert 0.0 <= diag["durbin_watson"] <= 4.0
    assert 0.0 <= diag["breusch_pagan_lm_pval"] <= 1.0
    assert diag["arima_aic"] is not None


def test_leak_free_session_split_and_pipeline():
    df = _make_joined_sample(n_sessions=50)
    train_df, test_df = session_group_split(df, test_size=0.25, seed=42)
    assert set(train_df["session_id"]).isdisjoint(set(test_df["session_id"]))

    out = train_pointwise_ranker(df, test_size=0.25, seed=42)
    assert 0.0 <= out["roc_auc"] <= 1.0
    assert len(out["test_probs"]) == len(out["test_df"])
