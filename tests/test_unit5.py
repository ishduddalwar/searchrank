"""Unit V tests: PySpark Window vs RDD custom partitioner parity, Catalyst plan, and PyTorch rankers."""

import numpy as np
import pandas as pd

from searchrank.parser import Sessionizer
from searchrank.ranker import run_unit5_rankers
from search_audit.spark_sessionizer import (
    capture_catalyst_explain,
    create_spark_session,
    sessionize_dataframe_window,
    sessionize_rdd_custom_partitioner,
)


def test_pyspark_window_vs_rdd_matches_pandas(tmp_path):
    rows = [
        {"user_id": "u1", "ts": "2026-01-01T10:00:00", "query": "shoes", "query_len": 1, "n_results": 20, "position": 1, "doc_id": "d1", "clicked": 1, "add_to_cart": 0},
        {"user_id": "u1", "ts": "2026-01-01T10:15:00", "query": "shoes", "query_len": 1, "n_results": 20, "position": 2, "doc_id": "d2", "clicked": 0, "add_to_cart": 0},
        {"user_id": "u1", "ts": "2026-01-01T11:00:00", "query": "boots", "query_len": 1, "n_results": 20, "position": 1, "doc_id": "d3", "clicked": 1, "add_to_cart": 1},
        {"user_id": "u2", "ts": "2026-01-01T09:00:00", "query": "toaster", "query_len": 1, "n_results": 0, "position": 0, "doc_id": "", "clicked": 0, "add_to_cart": 0},
    ]
    raw_df = pd.DataFrame(rows)
    pd_sess = Sessionizer(gap_seconds=1800).assign_sessions(raw_df)
    pd_map = {
        (r.user_id, str(r.ts), r.query, int(r.position), r.doc_id): r.session_id
        for r in pd_sess.assign(ts=pd_sess["ts"].astype(str)).itertuples(index=False)
    }

    csv_path = tmp_path / "raw.csv"
    raw_df.to_csv(csv_path, index=False)

    spark = create_spark_session("TestSearchAudit")
    try:
        sdf = spark.read.csv(str(csv_path), header=True, inferSchema=True)
        win_df = sessionize_dataframe_window(sdf, gap_seconds=1800)
        plan_file = tmp_path / "plan.txt"
        capture_catalyst_explain(win_df, plan_file)
        assert plan_file.exists() and "Window" in plan_file.read_text(encoding="utf-8")

        win_map = {
            (r["user_id"], str(r["ts"]), r["query"], int(r["position"]), r["doc_id"]): r["session_id"]
            for r in win_df.collect()
        }
        rdd_rows = sessionize_rdd_custom_partitioner(sdf, num_partitions=4, gap_seconds=1800).collect()
        rdd_map = {
            (r["user_id"], str(r["ts"]), r["query"], int(r["position"]), r["doc_id"]): r["session_id"]
            for r in rdd_rows
        }
        assert win_map == pd_map
        assert rdd_map == pd_map
    finally:
        spark.stop()


def test_pytorch_ranknet_and_listnet():
    rng = np.random.default_rng(99)
    rows = []
    for s in range(60):
        sid = f"u_{s:03d}_s0001"
        for pos in range(1, 7):
            bm25 = float(rng.uniform(0.1, 0.99))
            pop = float(rng.uniform(0.1, 0.99))
            rating = float(rng.uniform(2.0, 5.0))
            price_fit = float(rng.uniform(0.1, 0.99))
            rel = float(np.clip(0.35 * bm25 + 0.30 * pop + 0.20 * ((rating - 1) / 4) + 0.15 * price_fit, 0.1, 0.95))
            clicked = int(rng.random() < (rel * (0.9 / np.sqrt(pos))))
            rows.append({
                "session_id": sid,
                "ts": pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=s),
                "query": "headphones",
                "query_len": 2,
                "n_results": 50,
                "position": pos,
                "doc_id": f"d_{pos}",
                "clicked": clicked,
                "category": "electronics" if s % 2 == 0 else "apparel",
                "query_intent": "navigational",
                "bm25_score": bm25,
                "popularity": pop,
                "rating": rating,
                "price_fit": price_fit,
                "freshness": float(rng.uniform(0.1, 1.0)),
                "true_relevance": rel,
            })
    df = pd.DataFrame(rows)
    out = run_unit5_rankers(df, epochs=4, seed=42)
    assert set(out["comparison"].keys()) == {"Default", "Sklearn", "RankNet", "ListNet"}
    for v in out["comparison"].values():
        assert 0.0 <= v <= 1.0
