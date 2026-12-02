"""End-to-end runner executing Units I through V and saving outputs to results/."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
AUDIT_DIR = ROOT / "search_audit"
for p in (str(SRC_DIR), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from searchrank.make_logs import generate_logs
from searchrank.parser import run_unit1
from searchrank.modeling import run_unit2
from searchrank.ranking_metrics import run_unit3
from searchrank.storage import plot_dashboard, run_unit4
from searchrank.ranker import run_unit5_rankers
from search_audit.spark_sessionizer import run_spark_audit


def run_pipeline(data_dir="data", results_dir="results", regen=False, full_memmap=False):
    data_path = Path(data_dir)
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    log_file = data_path / "search_logs.jsonl"
    if regen or not log_file.exists():
        generate_logs(output_dir=data_dir, n_impressions=200000, malformed_rate=0.005, seed=42)

    # Unit I
    u1 = run_unit1(data_dir=data_dir, strict=False)
    df = u1["df"]
    u1["pos_metrics"].to_csv(results_path / "position_metrics.csv", index=False)
    u1["query_metrics"].head(15).to_csv(results_path / "top_queries_metrics.csv", index=False)

    # Unit II
    u2 = run_unit2(df)
    (results_path / "glm_summary.txt").write_text(u2["glm"]["summary_text"] + "\n", encoding="utf-8")

    # Unit III
    u3 = run_unit3(df, k=10)
    ranked_df = df[df["position"] > 0].copy()
    sess_cat = ranked_df.groupby("session_id", sort=False)["category"].first()
    ndcg_cat_df = (
        sess_cat.reindex(u3["packed"]["session_ids"])
        .to_frame(name="category")
        .assign(ndcg=u3["ndcg"])
        .groupby("category", as_index=False)["ndcg"]
        .mean()
    )

    # Unit IV
    u4 = run_unit4(
        df,
        u1["pos_metrics"],
        data_dir=data_dir,
        results_dir=results_dir,
        full_memmap=full_memmap,
        n_iter=60,
    )

    # Unit V (PySpark via search_audit + PyTorch RankNet & ListNet)
    spark_out = run_spark_audit(
        logs_csv_path=data_path / "cleaned_sessions.csv",
        doc_catalog_path=data_path / "doc_catalog.csv",
        query_meta_path=data_path / "query_metadata.csv",
        pandas_sessions_df=df,
        catalyst_out_path=results_path / "catalyst_plan.txt",
    )
    u5 = run_unit5_rankers(
        spark_out["features_df"],
        exam_curve=u4["em"]["scaled_exam"],
        epochs=8,
        seed=42,
    )

    dash_path = plot_dashboard(
        em_res=u4["em"],
        pos_metrics=u1["pos_metrics"],
        df=df,
        ndcg_by_group=ndcg_cat_df,
        ranker_comparison=u5["comparison"],
        output_path=results_path / "dashboard.png",
    )
    print(f"[Dashboard] Saved 2x3 diagnostic dashboard to {dash_path}")

    summary = {
        "unit1": {
            "valid_impressions": int(len(df)),
            "bad_lines_skipped": int(u1["parser"].bad_line_count),
            "sessions": int(df["session_id"].nunique()),
            "overall_ctr": round(float(df["clicked"].mean()), 4),
            "zero_result_rate": round(float((df["n_results"] == 0).mean()), 4),
        },
        "unit2": {
            "glm_log_pos_coef": round(float(u2["glm"]["glm_result"].params["np.log(position + 1)"]), 4),
            "durbin_watson": round(float(u2["diagnostics"]["durbin_watson"]), 4),
            "breusch_pagan_lm_pval": round(float(u2["diagnostics"]["breusch_pagan_lm_pval"]), 4),
            "arima_aic": round(float(u2["diagnostics"]["arima_aic"]), 2),
            "sklearn_roc_auc": round(float(u2["ltr"]["roc_auc"]), 4),
        },
        "unit3": {
            "mean_ndcg_10": round(float(u3["ndcg"].mean()), 4),
            "numpy_vs_guvectorize_max_diff": float(abs(u3["dcg_np"] - u3["dcg_numba"]).max()),
            "layout_timing_s": {k: round(float(v), 4) for k, v in u3["layout_timing"].items()},
        },
        "unit4": {
            "memmap_records": int(u4["target_records"]),
            "em_scaled_mae": round(float(u4["em"]["scaled_mae"]), 4),
            "em_norm_mae": round(float(u4["em"]["norm_mae"]), 4),
        },
        "unit5": {
            "spark_window_time_s": round(float(spark_out["window_time_s"]), 3),
            "spark_rdd_time_s": round(float(spark_out["rdd_time_s"]), 3),
            "spark_window_equals_rdd": bool(spark_out["win_vs_rdd_match"]),
            "spark_equals_pandas": bool(spark_out["pandas_match"]),
            "spark_mismatches": int(spark_out["mismatches"]),
            "ndcg10_comparison": {k: round(float(v), 4) for k, v in u5["comparison"].items()},
        },
    }
    (results_path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[Done] Summary saved to results/summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run full SearchRank pipeline (Units I-V).")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--regen", action="store_true", help="Regenerate synthetic logs.")
    parser.add_argument("--full", action="store_true", help="Write 30M records in Unit IV memmap.")
    args = parser.parse_args()
    run_pipeline(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        regen=args.regen,
        full_memmap=args.full,
    )


if __name__ == "__main__":
    main()
