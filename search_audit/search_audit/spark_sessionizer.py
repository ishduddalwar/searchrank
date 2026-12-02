"""Distributed PySpark sessionization: Window functions vs RDD custom partitioner."""

import os
import sys
import time
import zlib
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


DEFAULT_JAVA_HOME = r"C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"


def _configure_spark_env():
    """Ensure JAVA_HOME and PySpark Python executables are configured for local mode."""
    if not os.environ.get("JAVA_HOME") and Path(DEFAULT_JAVA_HOME).exists():
        os.environ["JAVA_HOME"] = DEFAULT_JAVA_HOME
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)


def create_spark_session(app_name="SearchAudit"):
    """Create a local-mode SparkSession."""
    _configure_spark_env()
    spark = (
        SparkSession.builder.master("local[*]")
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def user_crc32_partitioner(user_id):
    """Deterministic custom partition function keying records by user_id."""
    return zlib.crc32(str(user_id).encode("utf-8"))


def sessionize_dataframe_window(spark_df, gap_seconds=1800):
    """Sessionize search impressions using PySpark Window lag + cumulative sum."""
    work = (
        spark_df.withColumn("doc_id", F.coalesce(F.col("doc_id"), F.lit("")))
        .withColumn("ts_epoch", F.unix_timestamp(F.to_timestamp(F.col("ts"))))
    )
    w_order = Window.partitionBy("user_id").orderBy("ts_epoch", "query", "position", "doc_id")
    w_cum = w_order.rowsBetween(Window.unboundedPreceding, Window.currentRow)

    prev_ts = F.lag("ts_epoch", 1).over(w_order)
    is_new = F.when(prev_ts.isNull() | ((F.col("ts_epoch") - prev_ts) > gap_seconds), 1).otherwise(0)

    out = (
        work.withColumn("is_new_session", is_new)
        .withColumn("session_num", F.sum("is_new_session").over(w_cum))
        .withColumn(
            "session_id",
            F.concat(F.col("user_id"), F.lit("_s"), F.lpad(F.col("session_num").cast("string"), 4, "0")),
        )
        .drop("is_new_session", "ts_epoch")
    )
    return out


def _partition_sessionize(partition_iter, gap_seconds=1800):
    """Sessionize records inside a single user-partitioned Spark partition."""
    by_user = {}
    for user_id, rec in partition_iter:
        by_user.setdefault(user_id, []).append(rec)

    for user_id, recs in by_user.items():
        recs.sort(key=lambda r: (r["ts_epoch"], r["query"], r["position"], r["doc_id"]))
        prev_ts = None
        session_num = 0
        for rec in recs:
            ts_val = rec["ts_epoch"]
            if prev_ts is None or (ts_val - prev_ts) > gap_seconds:
                session_num += 1
            prev_ts = ts_val
            out = dict(rec)
            out["session_num"] = session_num
            out["session_id"] = f"{user_id}_s{session_num:04d}"
            out.pop("ts_epoch", None)
            yield out


def sessionize_rdd_custom_partitioner(spark_df, num_partitions=8, gap_seconds=1800):
    """Sessionize search impressions via RDD partitionBy(custom_partitioner) + mapPartitions."""
    prep = spark_df.withColumn("doc_id", F.coalesce(F.col("doc_id"), F.lit(""))).withColumn(
        "ts_epoch", F.unix_timestamp(F.to_timestamp(F.col("ts")))
    )
    kv_rdd = prep.rdd.map(lambda row: (row["user_id"], row.asDict()))
    partitioned = kv_rdd.partitionBy(num_partitions, user_crc32_partitioner)
    sessionized_rdd = partitioned.mapPartitions(lambda it: _partition_sessionize(it, gap_seconds=gap_seconds))
    return sessionized_rdd


def build_feature_dataframe(spark, logs_csv_path, doc_catalog_path, query_meta_path, gap_seconds=1800):
    """Load CSVs in Spark, sessionize with Window, join catalog/query tables, and filter ranked rows."""
    raw_df = spark.read.csv(str(logs_csv_path), header=True, inferSchema=True).select(
        "user_id",
        "ts",
        "query",
        "query_len",
        "n_results",
        "position",
        "doc_id",
        "clicked",
        "add_to_cart",
    )
    sess_df = sessionize_dataframe_window(raw_df, gap_seconds=gap_seconds)

    doc_df = spark.read.csv(str(doc_catalog_path), header=True, inferSchema=True).select(
        "doc_id",
        "query",
        "bm25_score",
        "popularity",
        "rating",
        "price_fit",
        "freshness",
        "default_score",
        "true_relevance",
    )
    q_df = spark.read.csv(str(query_meta_path), header=True, inferSchema=True).select(
        "query",
        "query_id",
        "category",
        "query_intent",
    )

    ranked_sess = sess_df.filter(F.col("position") > 0)
    joined = ranked_sess.join(F.broadcast(q_df), on="query", how="left").join(
        doc_df, on=["doc_id", "query"], how="left"
    )
    return sess_df, joined


def capture_catalyst_explain(spark_df, output_path):
    """Capture df.explain(True) output to a text file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # PySpark 3.5+/4.x routes explain() to stdout, or _jdf.queryExecution().toString()
    plan_text = spark_df._jdf.queryExecution().toString()
    # Also include formatted parsed/analyzed/optimized/physical plan via explain(extended=True) capture.
    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        spark_df.explain(True)
    explain_str = buf.getvalue().strip()
    if not explain_str:
        explain_str = plan_text
    out.write_text(explain_str + "\n", encoding="utf-8")
    return str(out)


def run_spark_audit(
    logs_csv_path,
    doc_catalog_path,
    query_meta_path,
    pandas_sessions_df=None,
    catalyst_out_path="results/catalyst_plan.txt",
    gap_seconds=1800,
):
    """Run both PySpark sessionizers, compare against Pandas, save Catalyst plan, return features."""
    spark = create_spark_session()
    try:
        raw_df = spark.read.csv(str(logs_csv_path), header=True, inferSchema=True).select(
            "user_id",
            "ts",
            "query",
            "query_len",
            "n_results",
            "position",
            "doc_id",
            "clicked",
            "add_to_cart",
        )

        # (a) DataFrame Window sessionization
        t0 = time.perf_counter()
        win_df = sessionize_dataframe_window(raw_df, gap_seconds=gap_seconds)
        win_rows = win_df.select("user_id", "ts", "query", "position", "doc_id", "session_id").collect()
        win_time_s = time.perf_counter() - t0

        # (b) RDD custom partitioner + mapPartitions sessionization
        t0 = time.perf_counter()
        rdd_out = sessionize_rdd_custom_partitioner(raw_df, num_partitions=8, gap_seconds=gap_seconds)
        rdd_rows = rdd_out.map(
            lambda r: (r["user_id"], str(r["ts"]), r["query"], int(r["position"]), r["doc_id"], r["session_id"])
        ).collect()
        rdd_time_s = time.perf_counter() - t0

        # Build sorted key->session_id maps to verify exact parity.
        win_map = {
            (r["user_id"], str(r["ts"]), r["query"], int(r["position"]), r["doc_id"]): r["session_id"]
            for r in win_rows
        }
        rdd_map = {
            (r[0], r[1], r[2], r[3], r[4]): r[5]
            for r in rdd_rows
        }
        win_vs_rdd_match = (win_map == rdd_map)

        pandas_match = None
        mismatches = 0
        if pandas_sessions_df is not None:
            pdf = pandas_sessions_df.copy()
            pdf["doc_id"] = pdf["doc_id"].fillna("")
            pdf["ts_str"] = pdf["ts"].astype(str)
            pd_map = {
                (row.user_id, row.ts_str, row.query, int(row.position), row.doc_id): row.session_id
                for row in pdf[["user_id", "ts_str", "query", "position", "doc_id", "session_id"]].itertuples(index=False)
            }
            mismatches = sum(1 for k, v in pd_map.items() if win_map.get(k) != v)
            pandas_match = (mismatches == 0) and (len(pd_map) == len(win_map))

        # Full Spark DataFrame pipeline for Catalyst explain + PyTorch features.
        _, joined_spark_df = build_feature_dataframe(
            spark, logs_csv_path, doc_catalog_path, query_meta_path, gap_seconds=gap_seconds
        )
        plan_file = capture_catalyst_explain(joined_spark_df, catalyst_out_path)
        features_pdf = joined_spark_df.toPandas()

        print(
            f"[Unit V - Spark] Window={win_time_s:.2f}s, RDD(custom partitioner)={rdd_time_s:.2f}s, "
            f"Window==RDD: {win_vs_rdd_match}, Spark==Pandas: {pandas_match} (mismatches={mismatches}). "
            f"Catalyst plan saved to {plan_file}"
        )
        return {
            "features_df": features_pdf,
            "window_time_s": win_time_s,
            "rdd_time_s": rdd_time_s,
            "win_vs_rdd_match": win_vs_rdd_match,
            "pandas_match": pandas_match,
            "mismatches": mismatches,
            "catalyst_plan_path": plan_file,
        }
    finally:
        spark.stop()
