"""Unit I: OOP search-log parser, sessionizer, joins, reshaping, and Pandas metrics."""

from abc import ABC, abstractmethod
import json
from pathlib import Path
import numpy as np
import pandas as pd


REQUIRED_FIELDS = (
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


class MalformedQueryLogError(Exception):
    """Raised when a search log line cannot be parsed or fails validation."""

    def __init__(self, line_number, message, raw_line=""):
        self.line_number = line_number
        self.raw_line = raw_line
        super().__init__(f"Line {line_number}: {message}")


class LogParser(ABC):
    """Abstract base class for search log parsers."""

    def __init__(self, strict=False):
        self.strict = strict
        self.bad_line_count = 0
        self.total_lines = 0
        self.errors = []

    @abstractmethod
    def parse_line(self, raw_line, line_number):
        """Parse and validate a single raw log line into a dict."""

    def parse_file(self, path):
        """Read a log file line by line and return a cleaned DataFrame."""
        self.bad_line_count = 0
        self.total_lines = 0
        self.errors = []
        records = []

        with open(path, "r", encoding="utf-8") as f:
            for line_num, raw_line in enumerate(f, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                self.total_lines += 1
                try:
                    rec = self.parse_line(stripped, line_num)
                    records.append(rec)
                except MalformedQueryLogError as exc:
                    self.bad_line_count += 1
                    self.errors.append(str(exc))
                    if self.strict:
                        raise

        df = pd.DataFrame(records)
        if not df.empty:
            df["ts"] = pd.to_datetime(df["ts"])
        return df

    @classmethod
    def from_format(cls, fmt="jsonl", strict=False):
        """Factory method returning a concrete parser for the requested format."""
        fmt_lower = fmt.lower()
        if fmt_lower in ("jsonl", "jsonlines", "json"):
            return JsonLinesParser(strict=strict)
        raise ValueError(f"Unsupported log format: {fmt}")


class JsonLinesParser(LogParser):
    """Concrete parser for JSON-lines search impression logs."""

    def parse_line(self, raw_line, line_number):
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise MalformedQueryLogError(line_number, f"Invalid JSON ({exc.msg})", raw_line) from exc

        if not isinstance(obj, dict):
            raise MalformedQueryLogError(line_number, "JSON record must be an object", raw_line)

        missing = [field for field in REQUIRED_FIELDS if field not in obj]
        if missing:
            raise MalformedQueryLogError(line_number, f"Missing fields: {missing}", raw_line)

        try:
            ts_val = pd.Timestamp(obj["ts"])
            if pd.isna(ts_val):
                raise ValueError("NaT timestamp")
            query_len = int(obj["query_len"])
            n_results = int(obj["n_results"])
            position = int(obj["position"])
            clicked = int(obj["clicked"])
            add_to_cart = int(obj["add_to_cart"])
        except (TypeError, ValueError) as exc:
            raise MalformedQueryLogError(line_number, f"Invalid field type ({exc})", raw_line) from exc

        if position < 0 or n_results < 0 or query_len <= 0:
            raise MalformedQueryLogError(line_number, "Negative rank/results or empty query_len", raw_line)
        if clicked not in (0, 1) or add_to_cart not in (0, 1):
            raise MalformedQueryLogError(line_number, "clicked and add_to_cart must be 0 or 1", raw_line)
        if not str(obj["user_id"]).strip() or not str(obj["query"]).strip():
            raise MalformedQueryLogError(line_number, "Empty user_id or query", raw_line)

        return {
            "user_id": str(obj["user_id"]),
            "ts": ts_val,
            "query": str(obj["query"]),
            "query_len": query_len,
            "n_results": n_results,
            "position": position,
            "doc_id": "" if obj["doc_id"] is None else str(obj["doc_id"]),
            "clicked": clicked,
            "add_to_cart": add_to_cart,
        }


class Sessionizer:
    """Split user search logs into sessions using an inactivity gap threshold."""

    def __init__(self, gap_seconds=1800):
        self.gap_seconds = gap_seconds

    def assign_sessions(self, df):
        """Sort impressions by user and timestamp and assign session_id strings."""
        if df.empty:
            out = df.copy()
            out["session_id"] = pd.Series(dtype="object")
            return out

        work = df.copy()
        work["ts"] = pd.to_datetime(work["ts"])
        work = work.sort_values(
            ["user_id", "ts", "query", "position", "doc_id"], kind="mergesort"
        ).reset_index(drop=True)

        prev_ts = work.groupby("user_id")["ts"].shift(1)
        gap = (work["ts"] - prev_ts).dt.total_seconds()
        new_session = (prev_ts.isna() | (gap > self.gap_seconds)).astype(int)
        session_num = new_session.groupby(work["user_id"]).cumsum()

        work["session_num"] = session_num
        work["session_id"] = work["user_id"] + "_s" + session_num.astype(str).str.zfill(4)
        return work


def join_catalog_and_queries(logs_df, doc_catalog_df, query_meta_df):
    """Left-join search logs with document catalog and query metadata."""
    merged = pd.merge(
        logs_df,
        query_meta_df[["query", "query_id", "category", "query_intent"]],
        on="query",
        how="left",
    )
    merged = pd.merge(
        merged,
        doc_catalog_df[
            [
                "doc_id",
                "query",
                "bm25_score",
                "popularity",
                "rating",
                "price_fit",
                "freshness",
                "default_score",
                "true_relevance",
            ]
        ],
        on=["doc_id", "query"],
        how="left",
    )
    return merged


def _flag_zero_and_clicks(df):
    """Helper for Pandas .pipe() to add indicator columns."""
    return df.assign(
        is_zero_result=(df["n_results"] == 0).astype(int),
        has_position=(df["position"] > 0).astype(int),
    )


def compute_position_metrics(df):
    """Compute raw CTR, baseline ratio, and position-bias-adjusted CTR per rank."""
    ranked = df[df["position"] > 0].copy()
    pos_stats = (
        ranked.assign(impression=1)
        .groupby("position", as_index=False)
        .agg(
            impressions=("impression", "sum"),
            clicks=("clicked", "sum"),
            add_to_carts=("add_to_cart", "sum"),
        )
        .assign(
            raw_ctr=lambda d: d["clicks"] / d["impressions"],
            atc_rate=lambda d: d["add_to_carts"] / d["impressions"],
        )
    )
    pos1_ctr = float(pos_stats.loc[pos_stats["position"] == 1, "raw_ctr"].iloc[0])
    pos_stats["baseline_factor"] = pos_stats["raw_ctr"] / pos1_ctr
    pos_stats["bias_adjusted_ctr"] = pos_stats["raw_ctr"] / pos_stats["baseline_factor"]
    return pos_stats


def compute_query_metrics(df):
    """Compute query-level CTR, bias-adjusted CTR, add-to-cart rate, and zero-result rate."""
    ranked = df[df["position"] > 0]
    pos_baseline = ranked.groupby("position")["clicked"].mean().rename("pos_baseline_ctr")

    enriched = (
        df.merge(pos_baseline, on="position", how="left")
        .assign(
            adj_click=lambda d: np.where(
                d["position"] > 0,
                d["clicked"] / d["pos_baseline_ctr"].clip(lower=1e-6),
                0.0,
            )
        )
        .pipe(_flag_zero_and_clicks)
    )

    summary = (
        enriched.groupby("query", as_index=False)
        .agg(
            impressions=("clicked", "count"),
            ranked_impressions=("has_position", "sum"),
            clicks=("clicked", "sum"),
            add_to_carts=("add_to_cart", "sum"),
            raw_ctr=("clicked", "mean"),
            bias_adjusted_ctr=("adj_click", "mean"),
            add_to_cart_rate=("add_to_cart", "mean"),
            zero_result_rate=("is_zero_result", "mean"),
        )
        .sort_values("impressions", ascending=False)
        .reset_index(drop=True)
    )
    return summary


def reshape_category_position_ctr(df):
    """Pivot category x position CTR table and melt back to tidy long form."""
    ranked = df[(df["position"] > 0) & df["category"].notna()]
    grouped = (
        ranked.groupby(["category", "position"], as_index=False)
        .agg(ctr=("clicked", "mean"))
    )
    wide = grouped.pivot(index="category", columns="position", values="ctr")
    tidy = wide.reset_index().melt(id_vars="category", var_name="position", value_name="ctr")
    return wide, tidy


def write_clean_csv(df, output_path):
    """Write cleaned and sessionized DataFrame to CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return str(out)


def run_unit1(data_dir="data", strict=False):
    """Run Unit I parsing, sessionization, relational join, and Pandas analytics."""
    data_path = Path(data_dir)
    parser = LogParser.from_format("jsonl", strict=strict)
    raw_df = parser.parse_file(data_path / "search_logs.jsonl")
    print(
        f"[Unit I] Parsed {len(raw_df)} valid rows, skipped {parser.bad_line_count} malformed lines "
        f"out of {parser.total_lines} lines."
    )

    sessionizer = Sessionizer(gap_seconds=1800)
    sess_df = sessionizer.assign_sessions(raw_df)

    doc_catalog = pd.read_csv(data_path / "doc_catalog.csv")
    query_meta = pd.read_csv(data_path / "query_metadata.csv")
    joined_df = join_catalog_and_queries(sess_df, doc_catalog, query_meta)

    clean_csv = write_clean_csv(joined_df, data_path / "cleaned_sessions.csv")
    pos_metrics = compute_position_metrics(joined_df)
    query_metrics = compute_query_metrics(joined_df)
    wide_ctr, tidy_ctr = reshape_category_position_ctr(joined_df)

    print(
        f"[Unit I] Assigned {joined_df['session_id'].nunique()} sessions. "
        f"Overall CTR={joined_df['clicked'].mean():.4f}, "
        f"Zero-result rate={(joined_df['n_results'] == 0).mean():.4f}. "
        f"Saved cleaned CSV to {clean_csv}"
    )
    return {
        "df": joined_df,
        "parser": parser,
        "pos_metrics": pos_metrics,
        "query_metrics": query_metrics,
        "wide_ctr": wide_ctr,
        "tidy_ctr": tidy_ctr,
    }
