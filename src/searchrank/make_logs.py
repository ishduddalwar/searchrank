"""Generate synthetic e-commerce search impression logs and catalog metadata."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


CATEGORIES = ["electronics", "apparel", "home", "books", "sports"]

QUERY_BANK = [
    ("wireless headphones", "electronics"),
    ("bluetooth speaker", "electronics"),
    ("usb c charger", "electronics"),
    ("mechanical keyboard", "electronics"),
    ("gaming mouse", "electronics"),
    ("laptop stand", "electronics"),
    ("noise cancelling earbuds", "electronics"),
    ("4k monitor cable", "electronics"),
    ("portable ssd drive", "electronics"),
    ("webcam 1080p", "electronics"),
    ("running shoes", "apparel"),
    ("cotton hoodie", "apparel"),
    ("denim jacket", "apparel"),
    ("winter wool socks", "apparel"),
    ("casual sneakers", "apparel"),
    ("rain windbreaker", "apparel"),
    ("linen button shirt", "apparel"),
    ("hiking boots waterproof", "apparel"),
    ("yoga leggings", "apparel"),
    ("leather belt", "apparel"),
    ("coffee maker", "home"),
    ("ceramic mug set", "home"),
    ("desk lamp led", "home"),
    ("memory foam pillow", "home"),
    ("air fryer basket", "home"),
    ("stainless water bottle", "home"),
    ("nonstick frying pan", "home"),
    ("cotton bed sheets", "home"),
    ("storage organizer bin", "home"),
    ("shower curtain liner", "home"),
    ("python data science book", "books"),
    ("machine learning handbook", "books"),
    ("algorithms textbook", "books"),
    ("sci fi paperback", "books"),
    ("linear algebra guide", "books"),
    ("clean code book", "books"),
    ("statistics workbook", "books"),
    ("world history atlas", "books"),
    ("cooking basics book", "books"),
    ("mystery novel hardcover", "books"),
    ("yoga mat non slip", "sports"),
    ("resistance bands set", "sports"),
    ("adjustable dumbbells", "sports"),
    ("cycling helmet", "sports"),
    ("jump rope speed", "sports"),
    ("tennis balls pack", "sports"),
    ("camping sleeping bag", "sports"),
    ("insulated flask", "sports"),
    ("foam roller", "sports"),
    ("soccer ball size 5", "sports"),
]

ZERO_RESULT_QUERIES = [
    ("quantum toaster", "home"),
    ("vintage cassette adapter", "electronics"),
    ("neon tuxedo cape", "apparel"),
    ("mars hiking map", "books"),
    ("titanium cricket bat", "sports"),
]


def true_examination(position):
    """True position examination probability P(examine | position) for 1-based rank."""
    pos = np.asarray(position, dtype=np.float64)
    out = np.zeros_like(pos, dtype=np.float64)
    valid = pos >= 1
    out[valid] = 0.92 * np.power(pos[valid], -0.62)
    return out


def build_catalog(rng, docs_per_query=20):
    """Build synthetic document catalog and query metadata tables."""
    query_rows = []
    doc_rows = []
    doc_counter = 1

    for q_idx, (q_text, cat) in enumerate(QUERY_BANK):
        query_rows.append({
            "query": q_text,
            "query_id": f"q_{q_idx + 1:03d}",
            "category": cat,
            "query_intent": "navigational" if len(q_text.split()) <= 2 else "exploratory",
            "is_zero_pool": 0,
        })
        for d_i in range(docs_per_query):
            doc_id = f"d_{doc_counter:05d}"
            doc_counter += 1
            bm25 = float(np.clip(rng.normal(0.55, 0.22), 0.05, 0.99))
            popularity = float(np.clip(rng.beta(2.0, 2.5), 0.02, 0.99))
            rating = float(np.clip(rng.normal(3.9, 0.65), 1.5, 5.0))
            price_fit = float(np.clip(rng.beta(2.2, 2.0), 0.05, 0.99))
            freshness = float(np.clip(rng.uniform(0.1, 1.0), 0.1, 1.0))

            # True relevance depends strongly on bm25, popularity, rating, and price_fit.
            raw_rel = (
                0.35 * bm25
                + 0.28 * popularity
                + 0.22 * ((rating - 1.0) / 4.0)
                + 0.15 * price_fit
            )
            # Add a slight query-doc interaction and keep in [0.08, 0.95].
            true_rel = float(np.clip(0.08 + 0.87 * raw_rel, 0.08, 0.95))
            # Default ranker only sees noisy bm25 + freshness, so it is suboptimal.
            default_score = float(0.75 * bm25 + 0.25 * freshness + rng.normal(0.0, 0.18))

            doc_rows.append({
                "doc_id": doc_id,
                "query_id": f"q_{q_idx + 1:03d}",
                "query": q_text,
                "category": cat,
                "bm25_score": round(bm25, 4),
                "popularity": round(popularity, 4),
                "rating": round(rating, 2),
                "price_fit": round(price_fit, 4),
                "freshness": round(freshness, 4),
                "default_score": round(default_score, 4),
                "true_relevance": round(true_rel, 4),
            })

    for z_idx, (q_text, cat) in enumerate(ZERO_RESULT_QUERIES):
        query_rows.append({
            "query": q_text,
            "query_id": f"qz_{z_idx + 1:02d}",
            "category": cat,
            "query_intent": "tail",
            "is_zero_pool": 1,
        })

    queries_df = pd.DataFrame(query_rows)
    docs_df = pd.DataFrame(doc_rows)
    return queries_df, docs_df


def _make_malformed_line(rng, line_type):
    """Return a deliberately corrupted log line."""
    if line_type == 0:
        return '{"user_id": "u_bad", "ts": "2026-01-01T00:00:00", "query": "broken'
    if line_type == 1:
        return json.dumps({"user_id": "u_bad", "query": "missing ts", "position": 1})
    if line_type == 2:
        return json.dumps({
            "user_id": "u_bad",
            "ts": "2026-01-02T10:00:00",
            "query": "headphones",
            "query_len": 1,
            "n_results": 10,
            "position": -3,
            "doc_id": "d_00001",
            "clicked": 0,
            "add_to_cart": 0,
        })
    return json.dumps({
        "user_id": "u_bad",
        "ts": "not-a-timestamp",
        "query": "shoes",
        "query_len": 1,
        "n_results": 10,
        "position": 1,
        "doc_id": "d_00002",
        "clicked": "yes",
        "add_to_cart": 0,
    })


def generate_logs(
    output_dir="data",
    n_impressions=200000,
    malformed_rate=0.005,
    seed=42,
):
    """Generate JSON-lines search log file plus doc_catalog.csv and query_metadata.csv."""
    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    queries_df, docs_df = build_catalog(rng, docs_per_query=20)
    queries_df.to_csv(out_path / "query_metadata.csv", index=False)
    docs_df.to_csv(out_path / "doc_catalog.csv", index=False)

    # Pre-index candidate docs per query for fast sampling.
    normal_queries = queries_df[queries_df["is_zero_pool"] == 0]["query"].tolist()
    zero_queries = queries_df[queries_df["is_zero_pool"] == 1]["query"].tolist()

    docs_by_query = {}
    for q_text, grp in docs_df.groupby("query"):
        docs_by_query[q_text] = {
            "doc_id": grp["doc_id"].to_numpy(),
            "true_rel": grp["true_relevance"].to_numpy(),
            "default_score": grp["default_score"].to_numpy(),
        }

    n_users = 600
    base_ts = pd.Timestamp("2026-01-01 08:00:00")
    user_clocks = {
        f"u_{i + 1:04d}": base_ts + pd.Timedelta(seconds=int(rng.integers(0, 86400 * 3)))
        for i in range(n_users)
    }
    user_ids = list(user_clocks.keys())

    # Precompute examination curve for positions 1..10.
    exam_probs = true_examination(np.arange(1, 11))

    log_file = out_path / "search_logs.jsonl"
    written = 0
    valid_written = 0
    malformed_written = 0
    zero_written = 0
    day_span_sec = 14 * 86400

    with open(log_file, "w", encoding="utf-8") as f:
        while valid_written < n_impressions:
            uid = user_ids[int(rng.integers(0, n_users))]
            # Keep user clock within 14 days, advancing by either short (in-session) or long (new-session) gap.
            if rng.random() < 0.65:
                gap_sec = int(rng.integers(60, 1200))  # 1 to 20 min (same session)
            else:
                gap_sec = int(rng.integers(2400, 28800))  # 40 min to 8 hours (new session)
            ts = user_clocks[uid] + pd.Timedelta(seconds=gap_sec)
            if (ts - base_ts).total_seconds() > day_span_sec:
                ts = base_ts + pd.Timedelta(seconds=int(rng.integers(0, day_span_sec // 2)))
            user_clocks[uid] = ts
            ts_str = ts.strftime("%Y-%m-%dT%H:%M:%S")

            # Slightly increase zero-result rate in later days so the time-series chart shows variation.
            day_idx = (ts - base_ts).days
            zero_prob = 0.03 + 0.004 * min(day_idx, 14)

            if rng.random() < zero_prob:
                q_text = zero_queries[int(rng.integers(0, len(zero_queries)))]
                rec = {
                    "user_id": uid,
                    "ts": ts_str,
                    "query": q_text,
                    "query_len": len(q_text.split()),
                    "n_results": 0,
                    "position": 0,
                    "doc_id": "",
                    "clicked": 0,
                    "add_to_cart": 0,
                }
                f.write(json.dumps(rec) + "\n")
                written += 1
                valid_written += 1
                zero_written += 1
            else:
                q_text = normal_queries[int(rng.integers(0, len(normal_queries)))]
                pool = docs_by_query[q_text]
                # Sample 10 candidate docs and rank by noisy default_score + small jitter.
                chosen_idx = rng.choice(len(pool["doc_id"]), size=10, replace=False)
                scores = pool["default_score"][chosen_idx] + rng.normal(0.0, 0.08, size=10)
                order = np.argsort(-scores)
                ranked_idx = chosen_idx[order]
                n_results = int(rng.integers(15, 250))

                # Longer queries have slightly lower click propensity overall.
                q_len = len(q_text.split())
                q_len_factor = 1.0 - 0.05 * max(0, q_len - 2)

                for pos_0, doc_idx in enumerate(ranked_idx):
                    if valid_written >= n_impressions:
                        break
                    pos = pos_0 + 1
                    p_click = float(np.clip(exam_probs[pos_0] * pool["true_rel"][doc_idx] * q_len_factor, 0.001, 0.99))
                    clicked = int(rng.random() < p_click)
                    if clicked:
                        p_atc = float(np.clip(0.12 + 0.38 * pool["true_rel"][doc_idx], 0.05, 0.65))
                        atc = int(rng.random() < p_atc)
                    else:
                        atc = 0

                    rec = {
                        "user_id": uid,
                        "ts": ts_str,
                        "query": q_text,
                        "query_len": q_len,
                        "n_results": n_results,
                        "position": pos,
                        "doc_id": str(pool["doc_id"][doc_idx]),
                        "clicked": clicked,
                        "add_to_cart": atc,
                    }
                    f.write(json.dumps(rec) + "\n")
                    written += 1
                    valid_written += 1

                    if rng.random() < malformed_rate:
                        bad_line = _make_malformed_line(rng, int(rng.integers(0, 4)))
                        f.write(bad_line + "\n")
                        written += 1
                        malformed_written += 1

    print(
        f"Generated {written} total lines ({valid_written} valid impressions, "
        f"{zero_written} zero-result rows, {malformed_written} malformed lines) in {log_file}"
    )
    return {
        "log_file": str(log_file),
        "valid_impressions": valid_written,
        "zero_result_rows": zero_written,
        "malformed_lines": malformed_written,
        "total_lines": written,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic search logs.")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--n-impressions", type=int, default=200000)
    parser.add_argument("--malformed-rate", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_logs(
        output_dir=args.output_dir,
        n_impressions=args.n_impressions,
        malformed_rate=args.malformed_rate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
