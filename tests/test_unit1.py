"""Unit I tests: OOP log parser, MalformedQueryLogError, Sessionizer, joins, and Pandas chains."""

import json
import pandas as pd
import pytest

from searchrank.parser import (
    JsonLinesParser,
    LogParser,
    MalformedQueryLogError,
    Sessionizer,
    compute_position_metrics,
    compute_query_metrics,
    join_catalog_and_queries,
    reshape_category_position_ctr,
    write_clean_csv,
)


def _sample_record(**overrides):
    rec = {
        "user_id": "u_0001",
        "ts": "2026-01-01T10:00:00",
        "query": "running shoes",
        "query_len": 2,
        "n_results": 20,
        "position": 1,
        "doc_id": "d_00001",
        "clicked": 1,
        "add_to_cart": 0,
    }
    rec.update(overrides)
    return rec


def test_parser_strict_and_lenient(tmp_path):
    log_path = tmp_path / "sample.jsonl"
    lines = [
        json.dumps(_sample_record(position=1, clicked=1)),
        '{"user_id": "u_0001", "broken": ',
        json.dumps(_sample_record(position=-2)),
        json.dumps(_sample_record(position=2, clicked=0)),
    ]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    lenient = LogParser.from_format("jsonl", strict=False)
    assert isinstance(lenient, JsonLinesParser)
    df = lenient.parse_file(log_path)
    assert len(df) == 2
    assert lenient.bad_line_count == 2

    strict = LogParser.from_format("jsonl", strict=True)
    with pytest.raises(MalformedQueryLogError):
        strict.parse_file(log_path)


def test_sessionizer_30_min_gap():
    rows = [
        _sample_record(user_id="u1", ts="2026-01-01T10:00:00", position=1),
        _sample_record(user_id="u1", ts="2026-01-01T10:15:00", position=1),
        _sample_record(user_id="u1", ts="2026-01-01T10:50:00", position=1),
        _sample_record(user_id="u2", ts="2026-01-01T10:05:00", position=1),
    ]
    df = pd.DataFrame(rows)
    sess = Sessionizer(gap_seconds=1800).assign_sessions(df)
    u1_sids = sess.loc[sess["user_id"] == "u1", "session_id"].tolist()
    assert u1_sids[0] == u1_sids[1]
    assert u1_sids[2] != u1_sids[1]
    assert sess.loc[sess["user_id"] == "u2", "session_id"].nunique() == 1


def test_joins_reshape_metrics_and_csv(tmp_path):
    rows = [
        _sample_record(user_id="u1", ts="2026-01-01T10:00:00", position=1, doc_id="d1", clicked=1, add_to_cart=1),
        _sample_record(user_id="u1", ts="2026-01-01T10:00:00", position=2, doc_id="d2", clicked=0, add_to_cart=0),
        _sample_record(user_id="u2", ts="2026-01-01T10:05:00", query="quantum toaster", n_results=0, position=0, doc_id="", clicked=0, add_to_cart=0),
    ]
    df = Sessionizer().assign_sessions(pd.DataFrame(rows))
    doc_cat = pd.DataFrame([
        {"doc_id": "d1", "query": "running shoes", "bm25_score": 0.9, "popularity": 0.8, "rating": 4.5, "price_fit": 0.7, "freshness": 0.6, "default_score": 0.8, "true_relevance": 0.85},
        {"doc_id": "d2", "query": "running shoes", "bm25_score": 0.4, "popularity": 0.3, "rating": 3.5, "price_fit": 0.5, "freshness": 0.4, "default_score": 0.4, "true_relevance": 0.35},
    ])
    q_meta = pd.DataFrame([
        {"query": "running shoes", "query_id": "q_001", "category": "apparel", "query_intent": "navigational"},
        {"query": "quantum toaster", "query_id": "qz_01", "category": "home", "query_intent": "tail"},
    ])

    joined = join_catalog_and_queries(df, doc_cat, q_meta)
    assert "bm25_score" in joined.columns
    assert "category" in joined.columns

    pos_m = compute_position_metrics(joined)
    assert len(pos_m) == 2
    assert "bias_adjusted_ctr" in pos_m.columns

    q_m = compute_query_metrics(joined)
    assert q_m.loc[q_m["query"] == "quantum toaster", "zero_result_rate"].iloc[0] == 1.0

    wide, tidy = reshape_category_position_ctr(joined)
    assert "apparel" in wide.index
    assert {"category", "position", "ctr"}.issubset(tidy.columns)

    csv_path = write_clean_csv(joined, tmp_path / "clean.csv")
    reloaded = pd.read_csv(csv_path)
    assert len(reloaded) == 3
