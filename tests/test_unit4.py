"""Unit IV tests: structured memmap chunks, versioned HDF5 snapshots, parallel EM, and 2x3 dashboard."""

import h5py
import numpy as np
import pandas as pd

from searchrank.make_logs import true_examination
from searchrank.storage import (
    IMPRESSION_DTYPE,
    aggregate_memmap_chunks,
    encode_to_structured,
    fit_position_bias_em,
    plot_dashboard,
    save_hdf5_snapshot,
    write_memmap_chunks,
)


def test_memmap_and_hdf5(tmp_path):
    rows = []
    for p in range(1, 6):
        rows.append({
            "user_id": "u1",
            "ts": "2026-01-01T10:00:00",
            "query": "shoes",
            "doc_id": f"d{p}",
            "position": p,
            "clicked": 1 if p <= 2 else 0,
            "add_to_cart": 0,
        })
    df = pd.DataFrame(rows)
    arr, n_pairs = encode_to_structured(df)
    assert arr.dtype == IMPRESSION_DTYPE
    assert n_pairs == 5

    mm_path = tmp_path / "test.memmap"
    write_memmap_chunks(arr, mm_path, target_records=23, chunk_size=10)
    agg = aggregate_memmap_chunks(mm_path, target_records=23, max_pos=5, chunk_size=10)
    assert int(agg["impressions"].sum()) == 23

    h5_path = tmp_path / "snap.h5"
    save_hdf5_snapshot(h5_path, "v001", {"ctr": agg["ctr"]}, {"n_records": 23})
    save_hdf5_snapshot(h5_path, "v002", {"ctr": agg["ctr"] * 2}, {"n_records": 23})
    with h5py.File(h5_path, "r") as hf:
        assert "v001" in hf["snapshots"]
        assert "v002" in hf["snapshots"]
        assert hf["snapshots/v001"].attrs["n_records"] == 23


def test_parallel_em_recovers_decay():
    rng = np.random.default_rng(123)
    n_pairs = 80
    n_obs = 40000
    pair_idx = rng.integers(0, n_pairs, size=n_obs)
    positions = rng.integers(1, 11, size=n_obs)
    rel_true = rng.uniform(0.2, 0.9, size=n_pairs)
    exam_true = true_examination(positions)
    clicks = (rng.random(n_obs) < (exam_true * rel_true[pair_idx])).astype(np.int8)

    em_res = fit_position_bias_em(pair_idx, positions, clicks, n_pairs=n_pairs, max_pos=10, n_iter=20)
    assert em_res["norm_mae"] < 0.05
    # Log-likelihood should be non-decreasing across EM steps.
    assert em_res["log_likelihoods"][-1] >= em_res["log_likelihoods"][0]


def test_dashboard_creation(tmp_path):
    em_res = {
        "positions": np.arange(1, 11),
        "true_exam": true_examination(np.arange(1, 11)),
        "scaled_exam": true_examination(np.arange(1, 11)) * 0.98,
        "scaled_mae": 0.01,
        "log_likelihoods": np.linspace(-1000, -900, 10),
    }
    pos_metrics = pd.DataFrame({
        "position": np.arange(1, 11),
        "raw_ctr": np.linspace(0.35, 0.08, 10),
        "bias_adjusted_ctr": np.full(10, 0.34),
    })
    df = pd.DataFrame({
        "ts": pd.date_range("2026-01-01", periods=20, freq="D"),
        "n_results": [10 if i % 5 else 0 for i in range(20)],
    })
    ndcg_grp = pd.DataFrame({"category": ["books", "home"], "ndcg": [0.81, 0.78]})
    out_png = tmp_path / "dash.png"
    plot_dashboard(
        em_res,
        pos_metrics,
        df,
        ndcg_grp,
        ranker_comparison={"Default": 0.75, "ListNet": 0.91},
        output_path=out_png,
    )
    assert out_png.exists() and out_png.stat().st_size > 1000
