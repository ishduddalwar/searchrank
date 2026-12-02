"""Unit III tests: strided views, ufunc methods, broadcasting, pairwise NDCG, and Numba @guvectorize."""

import numpy as np
import pandas as pd

from searchrank.ranking_metrics import (
    benchmark_c_vs_f_order,
    compute_dcg_guvectorize_padded,
    compute_ndcg_sessions,
    compute_pairwise_ndcg_delta,
    cumulative_gain_accumulate,
    pack_sessions_flat,
    pairwise_position_diffs,
    relevance_gain_ufunc,
    strided_rolling_window,
)


def test_dcg_reduceat_matches_guvectorize():
    df = pd.DataFrame([
        {"session_id": "s1", "ts": 1, "position": 1, "true_relevance": 0.9},
        {"session_id": "s1", "ts": 1, "position": 2, "true_relevance": 0.2},
        {"session_id": "s1", "ts": 1, "position": 3, "true_relevance": 0.5},
        {"session_id": "s2", "ts": 2, "position": 1, "true_relevance": 0.4},
        {"session_id": "s2", "ts": 2, "position": 2, "true_relevance": 0.8},
    ])
    packed = pack_sessions_flat(df)
    res = compute_ndcg_sessions(packed["relevances"], packed["offsets"], packed["lengths"], k=3)
    dcg_nb = compute_dcg_guvectorize_padded(packed["relevances"], packed["offsets"], packed["lengths"], k=3)

    assert np.allclose(res["dcg"], dcg_nb, atol=1e-10)
    assert 0.0 < res["ndcg"][1] < 1.0


def test_pairwise_ndcg_and_ufuncs():
    rels = np.array([0.2, 0.9, 0.5])
    delta = compute_pairwise_ndcg_delta(rels, k=3)
    # Swapping lower-rel item at rank 0 with higher-rel item at rank 1 improves NDCG (> 0).
    assert delta[0, 1] > 0
    assert np.allclose(delta, delta.T)
    assert np.allclose(np.diag(delta), 0.0)

    gains = relevance_gain_ufunc(rels)
    assert np.allclose(gains, (2.0 ** rels) - 1.0)
    cg = cumulative_gain_accumulate(rels)
    assert np.allclose(cg, np.cumsum(gains))

    diffs = pairwise_position_diffs(np.array([1, 2, 3]))
    assert diffs.shape == (3, 3)
    assert diffs[0, 2] == -2


def test_zero_copy_strided_window_and_order_benchmark():
    arr = np.arange(10, dtype=np.float64)
    view = strided_rolling_window(arr, 4)
    assert view.shape == (7, 4)
    assert np.shares_memory(arr, view)
    assert np.allclose(view[2], [2.0, 3.0, 4.0, 5.0])

    timing = benchmark_c_vs_f_order(n_rows=200, n_cols=100, repeats=2)
    assert set(timing.keys()) == {"c_row_sum_s", "f_row_sum_s", "c_col_sum_s", "f_col_sum_s"}
