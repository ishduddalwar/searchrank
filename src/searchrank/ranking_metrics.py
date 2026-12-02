"""Unit III: Advanced NumPy (strides, broadcasting, ufunc methods) and Numba @vectorize/@guvectorize."""

import time
import numpy as np
from numpy.lib.stride_tricks import as_strided
from numba import guvectorize, vectorize


@vectorize(["float64(float64)"], nopython=True)
def relevance_gain_ufunc(rel):
    """Numba @vectorize ufunc computing exponential DCG gain 2^rel - 1."""
    return (2.0 ** rel) - 1.0


@guvectorize(
    ["void(float64[:], float64[:], int64, float64[:])"],
    "(n),(n),()->()",
    nopython=True,
)
def dcg_at_k_guvectorize(rel_row, discount_row, k, out):
    """Numba @guvectorize kernel computing DCG@K over a padded session row."""
    limit = k if k < rel_row.shape[0] else rel_row.shape[0]
    acc = 0.0
    for i in range(limit):
        # Negative relevance marks right-padding in variable-length session rows.
        if rel_row[i] >= 0.0:
            acc += ((2.0 ** rel_row[i]) - 1.0) * discount_row[i]
    out[0] = acc


def pack_sessions_flat(df, group_col="session_id", rel_col="true_relevance"):
    """Pack variable-length session groups into flat arrays with start offsets."""
    ranked = df[df["position"] > 0].copy()
    if group_col in ranked.columns:
        ranked = ranked.sort_values([group_col, "ts", "position"], kind="mergesort")

    group_sizes = ranked.groupby(group_col, sort=False).size()
    lengths = group_sizes.to_numpy(dtype=np.int64)
    offsets = np.zeros(len(lengths), dtype=np.int64)
    if len(lengths) > 1:
        offsets[1:] = np.cumsum(lengths[:-1])

    relevances = ranked[rel_col].fillna(0.0).to_numpy(dtype=np.float64)
    positions = ranked["position"].to_numpy(dtype=np.int64)
    session_ids = group_sizes.index.to_numpy()
    return {
        "relevances": relevances,
        "positions": positions,
        "offsets": offsets,
        "lengths": lengths,
        "session_ids": session_ids,
    }


def _local_ranks_from_offsets(offsets, lengths, total_len):
    """Compute 0-based position indices inside each variable-length segment."""
    group_idx = np.repeat(np.arange(len(offsets), dtype=np.int64), lengths)
    global_idx = np.arange(total_len, dtype=np.int64)
    return global_idx - offsets[group_idx]


def compute_dcg_reduceat(relevances, offsets, lengths, k=10):
    """Compute per-session DCG@K using np.take, broadcasting, and np.add.reduceat."""
    if len(offsets) == 0:
        return np.array([], dtype=np.float64)

    max_len = int(np.max(lengths))
    discount_table = 1.0 / np.log2(np.arange(max_len + 1, dtype=np.float64) + 2.0)

    local_ranks = _local_ranks_from_offsets(offsets, lengths, len(relevances))
    discounts = np.take(discount_table, local_ranks)
    gains = np.power(2.0, relevances) - 1.0
    in_top_k = (local_ranks < k).astype(np.float64)

    weighted = gains * discounts * in_top_k
    return np.add.reduceat(weighted, offsets)


def compute_ndcg_sessions(relevances, offsets, lengths, k=10):
    """Compute DCG@K, IDCG@K, and NDCG@K across variable-length sessions."""
    dcg = compute_dcg_reduceat(relevances, offsets, lengths, k=k)

    ideal_rel = np.empty_like(relevances)
    for idx in range(len(offsets)):
        start = offsets[idx]
        end = start + lengths[idx]
        ideal_rel[start:end] = np.sort(relevances[start:end])[::-1]

    idcg = compute_dcg_reduceat(ideal_rel, offsets, lengths, k=k)
    ndcg = np.where(idcg > 0.0, dcg / idcg, 0.0)
    return {"dcg": dcg, "idcg": idcg, "ndcg": ndcg}


def compute_dcg_guvectorize_padded(relevances, offsets, lengths, k=10):
    """Pad variable-length sessions and compute DCG@K via Numba @guvectorize."""
    n_sessions = len(offsets)
    if n_sessions == 0:
        return np.array([], dtype=np.float64)

    max_len = int(np.max(lengths))
    padded = np.full((n_sessions, max_len), -1.0, dtype=np.float64)
    for i in range(n_sessions):
        s = offsets[i]
        l = lengths[i]
        padded[i, :l] = relevances[s : s + l]

    discount_row = 1.0 / np.log2(np.arange(max_len, dtype=np.float64) + 2.0)
    discounts_2d = np.broadcast_to(discount_row, (n_sessions, max_len)).copy()
    return dcg_at_k_guvectorize(padded, discounts_2d, np.int64(k))


def compute_pairwise_ndcg_delta(rel_session, k=10):
    """Compute signed delta-NDCG matrix for swapping any pair (i, j) by broadcasting."""
    rel = np.asarray(rel_session, dtype=np.float64)
    n = len(rel)
    if n == 0:
        return np.empty((0, 0), dtype=np.float64)

    ranks = np.arange(n, dtype=np.int64)
    discounts = np.where(ranks < k, 1.0 / np.log2(ranks + 2.0), 0.0)
    gains = np.power(2.0, rel) - 1.0

    ideal_gains = np.power(2.0, np.sort(rel)[::-1]) - 1.0
    idcg = float(np.sum(ideal_gains * discounts))
    if idcg <= 0.0:
        return np.zeros((n, n), dtype=np.float64)

    # Broadcasting: (g_i - g_j) * (d_j - d_i) / idcg
    gain_diff = gains[:, None] - gains[None, :]
    disc_diff = discounts[None, :] - discounts[:, None]
    return (gain_diff * disc_diff) / idcg


def strided_rolling_window(arr, window_size):
    """Create a zero-copy 2D sliding window view using np.lib.stride_tricks.as_strided."""
    a = np.ascontiguousarray(arr, dtype=np.float64)
    if window_size <= 0 or window_size > len(a):
        raise ValueError("window_size must be between 1 and len(arr)")
    n_windows = len(a) - window_size + 1
    stride = a.strides[0]
    return as_strided(a, shape=(n_windows, window_size), strides=(stride, stride))


def cumulative_gain_accumulate(relevances):
    """Compute cumulative gain CG@1..N using np.add.accumulate."""
    gains = relevance_gain_ufunc(np.asarray(relevances, dtype=np.float64))
    return np.add.accumulate(gains)


def pairwise_position_diffs(positions):
    """Compute pairwise rank difference matrix (p_i - p_j) via np.subtract.outer."""
    pos = np.asarray(positions, dtype=np.int64)
    return np.subtract.outer(pos, pos)


def benchmark_c_vs_f_order(n_rows=3000, n_cols=800, repeats=15):
    """Time row-sum vs column-sum on C-contiguous and F-contiguous 2D arrays."""
    rng = np.random.default_rng(42)
    base = rng.random((n_rows, n_cols), dtype=np.float64)
    arr_c = np.ascontiguousarray(base)
    arr_f = np.asfortranarray(base)

    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = arr_c.sum(axis=1)
    c_row_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = arr_f.sum(axis=1)
    f_row_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = arr_c.sum(axis=0)
    c_col_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = arr_f.sum(axis=0)
    f_col_s = time.perf_counter() - t0

    return {
        "c_row_sum_s": c_row_s,
        "f_row_sum_s": f_row_s,
        "c_col_sum_s": c_col_s,
        "f_col_sum_s": f_col_s,
    }


def run_unit3(df, k=10):
    """Run Unit III ranking metrics, Numba guvectorize check, strides, and layout timing."""
    packed = pack_sessions_flat(df, group_col="session_id", rel_col="true_relevance")
    res_np = compute_ndcg_sessions(packed["relevances"], packed["offsets"], packed["lengths"], k=k)
    dcg_nb = compute_dcg_guvectorize_padded(packed["relevances"], packed["offsets"], packed["lengths"], k=k)
    max_diff = float(np.max(np.abs(res_np["dcg"] - dcg_nb)))

    first_len = int(packed["lengths"][0])
    first_rel = packed["relevances"][packed["offsets"][0] : packed["offsets"][0] + first_len]
    delta_mat = compute_pairwise_ndcg_delta(first_rel, k=k)
    cg = cumulative_gain_accumulate(first_rel)
    pos_diffs = pairwise_position_diffs(np.arange(1, min(first_len, 10) + 1))

    win_view = strided_rolling_window(res_np["ndcg"], min(5, len(res_np["ndcg"])))
    shares_mem = bool(np.shares_memory(res_np["ndcg"], win_view))
    layout_timing = benchmark_c_vs_f_order(n_rows=1500, n_cols=500, repeats=10)

    print(
        f"[Unit III] Sessions={len(packed['offsets'])}, Mean NDCG@{k}={res_np['ndcg'].mean():.4f}, "
        f"NumPy vs @guvectorize max diff={max_diff:.2e}, strided shares_memory={shares_mem}"
    )
    return {
        "packed": packed,
        "ndcg": res_np["ndcg"],
        "dcg_np": res_np["dcg"],
        "idcg_np": res_np["idcg"],
        "dcg_numba": dcg_nb,
        "pairwise_delta_sample": delta_mat,
        "cumulative_gain_sample": cg,
        "pairwise_pos_diffs_sample": pos_diffs,
        "rolling_ndcg_view": win_view,
        "layout_timing": layout_timing,
    }
