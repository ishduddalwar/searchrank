"""Benchmark pure Python vs NumPy vs Numba for the DCG kernel and EM estimator."""

from pathlib import Path
import time
import numpy as np

from searchrank.make_logs import true_examination
from searchrank.ranking_metrics import dcg_at_k_guvectorize
from searchrank.storage import _em_step_parallel


def _dcg_pure_python(padded_rel, discount_row, k):
    out = []
    for row in padded_rel.tolist():
        acc = 0.0
        for i in range(min(k, len(row))):
            r = row[i]
            if r >= 0.0:
                acc += ((2.0 ** r) - 1.0) * discount_row[i]
        out.append(acc)
    return np.array(out, dtype=np.float64)


def _dcg_numpy(padded_rel, discount_row, k):
    sub = padded_rel[:, :k]
    valid = sub >= 0.0
    gains = np.where(valid, np.power(2.0, sub) - 1.0, 0.0)
    return np.sum(gains * discount_row[:k], axis=1)


def _em_pure_python(pair_list, pos_list, clk_list, n_pairs, max_pos=10, n_iter=8):
    e_prob = [0.9 - 0.65 * (i / max(max_pos - 1, 1)) for i in range(max_pos)]
    r_prob = [0.5] * n_pairs
    n = len(clk_list)
    for _ in range(n_iter):
        e_num = [0.0] * max_pos
        e_den = [0.0] * max_pos
        r_num = [0.0] * n_pairs
        r_den = [0.0] * n_pairs
        for idx in range(n):
            p = pos_list[idx]
            i = pair_list[idx]
            y = clk_list[idx]
            ep = e_prob[p]
            ri = r_prob[i]
            pc = min(max(ep * ri, 1e-9), 1.0 - 1e-9)
            if y == 1:
                ge = 1.0
                gr = 1.0
            else:
                denom = 1.0 - pc
                ge = (ep * (1.0 - ri)) / denom
                gr = ((1.0 - ep) * ri) / denom
            e_num[p] += ge
            e_den[p] += 1.0
            r_num[i] += gr
            r_den[i] += 1.0
        for p in range(max_pos):
            if e_den[p] > 0:
                e_prob[p] = min(max(e_num[p] / e_den[p], 1e-4), 0.999)
        for i in range(n_pairs):
            if r_den[i] > 0:
                r_prob[i] = min(max(r_num[i] / r_den[i], 1e-4), 0.999)
    return np.array(e_prob)


def _em_numpy(pair_idx, pos_0, clicked, n_pairs, max_pos=10, n_iter=8):
    e_prob = np.linspace(0.9, 0.25, max_pos, dtype=np.float64)
    r_prob = np.full(n_pairs, 0.5, dtype=np.float64)
    ones = np.ones(len(clicked), dtype=np.float64)
    e_den = np.bincount(pos_0, minlength=max_pos).astype(np.float64)
    r_den = np.bincount(pair_idx, minlength=n_pairs).astype(np.float64)
    for _ in range(n_iter):
        ep = e_prob[pos_0]
        ri = r_prob[pair_idx]
        pc = np.clip(ep * ri, 1e-9, 1.0 - 1e-9)
        denom = 1.0 - pc
        gamma_e = np.where(clicked == 1, 1.0, (ep * (1.0 - ri)) / denom)
        gamma_r = np.where(clicked == 1, 1.0, ((1.0 - ep) * ri) / denom)
        e_num = np.bincount(pos_0, weights=gamma_e, minlength=max_pos)
        r_num = np.bincount(pair_idx, weights=gamma_r, minlength=n_pairs)
        e_next = np.divide(e_num, e_den, out=e_prob.copy(), where=e_den > 0)
        r_next = np.divide(r_num, r_den, out=r_prob.copy(), where=r_den > 0)
        e_prob = np.clip(e_next, 1e-4, 0.999)
        r_prob = np.clip(r_next, 1e-4, 0.999)
    return e_prob


def _em_numba(pair_idx, pos_0, clicked, n_pairs, max_pos=10, n_iter=8):
    e_prob = np.linspace(0.9, 0.25, max_pos, dtype=np.float64)
    r_prob = np.full(n_pairs, 0.5, dtype=np.float64)
    for _ in range(n_iter):
        e_num, e_den, r_num, r_den, _ = _em_step_parallel(pair_idx, pos_0, clicked, e_prob, r_prob)
        e_next = np.divide(e_num, e_den, out=e_prob.copy(), where=e_den > 0)
        r_next = np.divide(r_num, r_den, out=r_prob.copy(), where=r_den > 0)
        e_prob = np.clip(e_next, 1e-4, 0.999)
        r_prob = np.clip(r_next, 1e-4, 0.999)
    return e_prob


def run_benchmarks(output_path="results/benchmark.txt"):
    rng = np.random.default_rng(42)

    # 1. DCG@10 benchmark across 10,000 padded sessions of width 15.
    n_sess, max_len, k = 10_000, 15, 10
    padded = rng.uniform(0.0, 1.0, size=(n_sess, max_len))
    discount_row = 1.0 / np.log2(np.arange(max_len, dtype=np.float64) + 2.0)
    discounts_2d = np.broadcast_to(discount_row, (n_sess, max_len)).copy()

    # Warm up Numba @guvectorize
    _ = dcg_at_k_guvectorize(padded[:10], discounts_2d[:10], np.int64(k))

    t0 = time.perf_counter()
    res_py = _dcg_pure_python(padded, discount_row, k)
    t_dcg_py = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_np = _dcg_numpy(padded, discount_row, k)
    t_dcg_np = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_nb = dcg_at_k_guvectorize(padded, discounts_2d, np.int64(k))
    t_dcg_nb = time.perf_counter() - t0

    assert np.allclose(res_py, res_np, atol=1e-9)
    assert np.allclose(res_np, res_nb, atol=1e-9)

    # 2. EM estimator benchmark across 500,000 impressions, 8 iterations.
    n_obs, n_pairs, max_pos, n_iter = 500_000, 500, 10, 8
    pair_idx = rng.integers(0, n_pairs, size=n_obs, dtype=np.int64)
    pos_0 = rng.integers(0, max_pos, size=n_obs, dtype=np.int64)
    exam_t = true_examination(pos_0 + 1)
    rel_t = rng.uniform(0.2, 0.9, size=n_pairs)
    clicked = (rng.random(n_obs) < (exam_t * rel_t[pair_idx])).astype(np.int8)

    pair_list = pair_idx.tolist()
    pos_list = pos_0.tolist()
    clk_list = clicked.tolist()

    # Warm up Numba @njit(parallel=True)
    _ = _em_numba(pair_idx[:1000], pos_0[:1000], clicked[:1000], n_pairs, max_pos, 1)

    t0 = time.perf_counter()
    e_py = _em_pure_python(pair_list, pos_list, clk_list, n_pairs, max_pos, n_iter)
    t_em_py = time.perf_counter() - t0

    t0 = time.perf_counter()
    e_np = _em_numpy(pair_idx, pos_0, clicked, n_pairs, max_pos, n_iter)
    t_em_np = time.perf_counter() - t0

    t0 = time.perf_counter()
    e_nb = _em_numba(pair_idx, pos_0, clicked, n_pairs, max_pos, n_iter)
    t_em_nb = time.perf_counter() - t0

    assert np.allclose(e_py, e_np, atol=1e-6)
    assert np.allclose(e_np, e_nb, atol=1e-6)

    lines = [
        "Benchmark Results (Pure Python vs NumPy vs Numba)",
        "=" * 64,
        f"{'Task':<26} {'Python (s)':>11} {'NumPy (s)':>11} {'Numba (s)':>11} {'Speedup':>10}",
        "-" * 64,
        f"{'DCG@10 (10k sessions)':<26} {t_dcg_py:>11.4f} {t_dcg_np:>11.4f} {t_dcg_nb:>11.4f} {t_dcg_py / max(t_dcg_nb, 1e-9):>9.1f}x",
        f"{'EM Estimator (500k x 8)':<26} {t_em_py:>11.4f} {t_em_np:>11.4f} {t_em_nb:>11.4f} {t_em_py / max(t_em_nb, 1e-9):>9.1f}x",
        "=" * 64,
    ]
    report = "\n".join(lines) + "\n"
    print(report)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    run_benchmarks()
