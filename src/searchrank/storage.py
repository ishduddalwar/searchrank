"""Unit IV: Structured memmap storage, versioned HDF5 snapshots, @njit(parallel=True) EM, and 2x3 dashboard."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from numba import njit, prange

from searchrank.make_logs import true_examination


IMPRESSION_DTYPE = np.dtype([
    ("user_idx", np.int32),
    ("query_idx", np.int32),
    ("doc_idx", np.int32),
    ("pair_idx", np.int32),
    ("position", np.int16),
    ("clicked", np.int8),
    ("add_to_cart", np.int8),
    ("ts_epoch", np.int64),
])


def encode_to_structured(df):
    """Encode ranked search impressions DataFrame into IMPRESSION_DTYPE structured array."""
    ranked = df[df["position"] > 0].copy()
    user_codes, _ = pd.factorize(ranked["user_id"], sort=True)
    query_codes, _ = pd.factorize(ranked["query"], sort=True)
    doc_codes, _ = pd.factorize(ranked["doc_id"], sort=True)
    pair_keys = ranked["query"].astype(str) + "||" + ranked["doc_id"].astype(str)
    pair_codes, pair_uniques = pd.factorize(pair_keys, sort=True)
    ts_epoch = (pd.to_datetime(ranked["ts"]).astype("int64") // 10**9).to_numpy(dtype=np.int64)

    arr = np.empty(len(ranked), dtype=IMPRESSION_DTYPE)
    arr["user_idx"] = user_codes.astype(np.int32)
    arr["query_idx"] = query_codes.astype(np.int32)
    arr["doc_idx"] = doc_codes.astype(np.int32)
    arr["pair_idx"] = pair_codes.astype(np.int32)
    arr["position"] = ranked["position"].to_numpy(dtype=np.int16)
    arr["clicked"] = ranked["clicked"].to_numpy(dtype=np.int8)
    arr["add_to_cart"] = ranked["add_to_cart"].to_numpy(dtype=np.int8)
    arr["ts_epoch"] = ts_epoch
    return arr, len(pair_uniques)


def write_memmap_chunks(base_records, memmap_path, target_records=3_000_000, chunk_size=500_000):
    """Write target_records to a disk-backed np.memmap structured array in chunks."""
    out_path = Path(memmap_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_base = len(base_records)
    if n_base == 0:
        raise ValueError("base_records must be non-empty")

    mm = np.memmap(out_path, dtype=IMPRESSION_DTYPE, mode="w+", shape=(target_records,))
    written = 0
    while written < target_records:
        count = min(chunk_size, target_records - written)
        start_mod = written % n_base
        # Tile base_records cleanly across chunk boundaries.
        repeats = (start_mod + count + n_base - 1) // n_base
        if repeats == 1 and start_mod + count <= n_base:
            mm[written : written + count] = base_records[start_mod : start_mod + count]
        else:
            idx = (np.arange(count, dtype=np.int64) + written) % n_base
            mm[written : written + count] = base_records[idx]
        written += count
    mm.flush()
    del mm
    return str(out_path)


def aggregate_memmap_chunks(memmap_path, target_records, max_pos=10, chunk_size=500_000):
    """Read a memmap structured array out-of-core in chunks to aggregate position CTR."""
    mm = np.memmap(memmap_path, dtype=IMPRESSION_DTYPE, mode="r", shape=(target_records,))
    impr_counts = np.zeros(max_pos, dtype=np.int64)
    click_counts = np.zeros(max_pos, dtype=np.int64)

    for start in range(0, target_records, chunk_size):
        end = min(start + chunk_size, target_records)
        chunk = mm[start:end]
        pos_0 = chunk["position"].astype(np.int64) - 1
        valid = (pos_0 >= 0) & (pos_0 < max_pos)
        pos_v = pos_0[valid]
        clk_v = chunk["clicked"][valid].astype(np.int64)
        impr_counts += np.bincount(pos_v, minlength=max_pos)
        click_counts += np.bincount(pos_v, weights=clk_v, minlength=max_pos).astype(np.int64)

    del mm
    ctr = np.where(impr_counts > 0, click_counts / impr_counts, 0.0)
    return {"impressions": impr_counts, "clicks": click_counts, "ctr": ctr}


@njit(parallel=True)
def _em_step_parallel(pair_idx, pos_0, clicked, e_prob, r_prob, n_chunks=16):
    """Run one parallel E-step + sufficient statistics accumulation via prange."""
    n = len(clicked)
    k = len(e_prob)
    m = len(r_prob)

    local_e_num = np.zeros((n_chunks, k), dtype=np.float64)
    local_e_den = np.zeros((n_chunks, k), dtype=np.float64)
    local_r_num = np.zeros((n_chunks, m), dtype=np.float64)
    local_r_den = np.zeros((n_chunks, m), dtype=np.float64)
    local_ll = np.zeros(n_chunks, dtype=np.float64)

    chunk_len = (n + n_chunks - 1) // n_chunks
    for c in prange(n_chunks):
        start = c * chunk_len
        end = start + chunk_len
        if end > n:
            end = n
        for idx in range(start, end):
            p = pos_0[idx]
            i = pair_idx[idx]
            y = clicked[idx]
            ep = e_prob[p]
            ri = r_prob[i]
            p_click = ep * ri
            if p_click < 1e-9:
                p_click = 1e-9
            elif p_click > 1.0 - 1e-9:
                p_click = 1.0 - 1e-9

            if y == 1:
                gamma_e = 1.0
                gamma_r = 1.0
                local_ll[c] += np.log(p_click)
            else:
                denom = 1.0 - p_click
                gamma_e = (ep * (1.0 - ri)) / denom
                gamma_r = ((1.0 - ep) * ri) / denom
                local_ll[c] += np.log(denom)

            local_e_num[c, p] += gamma_e
            local_e_den[c, p] += 1.0
            local_r_num[c, i] += gamma_r
            local_r_den[c, i] += 1.0

    e_num = np.zeros(k, dtype=np.float64)
    e_den = np.zeros(k, dtype=np.float64)
    r_num = np.zeros(m, dtype=np.float64)
    r_den = np.zeros(m, dtype=np.float64)
    total_ll = 0.0

    for c in range(n_chunks):
        total_ll += local_ll[c]
        for p in range(k):
            e_num[p] += local_e_num[c, p]
            e_den[p] += local_e_den[c, p]
        for i in range(m):
            r_num[i] += local_r_num[c, i]
            r_den[i] += local_r_den[c, i]

    return e_num, e_den, r_num, r_den, total_ll


def fit_position_bias_em(pair_idx, position, clicked, n_pairs, max_pos=10, n_iter=25):
    """Estimate position examination probabilities and doc relevances via @njit(parallel=True) EM."""
    pos_0 = np.asarray(position, dtype=np.int64) - 1
    valid = (pos_0 >= 0) & (pos_0 < max_pos)
    pair_v = np.ascontiguousarray(pair_idx[valid], dtype=np.int64)
    pos_v = np.ascontiguousarray(pos_0[valid], dtype=np.int64)
    clk_v = np.ascontiguousarray(clicked[valid], dtype=np.int8)

    e_prob = np.linspace(0.9, 0.25, max_pos, dtype=np.float64)
    r_prob = np.full(n_pairs, 0.5, dtype=np.float64)
    log_likelihoods = []

    for _ in range(n_iter):
        e_num, e_den, r_num, r_den, ll = _em_step_parallel(pair_v, pos_v, clk_v, e_prob, r_prob)
        log_likelihoods.append(float(ll))
        for p in range(max_pos):
            if e_den[p] > 0.0:
                e_prob[p] = min(max(e_num[p] / e_den[p], 1e-4), 0.999)
        for i in range(n_pairs):
            if r_den[i] > 0.0:
                r_prob[i] = min(max(r_num[i] / r_den[i], 1e-4), 0.999)

    positions = np.arange(1, max_pos + 1)
    true_exam = true_examination(positions)
    # Normalize relative to rank 1 to remove global scale identifiability ambiguity.
    est_rel = e_prob / e_prob[0]
    true_rel = true_exam / true_exam[0]
    # Also rescale e_prob to true_exam[0] scale for direct comparison.
    e_scaled = est_rel * true_exam[0]

    raw_mae = float(np.mean(np.abs(e_prob - true_exam)))
    norm_mae = float(np.mean(np.abs(est_rel - true_rel)))
    scaled_mae = float(np.mean(np.abs(e_scaled - true_exam)))

    return {
        "positions": positions,
        "estimated_exam": e_prob,
        "scaled_exam": e_scaled,
        "estimated_rel_curve": est_rel,
        "true_exam": true_exam,
        "true_rel_curve": true_rel,
        "relevance_est": r_prob,
        "log_likelihoods": np.array(log_likelihoods, dtype=np.float64),
        "raw_mae": raw_mae,
        "norm_mae": norm_mae,
        "scaled_mae": scaled_mae,
    }


def save_hdf5_snapshot(h5_path, version_name, datasets, attrs):
    """Save aggregated arrays into a versioned gzip HDF5 group (/snapshots/<version_name>)."""
    out = Path(h5_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "a") as hf:
        snapshots = hf.require_group("snapshots")
        if version_name in snapshots:
            del snapshots[version_name]
        grp = snapshots.create_group(version_name)
        for k, v in attrs.items():
            grp.attrs[k] = v
        grp.attrs["saved_utc"] = datetime.now(timezone.utc).isoformat()
        for name, arr in datasets.items():
            np_arr = np.asarray(arr)
            grp.create_dataset(name, data=np_arr, compression="gzip")
    return str(out)


def plot_dashboard(
    em_res,
    pos_metrics,
    df,
    ndcg_by_group,
    ranker_comparison=None,
    output_path="results/dashboard.png",
):
    """Create a 2x3 Matplotlib/Seaborn diagnostic dashboard and save to results/."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    # Panel 1: Rank-decay curve (true vs estimated examination).
    ax = axes[0, 0]
    pos = em_res["positions"]
    ax.plot(pos, em_res["true_exam"], "o-", label="True Examination", linewidth=2)
    ax.plot(pos, em_res["scaled_exam"], "s--", label="EM Estimated (scaled)", linewidth=2)
    ax.set_title(f"Rank-Decay Examination (MAE={em_res['scaled_mae']:.4f})")
    ax.set_xlabel("Position")
    ax.set_ylabel("Examination Probability")
    ax.legend()

    # Panel 2: CTR by position (raw vs bias-adjusted).
    ax = axes[0, 1]
    ax.plot(pos_metrics["position"], pos_metrics["raw_ctr"], "o-", label="Raw CTR")
    ax.plot(pos_metrics["position"], pos_metrics["bias_adjusted_ctr"], "s--", label="Bias-Adjusted CTR")
    ax.set_title("CTR by Position (Raw vs Bias-Adjusted)")
    ax.set_xlabel("Position")
    ax.set_ylabel("CTR")
    ax.legend()

    # Panel 3: EM convergence (log-likelihood per iteration).
    ax = axes[0, 2]
    iters = np.arange(1, len(em_res["log_likelihoods"]) + 1)
    ax.plot(iters, em_res["log_likelihoods"], "o-", color="teal")
    ax.set_title("EM Convergence (Log-Likelihood)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Log-Likelihood")

    # Panel 4: NDCG@K by query group (category).
    ax = axes[1, 0]
    if ndcg_by_group is not None and not ndcg_by_group.empty:
        sns.barplot(data=ndcg_by_group, x="category", y="ndcg", ax=ax, hue="category", legend=False)
    ax.set_title("NDCG@10 by Query Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Mean NDCG@10")
    ax.tick_params(axis="x", rotation=20)

    # Panel 5: NDCG before vs after the neural ranker.
    ax = axes[1, 1]
    if ranker_comparison:
        names = list(ranker_comparison.keys())
        vals = [ranker_comparison[k] for k in names]
        bars = ax.bar(names, vals, color=["#6c757d", "#4c72b0", "#55a868", "#dd8452"][: len(names)])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, 1.08)
    ax.set_title("NDCG@10 Before vs After Neural Ranker")
    ax.set_ylabel("NDCG@10")
    ax.tick_params(axis="x", rotation=15)

    # Panel 6: Zero-result rate over time.
    ax = axes[1, 2]
    work = df.copy()
    work["date"] = pd.to_datetime(work["ts"]).dt.floor("D")
    daily_zero = (
        work.assign(is_zero=(work["n_results"] == 0).astype(float))
        .groupby("date", as_index=False)["is_zero"]
        .mean()
    )
    ax.plot(daily_zero["date"], daily_zero["is_zero"], "o-", color="crimson")
    ax.set_title("Zero-Result Rate Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Zero-Result Rate")
    ax.tick_params(axis="x", rotation=25)

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def run_unit4(df, pos_metrics, data_dir="data", results_dir="results", full_memmap=False, n_iter=60):
    """Run Unit IV memmap persistence, HDF5 snapshots, parallel EM, and summary metrics."""
    data_path = Path(data_dir)
    target_records = 30_000_000 if full_memmap else 3_000_000

    records, n_pairs = encode_to_structured(df)
    memmap_file = data_path / ("impressions_30m.memmap" if full_memmap else "impressions_3m.memmap")
    write_memmap_chunks(records, memmap_file, target_records=target_records, chunk_size=500_000)
    mm_agg = aggregate_memmap_chunks(memmap_file, target_records=target_records, max_pos=10)

    em_res = fit_position_bias_em(
        records["pair_idx"],
        records["position"],
        records["clicked"],
        n_pairs=n_pairs,
        max_pos=10,
        n_iter=n_iter,
    )

    h5_file = data_path / "search_snapshots.h5"
    save_hdf5_snapshot(
        h5_file,
        "v001",
        {
            "position": pos_metrics["position"].to_numpy(),
            "raw_ctr": pos_metrics["raw_ctr"].to_numpy(),
            "memmap_ctr": mm_agg["ctr"],
        },
        {"stage": "baseline_raw", "n_memmap_records": target_records},
    )
    save_hdf5_snapshot(
        h5_file,
        "v002",
        {
            "position": em_res["positions"],
            "estimated_exam": em_res["estimated_exam"],
            "scaled_exam": em_res["scaled_exam"],
            "true_exam": em_res["true_exam"],
            "log_likelihoods": em_res["log_likelihoods"],
        },
        {
            "stage": "em_calibrated",
            "n_memmap_records": target_records,
            "scaled_mae": em_res["scaled_mae"],
            "norm_mae": em_res["norm_mae"],
        },
    )

    print(
        f"[Unit IV] Memmap ({target_records:,} records) saved to {memmap_file}. "
        f"Parallel EM scaled_MAE={em_res['scaled_mae']:.4f}, norm_MAE={em_res['norm_mae']:.4f}. "
        f"HDF5 snapshots v001 & v002 saved to {h5_file}"
    )
    return {
        "memmap_file": str(memmap_file),
        "target_records": target_records,
        "memmap_agg": mm_agg,
        "em": em_res,
        "h5_file": str(h5_file),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Unit IV memmap, HDF5, and EM estimation.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--full", action="store_true", help="Write full 30M memmap records (~840 MB).")
    args = parser.parse_args()

    from searchrank.parser import compute_position_metrics

    df = pd.read_csv(Path(args.data_dir) / "cleaned_sessions.csv")
    pos_m = compute_position_metrics(df)
    run_unit4(df, pos_m, data_dir=args.data_dir, full_memmap=args.full)


if __name__ == "__main__":
    main()
