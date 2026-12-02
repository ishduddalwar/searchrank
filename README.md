# E-Commerce Search Ranking, Query Intent & Click-Through Calibration Engine

**Course:** Advanced Python for Machine Learning (Assignment 21)

This project implements an end-to-end search ranking and click-calibration pipeline on synthetic search logs:
1. Parse raw JSON-lines impression logs with strict/lenient validation, sessionize user searches by a 30-minute inactivity gap, and compute position-bias-adjusted CTR, add-to-cart rate, and zero-result metrics in Pandas.
2. Model click decay and query-length interactions with Patsy design matrices and statsmodels GLM/OLS/ARIMA diagnostics, and train a leak-free scikit-learn learning-to-rank baseline.
3. Compute DCG@K, IDCG@K, NDCG@K, and pairwise delta-NDCG across variable-length sessions using zero-copy NumPy strides, ufunc methods (`reduceat`, `accumulate`, `outer`), and Numba `@vectorize`/`@guvectorize`.
4. Persist impression-click structured records to disk via `np.memmap` and versioned gzip HDF5 snapshots, estimate true position examination probabilities via an `@njit(parallel=True)` EM estimator, and generate a 2x3 diagnostic dashboard.
5. Package distributed PySpark sessionization (`Window` vs custom-partitioner `RDD`) as a Python `.whl` (`search_audit`), inspect the Catalyst execution plan, and train PyTorch RankNet and ListNet neural rankers on the Spark output.

## Folder Layout

```
searchrank/
├── README.md
├── requirements.txt
├── .gitignore
├── run_all.py
├── benchmark.py
├── demo.ipynb
├── data/                         # Generated synthetic logs, memmap, HDF5 (git-ignored)
├── results/                      # Committed outputs: plots, plans, benchmarks, summaries
│   ├── benchmark.txt
│   ├── catalyst_plan.txt
│   ├── dashboard.png
│   ├── glm_summary.txt
│   ├── position_metrics.csv
│   ├── summary.json
│   └── top_queries_metrics.csv
├── private_notes/                # Viva prep notes (git-ignored)
├── search_audit/                 # Separate PySpark audit package + built .whl
│   ├── pyproject.toml
│   ├── dist/
│   │   └── search_audit-0.1.0-py3-none-any.whl
│   └── search_audit/
│       ├── __init__.py
│       └── spark_sessionizer.py
├── src/searchrank/
│   ├── __init__.py
│   ├── make_logs.py
│   ├── parser.py                 # Unit I
│   ├── modeling.py               # Unit II
│   ├── ranking_metrics.py        # Unit III
│   ├── storage.py                # Unit IV
│   └── ranker.py                 # Unit V (PyTorch)
└── tests/
    ├── conftest.py
    ├── test_unit1.py
    ├── test_unit2.py
    ├── test_unit3.py
    ├── test_unit4.py
    └── test_unit5.py
```

## Setup & Execution

Set `JAVA_HOME` before running PySpark (required for Unit V):

```powershell
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"
```

Create the virtual environment, install pinned dependencies and the `search_audit` wheel, and run the pipeline:

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
.venv\Scripts\pip.exe install --no-deps search_audit\dist\search_audit-0.1.0-py3-none-any.whl

.venv\Scripts\python.exe run_all.py
.venv\Scripts\python.exe benchmark.py
.venv\Scripts\python.exe -m pytest -v
```

### Windows Note
- If PowerShell says running scripts is disabled when activating `.venv\Scripts\Activate.ps1`, skip activation and invoke `.venv\Scripts\python.exe` directly, or run `Set-ExecutionPolicy -Scope Process Bypass` first.
- `spark-submit --py-files` with the `.whl` can fail on Windows because Hadoop looks for `winutils.exe`, whereas installing the wheel with `pip install search_audit\dist\search_audit-0.1.0-py3-none-any.whl` and running via Python local mode works cleanly.

### 30M Record Run (`--full`) vs Default Run
- By default, `run_all.py` and `storage.py` write **3,000,000** structured impression records (~84 MB at 28 bytes/record) to `data/impressions_3m.memmap` so the full pipeline finishes in a couple of minutes on a laptop.
- Passing `--full` (`python run_all.py --full` or `python -m searchrank.storage --full`) writes all **30,000,000** records (~840 MB) in 500,000-record chunks to `data/impressions_30m.memmap` (git-ignored).

## Sample Output

From `run_all.py`:

```text
[Unit I] Parsed 200000 valid rows, skipped 1072 malformed lines out of 201072 lines.
[Unit I] Assigned 7656 sessions. Overall CTR=0.2220, Zero-result rate=0.0040. Saved cleaned CSV to data\cleaned_sessions.csv
[Unit II] GLM log(position+1) coef=-1.3210, DW=0.895, BP_p=0.071, sklearn ROC-AUC=0.6438
[Unit III] Sessions=7526, Mean NDCG@10=0.8705, NumPy vs @guvectorize max diff=8.88e-16, strided shares_memory=True
[Unit IV] Memmap (3,000,000 records) saved to data\impressions_3m.memmap. Parallel EM scaled_MAE=0.0203, norm_MAE=0.0221. HDF5 snapshots v001 & v002 saved to data\search_snapshots.h5
[Unit V - Spark] Window=12.12s, RDD(custom partitioner)=47.15s, Window==RDD: True, Spark==Pandas: True (mismatches=0). Catalyst plan saved to results\catalyst_plan.txt
[Unit V - PyTorch] Held-out NDCG@10 -> Default=0.8705, Sklearn=0.9754, RankNet=0.9705, ListNet=0.9777
[Dashboard] Saved 2x3 diagnostic dashboard to results\dashboard.png
```

From `benchmark.py`:

```text
Task                        Python (s)   NumPy (s)   Numba (s)    Speedup
-------------------------------------------------------------------------
DCG@10 (10k sessions)           0.0254      0.0018      0.0003      75.4x
EM Estimator (500k x 8)         2.0436      0.1981      0.1283      15.9x
```

## Catalyst Plan Notes (`results/catalyst_plan.txt`)

Inspecting the saved `df.explain(True)` physical and optimized logical plans:
- **Filters near scans:** `IsNotNull(query)` is pushed onto the `query_metadata.csv` `FileScan csv`, and `IsNotNull(doc_id)` + `IsNotNull(query)` are pushed onto the `doc_catalog.csv` `FileScan csv`. Meanwhile, `Filter (isnotnull(position) AND (position > 0))` stays *above* the `Window` stages rather than being pushed to the log `FileScan csv`, because zero-result queries (`position = 0`) are needed to compute accurate session gap boundaries.
- **Joins:** Both `LeftOuter` joins execute as `BroadcastHashJoin` (`BuildRight`) with `BroadcastExchange HashedRelationBroadcastMode`, broadcasting `query_metadata` (via explicit broadcast hint) and `doc_catalog`.
- **Window execution:** A single `Exchange hashpartitioning(user_id, 8)` and `Sort [user_id, ts_epoch, query, position, doc_id]` feeds both `Window` operators sequentially—first `lag(ts_epoch, -1)` over `RowFrame(-1, -1)` to flag gaps `> 1800s`, then `sum(is_new_session)` over `RowFrame(unboundedpreceding, currentrow)` to assign `session_num`.

## Rubric Coverage

| Rubric Item | Unit | File | Function / Class |
| :--- | :---: | :--- | :--- |
| ABC & concrete log parser + factory | I | `src/searchrank/parser.py` | `LogParser`, `JsonLinesParser`, `LogParser.from_format` |
| Custom strict/lenient exception | I | `src/searchrank/parser.py` | `MalformedQueryLogError`, `LogParser.parse_file` |
| 30-min inactivity sessionizer | I | `src/searchrank/parser.py` | `Sessionizer.assign_sessions` |
| Relational join & reshape (`pivot`/`melt`) | I | `src/searchrank/parser.py` | `join_catalog_and_queries`, `reshape_category_position_ctr` |
| GroupBy method chains (`.assign`, `.pipe`, `.groupby`, `.agg`) | I | `src/searchrank/parser.py` | `compute_position_metrics`, `compute_query_metrics` |
| Patsy formulas (log decay, interaction, `C()`, contrast coding) | II | `src/searchrank/modeling.py` | `build_patsy_matrices` |
| Statsmodels Binomial GLM + OLS/ARIMA diagnostics | II | `src/searchrank/modeling.py` | `fit_click_glm`, `daily_ctr_diagnostics` |
| Leak-free sklearn `Pipeline` + session-grouped split | II | `src/searchrank/modeling.py` | `session_group_split`, `build_ltr_pipeline`, `train_pointwise_ranker` |
| Variable-length flat arrays, `np.take`, `np.add.reduceat` | III | `src/searchrank/ranking_metrics.py` | `pack_sessions_flat`, `compute_dcg_reduceat`, `compute_ndcg_sessions` |
| Broadcasting pairwise NDCG delta | III | `src/searchrank/ranking_metrics.py` | `compute_pairwise_ndcg_delta` |
| Numba `@vectorize` & `@guvectorize` | III | `src/searchrank/ranking_metrics.py` | `relevance_gain_ufunc`, `dcg_at_k_guvectorize` |
| Zero-copy `as_strided`, `accumulate`, `outer`, C vs F order | III | `src/searchrank/ranking_metrics.py` | `strided_rolling_window`, `cumulative_gain_accumulate`, `pairwise_position_diffs`, `benchmark_c_vs_f_order` |
| Structured dtype & chunked `np.memmap` (3M / 30M `--full`) | IV | `src/searchrank/storage.py` | `IMPRESSION_DTYPE`, `write_memmap_chunks`, `aggregate_memmap_chunks` |
| Versioned gzip HDF5 snapshots (`/snapshots/v001`, `v002`) | IV | `src/searchrank/storage.py` | `save_hdf5_snapshot` |
| `@njit(parallel=True)` `prange` position-bias EM estimator | IV | `src/searchrank/storage.py` | `_em_step_parallel`, `fit_position_bias_em` |
| Six-panel (2x3) Matplotlib/Seaborn dashboard | IV | `src/searchrank/storage.py` | `plot_dashboard` |
| Packaged `.whl` PySpark Window vs RDD custom partitioner | V | `search_audit/search_audit/spark_sessionizer.py` | `sessionize_dataframe_window`, `sessionize_rdd_custom_partitioner`, `user_crc32_partitioner` |
| Catalyst plan inspection (`df.explain(True)`) | V | `search_audit/search_audit/spark_sessionizer.py` | `capture_catalyst_explain` |
| PyTorch RankNet & ListNet neural rankers on Spark output | V | `src/searchrank/ranker.py` | `RankerMLP`, `ranknet_loss`, `listnet_loss`, `run_unit5_rankers` |
