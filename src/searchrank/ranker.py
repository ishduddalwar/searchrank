"""Unit V: PyTorch pairwise RankNet and listwise ListNet neural rankers on Spark features."""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from searchrank.modeling import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    session_group_split,
    train_pointwise_ranker,
)
from searchrank.ranking_metrics import compute_ndcg_sessions, pack_sessions_flat


class RankerMLP(nn.Module):
    """Small feedforward scoring network for learning-to-rank."""

    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _build_feature_preprocessor():
    """Fit-transform preprocessor without leakage (fitted on train sessions only)."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])


def _compute_ips_target(df, exam_curve=None):
    """Compute position-bias-corrected IPS click target for neural ranker training."""
    clicks = df["clicked"].to_numpy(dtype=np.float32)
    positions = df["position"].to_numpy(dtype=np.int64)
    if exam_curve is None:
        # Mild fallback examination curve if EM curve not passed.
        propensity = np.clip(0.92 * np.power(np.maximum(positions, 1), -0.62), 0.1, 1.0)
    else:
        pos_idx = np.clip(positions - 1, 0, len(exam_curve) - 1)
        propensity = np.clip(exam_curve[pos_idx], 0.05, 1.0)
    return (clicks / propensity).astype(np.float32)


def _pack_session_tensors(X_arr, targets_arr, session_ids, max_sessions=None):
    """Group flat feature arrays into per-session tensors."""
    order = np.argsort(session_ids, kind="mergesort")
    X_sorted = X_arr[order]
    y_sorted = targets_arr[order]
    s_sorted = session_ids[order]

    _, idx_start, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    # Keep deterministic session order by start index.
    sort_groups = np.argsort(idx_start)
    idx_start = idx_start[sort_groups]
    counts = counts[sort_groups]

    if max_sessions is not None and len(idx_start) > max_sessions:
        idx_start = idx_start[:max_sessions]
        counts = counts[:max_sessions]

    sessions = []
    for st, ln in zip(idx_start, counts):
        if ln < 2:
            continue
        y_seg = y_sorted[st : st + ln]
        if np.max(y_seg) <= np.min(y_seg):
            continue
        x_t = torch.from_numpy(X_sorted[st : st + ln])
        y_t = torch.from_numpy(y_seg)
        sessions.append((x_t, y_t))
    return sessions


def ranknet_loss(scores, targets):
    """Pairwise RankNet binary cross-entropy loss on all pairs with target_i > target_j."""
    diff_y = targets[:, None] - targets[None, :]
    mask = diff_y > 0.0
    if not torch.any(mask):
        return None
    diff_s = scores[:, None] - scores[None, :]
    return nn.functional.binary_cross_entropy_with_logits(diff_s[mask], torch.ones_like(diff_s[mask]))


def listnet_loss(scores, targets):
    """Listwise ListNet top-one probability cross-entropy loss."""
    total = torch.sum(targets)
    if total <= 0.0:
        return None
    p_true = targets / total
    log_p_pred = torch.log_softmax(scores, dim=0)
    return -torch.sum(p_true * log_p_pred)


def train_neural_ranker(
    X_train,
    y_train,
    train_session_ids,
    loss_type="ranknet",
    epochs=8,
    lr=2e-3,
    batch_sessions=64,
    seed=42,
):
    """Train a PyTorch RankerMLP using either pairwise RankNet or listwise ListNet loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    sessions = _pack_session_tensors(X_train, y_train, train_session_ids)
    model = RankerMLP(X_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    loss_history = []
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        perm = rng.permutation(len(sessions))
        epoch_loss = 0.0
        n_steps = 0

        for start in range(0, len(perm), batch_sessions):
            batch_idx = perm[start : start + batch_sessions]
            optimizer.zero_grad()
            batch_losses = []
            for idx in batch_idx:
                x_s, y_s = sessions[idx]
                scores = model(x_s)
                if loss_type == "ranknet":
                    l_val = ranknet_loss(scores, y_s)
                elif loss_type == "listnet":
                    l_val = listnet_loss(scores, y_s)
                else:
                    raise ValueError(f"Unknown loss_type: {loss_type}")
                if l_val is not None:
                    batch_losses.append(l_val)

            if batch_losses:
                loss = torch.stack(batch_losses).mean()
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_steps += 1

        loss_history.append(epoch_loss / max(n_steps, 1))

    return model, loss_history


def evaluate_ranking_ndcg(df, score_col=None, k=10):
    """Evaluate mean NDCG@K across sessions ordered by score_col descending (or default position)."""
    work = df.copy()
    if score_col is None:
        work = work.sort_values(["session_id", "ts", "position"], kind="mergesort")
    else:
        work = work.sort_values(["session_id", score_col], ascending=[True, False], kind="mergesort")

    group_sizes = work.groupby("session_id", sort=False).size()
    lengths = group_sizes.to_numpy(dtype=np.int64)
    offsets = np.zeros(len(lengths), dtype=np.int64)
    if len(lengths) > 1:
        offsets[1:] = np.cumsum(lengths[:-1])

    relevances = work["true_relevance"].fillna(0.0).to_numpy(dtype=np.float64)
    res = compute_ndcg_sessions(relevances, offsets, lengths, k=k)
    return float(np.mean(res["ndcg"])), res["ndcg"]


def run_unit5_rankers(spark_features_df, exam_curve=None, epochs=8, seed=42):
    """Train RankNet & ListNet on Spark output and compare NDCG@10 vs default and sklearn."""
    train_df, test_df = session_group_split(spark_features_df, test_size=0.2, seed=seed)

    # Sklearn pointwise baseline on exact same split
    sk_out = train_pointwise_ranker(spark_features_df, train_df=train_df, test_df=test_df)
    test_eval = test_df.copy()
    test_eval["sklearn_score"] = sk_out["test_probs"]

    # Leak-free preprocessing for PyTorch rankers
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    preproc = _build_feature_preprocessor()
    X_train = preproc.fit_transform(train_df[feature_cols]).astype(np.float32)
    X_test = preproc.transform(test_eval[feature_cols]).astype(np.float32)
    y_train = _compute_ips_target(train_df, exam_curve=exam_curve)

    ranknet_model, ranknet_hist = train_neural_ranker(
        X_train,
        y_train,
        train_df["session_id"].to_numpy(),
        loss_type="ranknet",
        epochs=epochs,
        seed=seed,
    )
    listnet_model, listnet_hist = train_neural_ranker(
        X_train,
        y_train,
        train_df["session_id"].to_numpy(),
        loss_type="listnet",
        epochs=epochs,
        seed=seed,
    )

    ranknet_model.eval()
    listnet_model.eval()
    with torch.no_grad():
        x_test_t = torch.from_numpy(X_test)
        test_eval["ranknet_score"] = ranknet_model(x_test_t).numpy()
        test_eval["listnet_score"] = listnet_model(x_test_t).numpy()

    ndcg_default, _ = evaluate_ranking_ndcg(test_eval, score_col=None, k=10)
    ndcg_sklearn, _ = evaluate_ranking_ndcg(test_eval, score_col="sklearn_score", k=10)
    ndcg_ranknet, _ = evaluate_ranking_ndcg(test_eval, score_col="ranknet_score", k=10)
    ndcg_listnet, _ = evaluate_ranking_ndcg(test_eval, score_col="listnet_score", k=10)

    comparison = {
        "Default": ndcg_default,
        "Sklearn": ndcg_sklearn,
        "RankNet": ndcg_ranknet,
        "ListNet": ndcg_listnet,
    }
    print(
        f"[Unit V - PyTorch] Held-out NDCG@10 -> "
        f"Default={ndcg_default:.4f}, Sklearn={ndcg_sklearn:.4f}, "
        f"RankNet={ndcg_ranknet:.4f}, ListNet={ndcg_listnet:.4f}"
    )
    return {
        "comparison": comparison,
        "test_eval": test_eval,
        "ranknet_history": ranknet_hist,
        "listnet_history": listnet_hist,
        "sklearn_auc": sk_out["roc_auc"],
    }
