import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def precision_recall_at_k(y_true, y_score, k: int) -> dict:
    y_true = np.asarray(y_true)
    order = np.argsort(-np.asarray(y_score))
    top = y_true[order[:k]]
    positives = int(y_true.sum())
    return {
        "k": int(k),
        "precision_at_k": float(top.mean()) if len(top) else float("nan"),
        "recall_at_k": float(top.sum() / positives) if positives else float("nan"),
        "true_positives_in_top_k": int(top.sum()),
    }


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob > lo) & (y_prob <= hi) if lo > 0 else (y_prob >= lo) & (y_prob <= hi)
        if mask.sum():
            ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def calibration_table(y_true, y_prob, n_bins: int = 10) -> list[dict]:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = 0.0, 1.0
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi) if lo == 0 else (y_prob > lo) & (y_prob <= hi)
        if mask.sum():
            rows.append({
                "bin_low": float(lo), "bin_high": float(hi), "n": int(mask.sum()),
                "mean_predicted": float(y_prob[mask].mean()),
                "observed_rate": float(y_true[mask].mean()),
            })
    return rows


def ranking_metrics(y_true, y_score) -> dict:
    y_true = np.asarray(y_true)
    out = {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "brier": float(brier_score_loss(y_true, np.clip(y_score, 0, 1))),
        "ece_10bin": expected_calibration_error(y_true, np.clip(y_score, 0, 1)),
    }
    for k in (50, 100, 200):
        out[f"at_{k}"] = precision_recall_at_k(y_true, y_score, k)
    return out
