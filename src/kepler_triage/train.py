"""Train, evaluate (grouped CV), calibrate, and rank candidates.

Evaluation protocol
-------------------
- Outer evaluation: 5-fold StratifiedGroupKFold by kepid (host star).
  Every reported ranking metric comes from out-of-fold (OOF) predictions.
- Calibration quality is assessed with a nested split of the OOF
  predictions (fit isotonic on 4/5 of OOF, score the held-out 1/5),
  so calibration metrics are not scored on their own fitting data.
- Final model: refit on all labelled rows; isotonic calibrator fitted
  on the full OOF predictions. Candidates are scored only at the end.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    CORE_FEATURES,
    EXTENDED_FEATURES,
    FIGURES_DIR,
    GROUP_COLUMN,
    MODELS_DIR,
    N_SPLITS,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_CSV,
    REPORTS_DIR,
    SNAPSHOT_JSON,
)
from .features import assert_group_disjoint, feature_matrix, split_labelled_candidates
from .metrics import calibration_table, ranking_metrics

try:
    from lightgbm import LGBMClassifier
    BOOSTER_NAME = "LightGBM"
except ImportError:  # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingClassifier as LGBMClassifier
    BOOSTER_NAME = "HistGradientBoosting (LightGBM unavailable)"


def make_logreg():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        # alpha=10 is equivalent to the old C=0.1 (alpha = 1/C); C is
        # deprecated in scikit-learn 1.10.
        ("model", LogisticRegression(max_iter=2000, alpha=10.0, random_state=RANDOM_STATE)),
    ])


def make_booster(params: dict | None = None):
    params = params or {}
    if BOOSTER_NAME == "LightGBM":
        model = LGBMClassifier(
            objective="binary", random_state=RANDOM_STATE, n_jobs=2, verbose=-1, **params
        )
    else:
        model = LGBMClassifier(random_state=RANDOM_STATE, **params)
    # LightGBM handles NaN natively, but a median imputer keeps the
    # pipeline identical across models and is fitted inside each fold.
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                     ("model", model)])


BOOSTER_GRID = [
    {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 40},
    {"n_estimators": 600, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 40},
    {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 60},
    {"n_estimators": 800, "learning_rate": 0.02, "num_leaves": 31, "min_child_samples": 30,
     "subsample": 0.8, "colsample_bytree": 0.8},
    {"n_estimators": 300, "learning_rate": 0.08, "num_leaves": 63, "min_child_samples": 30},
    {"n_estimators": 600, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 80,
     "reg_lambda": 1.0},
]
if BOOSTER_NAME != "LightGBM":  # translate params for sklearn fallback
    BOOSTER_GRID = [
        {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 40},
        {"max_iter": 600, "learning_rate": 0.03, "max_leaf_nodes": 31, "min_samples_leaf": 40},
        {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 60},
    ]


def cv_splits(y, groups):
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(cv.split(np.zeros(len(y)), y, groups))
    for tr, te in splits:
        assert_group_disjoint(groups, tr, te)
    return splits


def oof_predictions(estimator, X, y, groups, splits) -> np.ndarray:
    oof = np.full(len(y), np.nan)
    for tr, te in splits:
        est = clone(estimator)
        est.fit(X.iloc[tr], y[tr])
        oof[te] = est.predict_proba(X.iloc[te])[:, 1]
    assert not np.isnan(oof).any()
    return oof


def nested_calibration_eval(y, oof, groups) -> tuple[np.ndarray, dict]:
    """Honest calibration assessment via grouped splits of OOF predictions."""
    calibrated = np.full(len(y), np.nan)
    for tr, te in cv_splits(y, groups):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(oof[tr], y[tr])
        calibrated[te] = iso.predict(oof[te])
    return calibrated, ranking_metrics(y, calibrated)


def slice_metrics(df, y, score, column, bins, labels) -> list[dict]:
    cats = pd.cut(pd.to_numeric(df[column], errors="coerce"), bins=bins, labels=labels)
    rows = []
    for label in labels:
        mask = (cats == label).to_numpy()
        if mask.sum() >= 30 and 0 < y[mask].sum() < mask.sum():
            m = ranking_metrics(y[mask], score[mask])
            rows.append({"slice": f"{column}: {label}", "n": m["n"],
                         "prevalence": m["prevalence"], "pr_auc": m["pr_auc"],
                         "roc_auc": m["roc_auc"]})
        else:
            rows.append({"slice": f"{column}: {label}", "n": int(mask.sum()),
                         "prevalence": float(y[mask].mean()) if mask.sum() else None,
                         "pr_auc": None, "roc_auc": None})
    return rows


def main() -> dict:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"{RAW_CSV} missing; run the download step first.")
    df = pd.read_csv(RAW_CSV, low_memory=False)
    snapshot = json.loads(SNAPSHOT_JSON.read_text()) if SNAPSHOT_JSON.exists() else {}

    # Data-quality check: archive vs Kepler-only disposition disagreement.
    disagreement = None
    if "koi_pdisposition" in df.columns:
        both = df.dropna(subset=["koi_disposition", "koi_pdisposition"])
        disagreement = {
            "rows_compared": int(len(both)),
            "disagreements": int((both["koi_disposition"] != both["koi_pdisposition"]).sum()),
        }

    labelled, candidates = split_labelled_candidates(df)
    y = labelled["y"].to_numpy()
    groups = labelled[GROUP_COLUMN].to_numpy()
    splits = cv_splits(y, groups)

    X_ext = feature_matrix(labelled, EXTENDED_FEATURES)
    X_core = feature_matrix(labelled, CORE_FEATURES)

    # --- modest booster hyperparameter search on grouped-CV PR-AUC ---
    from sklearn.metrics import average_precision_score
    grid_results = []
    best = None
    for params in BOOSTER_GRID:
        oof = oof_predictions(make_booster(params), X_ext, y, groups, splits)
        pr = float(average_precision_score(y, oof))
        grid_results.append({"params": params, "oof_pr_auc": pr})
        if best is None or pr > best[0]:
            best = (pr, params, oof)
    _, best_params, oof_booster = best

    oof_logreg = oof_predictions(make_logreg(), X_ext, y, groups, splits)
    oof_core = oof_predictions(make_booster(best_params), X_core, y, groups, splits)

    calibrated_oof, calibrated_metrics = nested_calibration_eval(y, oof_booster, groups)

    metrics = {
        "snapshot": snapshot,
        "disposition_disagreement": disagreement,
        "labelled_n": int(len(labelled)),
        "candidate_n": int(len(candidates)),
        "host_stars_labelled": int(labelled[GROUP_COLUMN].nunique()),
        "prevalence_confirmed": float(y.mean()),
        "booster": BOOSTER_NAME,
        "best_booster_params": best_params,
        "booster_grid": grid_results,
        "features_extended": list(X_ext.columns),
        "features_core": list(X_core.columns),
        "logistic_regression_oof": ranking_metrics(y, oof_logreg),
        "booster_extended_oof": ranking_metrics(y, oof_booster),
        "booster_core_sensitivity_oof": ranking_metrics(y, oof_core),
        "sensitivity_delta_pr_auc_extended_minus_core": float(
            ranking_metrics(y, oof_booster)["pr_auc"] - ranking_metrics(y, oof_core)["pr_auc"]
        ),
        "booster_calibrated_nested_oof": calibrated_metrics,
        "calibration_table_calibrated": calibration_table(y, calibrated_oof),
        "calibration_table_uncalibrated": calibration_table(y, oof_booster),
    }

    # --- slices + error analysis on calibrated OOF ---
    metrics["slices"] = (
        slice_metrics(labelled, y, calibrated_oof, "koi_period",
                      [0, 10, 50, 200, np.inf], ["<10d", "10-50d", "50-200d", ">200d"])
        + slice_metrics(labelled, y, calibrated_oof, "koi_prad",
                        [0, 2, 4, 10, np.inf], ["<2 R_earth", "2-4", "4-10", ">10"])
        + slice_metrics(labelled, y, calibrated_oof, "koi_model_snr",
                        [0, 10, 20, 50, np.inf], ["<10", "10-20", "20-50", ">50"])
    )
    labelled_out = labelled[["kepid", "kepoi_name", "kepler_name", "koi_disposition",
                             "koi_period", "koi_prad", "koi_model_snr", "koi_depth",
                             "koi_duration", "koi_steff"]].copy()
    labelled_out["y"] = y
    labelled_out["oof_probability_calibrated"] = calibrated_oof
    labelled_out["oof_probability_raw"] = oof_booster
    fp = labelled_out[labelled_out.y == 0].nlargest(15, "oof_probability_calibrated")
    fn = labelled_out[labelled_out.y == 1].nsmallest(15, "oof_probability_calibrated")
    metrics["top_false_positives_scored_high"] = fp.to_dict("records")
    metrics["confirmed_scored_lowest"] = fn.to_dict("records")

    # --- permutation importance, averaged over grouped folds ---
    importances = []
    for tr, te in splits:
        est = make_booster(best_params).fit(X_ext.iloc[tr], y[tr])
        perm = permutation_importance(
            est, X_ext.iloc[te], y[te], n_repeats=3,
            random_state=RANDOM_STATE, scoring="average_precision", n_jobs=1,
        )
        importances.append(perm.importances_mean)
    perm_mean = np.mean(importances, axis=0)
    metrics["permutation_importance"] = sorted(
        [{"feature": f, "pr_auc_drop_mean": float(v)}
         for f, v in zip(X_ext.columns, perm_mean)],
        key=lambda r: -r["pr_auc_drop_mean"],
    )

    # --- final model on all labelled data + calibrator on OOF ---
    final_model = make_booster(best_params).fit(X_ext, y)
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(oof_booster, y)
    medians = X_ext.median(numeric_only=True)

    X_cand = feature_matrix(candidates, EXTENDED_FEATURES)
    cand_raw = final_model.predict_proba(X_cand)[:, 1]
    cand_prob = calibrator.predict(cand_raw)
    queue_cols = ["kepid", "kepoi_name", "kepler_name", "koi_period", "koi_time0bk",
                  "koi_duration", "koi_depth", "koi_prad", "koi_teq", "koi_insol",
                  "koi_model_snr", "koi_impact", "koi_steff", "koi_srad", "koi_kepmag"]
    queue = candidates[[c for c in queue_cols if c in candidates.columns]].copy()
    queue["probability_confirmed"] = cand_prob
    queue["raw_score"] = cand_raw
    for col in X_cand.columns:
        queue[f"feat__{col}"] = X_cand[col].to_numpy()
    queue = queue.sort_values("probability_confirmed", ascending=False).reset_index(drop=True)
    queue.insert(0, "rank", np.arange(1, len(queue) + 1))
    metrics["top_candidates"] = queue.head(20)[
        ["rank", "kepid", "kepoi_name", "koi_period", "koi_prad", "koi_teq",
         "koi_model_snr", "probability_confirmed"]
    ].to_dict("records")
    metrics["candidate_probability_summary"] = {
        "min": float(cand_prob.min()), "median": float(np.median(cand_prob)),
        "mean": float(cand_prob.mean()), "max": float(cand_prob.max()),
        "n_above_0_5": int((cand_prob > 0.5).sum()),
        "n_above_0_8": int((cand_prob > 0.8).sum()),
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    queue.to_csv(PROCESSED_DIR / "candidate_queue.csv", index=False)
    labelled_out.to_csv(PROCESSED_DIR / "labelled_oof.csv", index=False)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    joblib.dump(
        {"model": final_model, "calibrator": calibrator,
         "features": list(X_ext.columns), "medians": medians,
         "booster": BOOSTER_NAME, "params": best_params},
        MODELS_DIR / "model_bundle.joblib",
    )
    make_figures(y, oof_booster, calibrated_oof, cand_prob, metrics)
    return metrics


def make_figures(y, oof_raw, oof_cal, cand_prob, metrics) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    prevalence = float(np.mean(y))

    prec, rec, _ = precision_recall_curve(y, oof_raw)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(rec, prec, label=f"Booster OOF (PR-AUC {metrics['booster_extended_oof']['pr_auc']:.3f})")
    ax.axhline(prevalence, linestyle="--", color="grey",
               label=f"Prevalence baseline ({prevalence:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-recall, grouped OOF"); ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "precision_recall.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for table, label in [(metrics["calibration_table_uncalibrated"], "Uncalibrated"),
                         (metrics["calibration_table_calibrated"], "Isotonic calibrated")]:
        ax.plot([r["mean_predicted"] for r in table], [r["observed_rate"] for r in table],
                marker="o", label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed confirmed rate")
    ax.set_title("Calibration (nested OOF)"); ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration.png", dpi=150); plt.close(fig)

    ks = [50, 100, 200]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.bar([str(k) for k in ks],
           [metrics["booster_extended_oof"][f"at_{k}"]["precision_at_k"] for k in ks])
    ax.axhline(prevalence, linestyle="--", color="grey", label="Prevalence")
    ax.set_xlabel("Review queue size k"); ax.set_ylabel("Precision@k")
    ax.set_title("Precision at review capacity (labelled OOF)"); ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "precision_at_k.png", dpi=150); plt.close(fig)

    top = metrics["permutation_importance"][:12][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([r["feature"] for r in top], [r["pr_auc_drop_mean"] for r in top])
    ax.set_xlabel("Mean PR-AUC drop when permuted (grouped folds)")
    ax.set_title("Permutation importance"); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.hist(oof_cal[y == 1], bins=30, alpha=0.6, label="Confirmed (OOF)")
    ax.hist(oof_cal[y == 0], bins=30, alpha=0.6, label="False positive (OOF)")
    ax.hist(cand_prob, bins=30, alpha=0.6, label="Candidates (ranked queue)")
    ax.set_xlabel("Calibrated probability of confirmed planet"); ax.set_ylabel("Count")
    ax.set_title("Score distributions"); ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "score_distributions.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    m = main()
    print(json.dumps({
        "booster": m["booster"],
        "prevalence": m["prevalence_confirmed"],
        "logreg_pr_auc": m["logistic_regression_oof"]["pr_auc"],
        "booster_pr_auc": m["booster_extended_oof"]["pr_auc"],
        "core_pr_auc": m["booster_core_sensitivity_oof"]["pr_auc"],
        "calibrated_brier": m["booster_calibrated_nested_oof"]["brier"],
        "calibrated_ece": m["booster_calibrated_nested_oof"]["ece_10bin"],
    }, indent=2))
