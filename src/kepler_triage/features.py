import numpy as np
import pandas as pd

from .config import (
    BANNED_FEATURE_COLUMNS,
    CANDIDATE_LABEL,
    DERIVED_FEATURES,
    ENGINEERED_FEATURES,
    GROUP_COLUMN,
    LABEL_COLUMN,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
)


def available_features(df: pd.DataFrame, requested: list[str]) -> list[str]:
    """Keep requested features present in df; fail loudly on banned columns."""
    banned = [c for c in requested if c in BANNED_FEATURE_COLUMNS]
    if banned:
        raise ValueError(f"Banned leakage/identifier columns requested as features: {banned}")
    return [c for c in requested if c in df.columns]


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    def log10_pos(col):
        s = pd.to_numeric(out[col], errors="coerce") if col in out else pd.Series(np.nan, index=out.index)
        return np.log10(s.where(s > 0))
    out["log10_period"] = log10_pos("koi_period")
    out["log10_duration"] = log10_pos("koi_duration")
    out["log10_depth"] = log10_pos("koi_depth")
    out["log10_model_snr"] = log10_pos("koi_model_snr")
    period = pd.to_numeric(out.get("koi_period"), errors="coerce")
    duration = pd.to_numeric(out.get("koi_duration"), errors="coerce")
    out["duration_period_ratio"] = (duration / 24.0) / period.where(period > 0)
    return out


def feature_matrix(df: pd.DataFrame, base_features: list[str]) -> pd.DataFrame:
    cols = available_features(df, base_features)
    engineered = add_engineered(df)
    X = engineered[cols + ENGINEERED_FEATURES].apply(pd.to_numeric, errors="coerce")
    assert not (set(X.columns) & BANNED_FEATURE_COLUMNS), "banned column in feature matrix"
    return X


def split_labelled_candidates(df: pd.DataFrame):
    """Return (labelled_df with y, candidate_df). Candidates never train."""
    labelled = df[df[LABEL_COLUMN].isin([POSITIVE_LABEL, NEGATIVE_LABEL])].copy()
    labelled["y"] = (labelled[LABEL_COLUMN] == POSITIVE_LABEL).astype(int)
    candidates = df[df[LABEL_COLUMN] == CANDIDATE_LABEL].copy()
    assert len(labelled) + len(candidates) <= len(df)
    assert not candidates[LABEL_COLUMN].isin([POSITIVE_LABEL, NEGATIVE_LABEL]).any()
    return labelled, candidates


def assert_group_disjoint(groups, train_idx, test_idx) -> None:
    g = np.asarray(groups)
    overlap = set(g[train_idx]) & set(g[test_idx])
    if overlap:
        raise AssertionError(f"Host-star groups leak across split: {sorted(overlap)[:5]}")


def derived_in(feature_list: list[str]) -> list[str]:
    return [c for c in DERIVED_FEATURES if c in feature_list]
