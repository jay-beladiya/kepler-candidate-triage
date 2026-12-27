import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kepler_triage.config import (
    BANNED_FEATURE_COLUMNS,
    CORE_FEATURES,
    DERIVED_FEATURES,
    EXTENDED_FEATURES,
)
from kepler_triage.features import (
    assert_group_disjoint,
    available_features,
    feature_matrix,
    split_labelled_candidates,
)
from kepler_triage.metrics import precision_recall_at_k
from kepler_triage.train import cv_splits


def test_banned_columns_not_in_feature_lists():
    assert not (set(CORE_FEATURES) & BANNED_FEATURE_COLUMNS)
    assert not (set(EXTENDED_FEATURES) & BANNED_FEATURE_COLUMNS)
    for flag in ["koi_score", "koi_fpflag_nt", "koi_fpflag_ss",
                 "koi_fpflag_co", "koi_fpflag_ec", "kepid"]:
        assert flag in BANNED_FEATURE_COLUMNS


def test_available_features_rejects_banned():
    df = pd.DataFrame({"koi_period": [1.0], "koi_score": [0.9]})
    with pytest.raises(ValueError):
        available_features(df, ["koi_period", "koi_score"])


def test_core_excludes_derived_sensitivity_features():
    assert not (set(CORE_FEATURES) & set(DERIVED_FEATURES))
    assert set(DERIVED_FEATURES) <= set(EXTENDED_FEATURES)


def test_feature_matrix_has_no_banned_columns():
    df = pd.DataFrame({c: [1.0, 2.0] for c in EXTENDED_FEATURES})
    df["koi_score"] = [0.1, 0.2]
    df["kepid"] = [1, 2]
    X = feature_matrix(df, EXTENDED_FEATURES)
    assert not (set(X.columns) & BANNED_FEATURE_COLUMNS)


def test_candidates_excluded_from_labelled():
    df = pd.DataFrame({
        "koi_disposition": ["CONFIRMED", "FALSE POSITIVE", "CANDIDATE", "CANDIDATE"],
        "kepid": [1, 2, 3, 4],
    })
    labelled, candidates = split_labelled_candidates(df)
    assert len(labelled) == 2 and len(candidates) == 2
    assert set(labelled["y"]) == {0, 1}
    assert (candidates["koi_disposition"] == "CANDIDATE").all()


def test_grouped_cv_host_stars_disjoint():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(200), 3)  # 3 KOIs per host star
    y = rng.integers(0, 2, len(groups))
    for tr, te in cv_splits(y, groups):
        assert_group_disjoint(groups, tr, te)
        assert not (set(groups[tr]) & set(groups[te]))


def test_precision_recall_at_k():
    y = np.array([1, 0, 1, 0, 1])
    score = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    out = precision_recall_at_k(y, score, 2)
    assert out["precision_at_k"] == 0.5
    assert out["true_positives_in_top_k"] == 1
    assert abs(out["recall_at_k"] - 1 / 3) < 1e-9
