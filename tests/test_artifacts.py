import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kepler_triage.config import BANNED_FEATURE_COLUMNS

METRICS = ROOT / "reports" / "metrics.json"
QUEUE = ROOT / "data" / "processed" / "candidate_queue.csv"
SNAPSHOT = ROOT / "data" / "raw" / "snapshot.json"


@pytest.mark.skipif(not METRICS.exists(), reason="pipeline not run yet")
def test_metrics_schema_and_baseline():
    m = json.loads(METRICS.read_text())
    assert 0 < m["prevalence_confirmed"] < 1
    for key in ["logistic_regression_oof", "booster_extended_oof",
                "booster_core_sensitivity_oof", "booster_calibrated_nested_oof"]:
        assert 0 <= m[key]["pr_auc"] <= 1
        assert 0 <= m[key]["roc_auc"] <= 1
    assert not (set(m["features_extended"]) & BANNED_FEATURE_COLUMNS)
    assert m["labelled_n"] + m["candidate_n"] <= m["snapshot"]["rows"]


@pytest.mark.skipif(not QUEUE.exists(), reason="pipeline not run yet")
def test_candidate_queue_schema():
    q = pd.read_csv(QUEUE)
    assert q["rank"].tolist() == list(range(1, len(q) + 1))
    assert q["probability_confirmed"].between(0, 1).all()
    assert q["probability_confirmed"].is_monotonic_decreasing
    assert q["kepoi_name"].is_unique


@pytest.mark.skipif(not SNAPSHOT.exists(), reason="no snapshot yet")
def test_snapshot_counts_sum_to_rows():
    s = json.loads(SNAPSHOT.read_text())
    assert sum(s["counts_by_disposition"].values()) == s["rows"]
    assert len(s["sha256"]) == 64
