"""Streamlit explorer for the Kepler candidate triage queue.

Run: streamlit run app.py
The app reads only local artifacts (candidate queue, metrics, model bundle).
It makes no live archive calls.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
QUEUE_CSV = ROOT / "data" / "processed" / "candidate_queue.csv"
METRICS_JSON = ROOT / "reports" / "metrics.json"
BUNDLE = ROOT / "models" / "model_bundle.joblib"
FIGURES = ROOT / "reports" / "figures"

st.set_page_config(page_title="Kepler Candidate Triage", layout="wide")


@st.cache_data
def load_queue() -> pd.DataFrame:
    return pd.read_csv(QUEUE_CSV)


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_JSON.read_text())


@st.cache_resource
def load_bundle():
    return joblib.load(BUNDLE)


def occlusion_contributions(row: pd.Series, bundle) -> pd.DataFrame:
    """Probability change when each feature is replaced by its training median."""
    features = bundle["features"]
    medians = bundle["medians"]
    base = pd.DataFrame([{f: row.get(f"feat__{f}", np.nan) for f in features}])
    base_prob = float(bundle["calibrator"].predict(
        bundle["model"].predict_proba(base)[:, 1])[0])
    rows = []
    for f in features:
        perturbed = base.copy()
        perturbed[f] = medians.get(f, np.nan)
        prob = float(bundle["calibrator"].predict(
            bundle["model"].predict_proba(perturbed)[:, 1])[0])
        rows.append({"feature": f, "value": base.iloc[0][f],
                     "training_median": medians.get(f, np.nan),
                     "contribution": base_prob - prob})
    return pd.DataFrame(rows).sort_values("contribution", key=abs, ascending=False)


def queue_page(queue: pd.DataFrame, metrics: dict) -> None:
    st.title("Kepler Candidate Triage")
    st.caption(
        "Unresolved Kepler candidates ranked by calibrated probability of being a "
        "confirmed planet. Candidates are not confirmed planets; this queue is a "
        "review-prioritisation tool."
    )
    m = metrics["booster_extended_oof"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidates ranked", f"{len(queue):,}")
    c2.metric("Grouped OOF PR-AUC", f"{m['pr_auc']:.3f}",
              help=f"Prevalence baseline {metrics['prevalence_confirmed']:.3f}")
    c3.metric("Precision@100 (labelled OOF)", f"{m['at_100']['precision_at_k']:.2f}")
    c4.metric("Calibrated Brier (nested OOF)",
              f"{metrics['booster_calibrated_nested_oof']['brier']:.3f}")

    with st.sidebar:
        st.header("Filters")
        min_prob = st.slider("Minimum probability", 0.0, 1.0, 0.0, 0.05)
        period_range = st.slider("Orbital period (days)", 0.0, 500.0, (0.0, 500.0))
        max_radius = st.slider("Max planet radius (Earth radii)", 0.5, 30.0, 30.0, 0.5)
        min_snr = st.slider("Minimum model SNR", 0.0, 100.0, 0.0, 1.0)

    view = queue[
        (queue["probability_confirmed"] >= min_prob)
        & (queue["koi_period"].between(*period_range))
        & (queue["koi_prad"].fillna(0) <= max_radius)
        & (queue["koi_model_snr"].fillna(0) >= min_snr)
    ]
    st.write(f"Showing {len(view):,} of {len(queue):,} candidates.")
    cols = ["rank", "kepoi_name", "probability_confirmed", "koi_period", "koi_prad",
            "koi_teq", "koi_model_snr", "koi_depth", "koi_duration", "koi_steff"]
    st.dataframe(view[[c for c in cols if c in view.columns]].head(500),
                 width="stretch", hide_index=True)
    st.download_button("Download full ranked queue (CSV)",
                       queue.to_csv(index=False), "candidate_queue.csv", "text/csv")


def detail_page(queue: pd.DataFrame, metrics: dict) -> None:
    st.title("Candidate detail")
    names = queue["kepoi_name"].astype(str).tolist()
    choice = st.selectbox("Candidate (in ranked order)", names[:500])
    row = queue[queue["kepoi_name"].astype(str) == choice].iloc[0]
    prob = float(row["probability_confirmed"])
    st.metric(f"{choice} — rank {int(row['rank'])} of {len(queue):,}",
              f"{prob:.1%} calibrated probability")
    st.write(
        f"Interpretation: among labelled KOIs the model scored similarly, about "
        f"{prob:.0%} were confirmed planets. This candidate remains unresolved."
    )
    facts = {
        "Host star (kepid)": row.get("kepid"),
        "Orbital period (days)": row.get("koi_period"),
        "Transit duration (hours)": row.get("koi_duration"),
        "Transit depth (ppm)": row.get("koi_depth"),
        "Planet radius (Earth radii, if a planet)": row.get("koi_prad"),
        "Equilibrium temperature (K, if a planet)": row.get("koi_teq"),
        "Model SNR": row.get("koi_model_snr"),
        "Stellar temperature (K)": row.get("koi_steff"),
    }
    st.table(pd.DataFrame({"measurement": facts.keys(), "value": facts.values()}))

    st.subheader("What drives this score?")
    st.caption("Occlusion contribution: change in calibrated probability when the "
               "feature is replaced by its training-set median. Positive means the "
               "observed value pushes the score up.")
    contrib = occlusion_contributions(row, load_bundle())
    st.bar_chart(contrib.head(10).set_index("feature")["contribution"])
    st.dataframe(contrib.head(15), width="stretch", hide_index=True)

    case_figs = sorted(FIGURES.glob("lightcurve_*.png"))
    if case_figs:
        st.subheader("Phase-folded light-curve case studies")
        st.caption("Curated examples from MAST. Stacking transits at the orbital "
                   "period makes the dip emerge from noise.")
        for fig in case_figs:
            st.image(str(fig), caption=fig.stem.replace("lightcurve_", "").replace("_", " "))


def methods_page(metrics: dict) -> None:
    st.title("Methods and limitations")
    snap = metrics.get("snapshot", {})
    st.write(f"Data snapshot: {snap.get('downloaded_at_utc', 'unknown')} — "
             f"{snap.get('rows', '?')} KOIs, counts {snap.get('counts_by_disposition', {})}.")
    st.markdown(
        """
**Labels.** Confirmed planets vs false positives train and evaluate the model.
Candidates are held out entirely and only ranked at the end.

**Leakage controls.** The disposition score and all four false-positive flags
are excluded, identifiers are never features, cross-validation is grouped by
host star (kepid), and preprocessing is fitted inside each fold.

**Metrics.** Ranking quality is reported as PR-AUC against the confirmed
prevalence baseline, precision@50/100/200 for review capacity, and Brier/ECE
for calibrated probability quality. No headline accuracy is reported.

**Limitations.** Archive labels change between releases. The model ranks
candidates for review; it does not confirm planets. Derived planet parameters
(radius, equilibrium temperature, insolation) assume the signal is a planet —
a sensitivity model without them is reported in the README and model card.
Performance is weaker for long-period, small, and low-SNR signals; see the
slice analysis in the repository reports.
"""
    )
    for name in ["precision_recall.png", "calibration.png", "precision_at_k.png",
                 "permutation_importance.png", "score_distributions.png"]:
        path = FIGURES / name
        if path.exists():
            st.image(str(path), caption=name.replace("_", " ").replace(".png", ""))


def main() -> None:
    if not QUEUE_CSV.exists() or not METRICS_JSON.exists():
        st.error("Artifacts missing. Run: python scripts/run_pipeline.py")
        return
    queue, metrics = load_queue(), load_metrics()
    page = st.sidebar.radio("Page", ["Ranked queue", "Candidate detail", "Methods"])
    if page == "Ranked queue":
        queue_page(queue, metrics)
    elif page == "Candidate detail":
        detail_page(queue, metrics)
    else:
        methods_page(metrics)


if __name__ == "__main__":
    main()
