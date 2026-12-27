# Kepler Candidate Triage

A calibrated model that ranks unconfirmed Kepler exoplanet candidates by
how likely they are to be real planets, so human vetters review the most
promising ones first — with an interactive explorer.

Kepler found thousands of transit-like signals. Some are planets, many are
false positives (eclipsing binaries, blended background signals, artefacts),
and 1,977 remain unresolved candidates in the snapshot used here. This
project trains on the resolved cases and ranks the unresolved queue.
Candidates are not confirmed planets; the output is a review-prioritisation
queue, not a discovery claim.

## Results (grouped out-of-fold)

Data snapshot: NASA Exoplanet Archive KOI cumulative table via TAP,
downloaded 2026-12-26T04:23:21Z — 9,564 KOIs (2,748 confirmed,
4,839 false positive, 1,977 candidate), SHA-256
`a85348f20082d24fb14d4a05a9a44c644b801998fad7cec36f8980eb1f0a69ab`.
Labelled set: 7,587 KOIs around 6,641 host stars; confirmed prevalence
0.362 is the no-skill PR-AUC baseline.

| Model | PR-AUC | ROC-AUC | Brier | Precision@50 | Precision@100 | Precision@200 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.939 | 0.966 | 0.070 | 0.98 | 0.99 | 0.995 |
| LightGBM (extended features) | **0.976** | **0.987** | 0.041 | 1.00 | 1.00 | 0.995 |
| LightGBM (core features, sensitivity) | 0.975 | 0.987 | 0.042 | 1.00 | 1.00 | 0.995 |
| LightGBM + isotonic calibration (nested OOF) | 0.973 | 0.986 | **0.040** | 1.00 | 1.00 | 0.995 |

Recall@50/100/200 for the booster: 0.018 / 0.036 / 0.072 of all confirmed
planets sit in the top of the queue. Calibrated ECE (10 bins, nested OOF):
0.004, vs 0.022 uncalibrated.

Sensitivity check: removing derived planet parameters (radius, equilibrium
temperature, insolation — quantities that assume the signal is a planet)
changes PR-AUC by only −0.001 (0.976 → 0.975), so the ranking does not
depend on them.

Candidate queue: 1,977 candidates ranked; median calibrated probability
0.048, 512 above 0.5, 330 above 0.8. Top of the queue includes K01194.02
(14.86 d, 1.57 Earth radii), K02972.02 (42.03 d, 2.33 Earth radii), and
K02220.04 (7.66 d, 1.60 Earth radii), each at 0.997 calibrated probability.
Full queue: `data/processed/candidate_queue.csv`.

## Leakage controls

Most public versions of this project leak. This one does not:

- The disposition score and all four false-positive flags are excluded —
  they encode the vetting outcome.
- Identifiers and names are never features; `kepid` is only the
  cross-validation grouping key.
- Cross-validation is grouped by host star, so planets in the same system
  never straddle train and test folds.
- Imputation/scaling are fitted inside each training fold.
- Candidates never enter training, calibration, or model selection.
- Tests enforce the banned-column list, group disjointness, and candidate
  exclusion (`tests/test_leakage.py`).

One honest caveat: some inputs are vetting diagnostics computed before
disposition (odd-even depth significance, multiple/single-event statistics,
KOI multiplicity). They are legitimate pre-disposition measurements, but
they sit close to the vetting process, which is part of why separation is
strong. The slice analysis shows where the model is weak: PR-AUC 0.596 for
model SNR < 10 (prevalence 0.048), 0.801 for radius > 10 Earth radii, and
0.881 for periods over 200 days. See `reports/metrics.json`.

## Method

- Features: transit/orbital/stellar measurements plus row-wise log and
  ratio transforms; see `docs/data-dictionary.md`.
- Models: logistic regression baseline; LightGBM with a small grouped-CV
  hyperparameter search (best: 600 trees, learning rate 0.03, 31 leaves,
  min child samples 40).
- Calibration: isotonic regression fitted on out-of-fold predictions;
  calibration quality assessed with a nested grouped split of the OOF
  predictions so it is not scored on its own fitting data.
- Explanations: grouped-fold permutation importance (top drivers:
  multiple-event statistic, duration/period ratio, KOI multiplicity,
  planet radius) and per-candidate occlusion contributions in the app.

![Precision-recall](reports/figures/precision_recall.png)
![Calibration](reports/figures/calibration.png)
![Precision at review capacity](reports/figures/precision_at_k.png)
![Permutation importance](reports/figures/permutation_importance.png)
![Score distributions](reports/figures/score_distributions.png)

Phase-folded light-curve case studies (confirmed vs hard false positive vs
marginal candidate) can be generated from MAST with
`scripts/make_lightcurves.py` (requires `lightkurve`, installed separately);
they are not included in this snapshot because the MAST archive was
unreachable from the build environment. The app displays them when present
and works without live archive calls.

## Run it

On a Mac, follow `RUN_ON_MAC.md` for exact step-by-step Terminal commands
(Python 3.12+ required). In short:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/run_pipeline.py            # uses existing snapshot
.venv/bin/python scripts/run_pipeline.py --force-download
.venv/bin/python -m pytest tests/ -q
.venv/bin/streamlit run app.py
```

Docker:

```bash
docker build -t kepler-candidate-triage .
docker run -p 8501:8501 kepler-candidate-triage
```

## Layout

- `src/kepler_triage/` — download, features, metrics, training
- `scripts/run_pipeline.py` — reproducible end-to-end pipeline
- `scripts/make_lightcurves.py` — MAST light-curve case studies
- `app.py` — Streamlit explorer (queue, candidate detail, methods)
- `reports/metrics.json`, `reports/figures/`, `reports/model-card.md`
- `data/processed/` — ranked candidate queue, labelled OOF predictions
- `models/model_bundle.joblib` — final model + calibrator
- `tests/` — leakage guards and artifact schema checks
- `docs/data-dictionary.md`

## How this compares to published Kepler classifiers

| System | Approach / inputs | Key metrics | Notes |
|---|---|---|---|
| **This project** | LightGBM on cumulative KOI table features; host-star-grouped out-of-fold | PR-AUC 0.976, ROC-AUC 0.987, precision@100 1.00, calibrated ECE 0.004 | Ranks the 1,977 unresolved candidates as a review queue; no validation claim |
| ExoMiner V1.2 (Valizadegan et al. 2023) | Deep learning on the full diagnostic tests, TCE-level | PR-AUC 0.997, ROC-AUC 0.999, precision 0.978 / recall 0.980 | State of the art; the original ExoMiner (2022) reached recall 0.936 at a fixed 99% precision (vs 0.763 for the best prior classifier) and validated 301 new exoplanets |
| AstroNet (Shallue & Vanderburg 2018) | CNN on raw light curves | Accuracy 0.960, ROC-AUC 0.988, precision 0.93 / recall 0.95 | Works from raw photometry, a harder input than tabular features |
| Robovetter (Coughlin et al. 2017) | Rule-based vetting | ROC-AUC 0.974, accuracy 0.974 | Metrics measured on AstroNet's test set by Shallue & Vanderburg (2018) |
| Autovetter (McCauliff et al. 2015) | Random forest, 114 pipeline attributes, 3-class TCE | ~0.97 per-class accuracy (PC 0.971, AFP 0.976, NTP 0.968) | Three-way TCE classification, not a binary ranking |
| Malik et al. (2022) | LightGBM on light-curve features | ROC-AUC 0.948, precision 0.82 / recall 0.96 | Closest published LightGBM comparison on Kepler data |

These numbers are **not head-to-head**: the published systems were
evaluated on different data releases (DR24/DR25 threshold-crossing events
vs the cumulative KOI table used here), with different label definitions
and test sets, and input difficulty differs — classifying raw photometry
is harder than classifying curated table features. Read the table as
league placement, not a ranking. Evaluation protocol matters as much as
the model: one cumulative-KOI random-forest study reports 98.96% accuracy,
99.55% precision and 97.21% recall — scored on its own training set. This
project's credibility edge is the opposite choice: cross-validation
grouped by host star and the leakage columns (disposition score,
false-positive flags) banned outright, which many public KOI projects
omit. On that footing it sits above the Robovetter/Autovetter-era systems
and the published LightGBM baseline, level with AstroNet on ROC-AUC, and
below ExoMiner, which solves a harder TCE-level validation problem.

Sources: [ExoMiner (2022)](https://arxiv.org/abs/2111.10009);
[ExoMiner multiplicity boost / V1.2 (2023)](https://arxiv.org/pdf/2305.02470);
[AstroNet (2018)](https://iopscience.iop.org/article/10.3847/1538-3881/aa9e09);
[Malik et al. (2022)](https://arxiv.org/pdf/2011.14135).

## Limitations

Archive labels change between releases; results are tied to the recorded
snapshot. Labels reflect vetting outcomes and their selection effects —
strong signals are easier to confirm. Probabilities are calibrated on
Kepler KOIs and need revalidation before use on other surveys. See
`reports/model-card.md`.
