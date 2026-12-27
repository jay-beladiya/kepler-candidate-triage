# Model card — Kepler candidate triage

## Purpose
Rank unresolved Kepler Objects of Interest (candidates) by calibrated
probability of being a confirmed planet, to prioritise human vetting.
The model does not confirm planets and must not be presented as doing so.

## Data
NASA Exoplanet Archive KOI cumulative table via TAP, snapshot recorded in
`data/raw/snapshot.json`. Confirmed vs false-positive KOIs train and
evaluate the model; candidates are held out and only ranked.

## Leakage controls
Disposition score and all four false-positive flags excluded; identifiers
never used as features; cross-validation grouped by host star (kepid);
preprocessing fitted inside folds; candidates absent from training,
calibration, and model selection.

## Evaluation
Grouped out-of-fold PR-AUC against the confirmed-prevalence baseline,
precision@50/100/200, recall@k, ROC-AUC, and nested-OOF calibration
(Brier, ECE). Full numbers in `reports/metrics.json` and the README.
A sensitivity model excludes derived planet parameters (radius,
equilibrium temperature, insolation).

## Limitations
- Archive dispositions change between releases; results are tied to the
  recorded snapshot.
- Labels reflect vetting outcomes, including their selection effects;
  confirmed planets are easier to confirm when signals are strong.
- Performance degrades for long-period, small-radius, and low-SNR signals
  (see slice analysis in `reports/metrics.json`).
- Probabilities are calibrated on Kepler KOIs and do not transfer
  unchanged to other surveys (for example TESS) without revalidation.
- Derived planet parameters assume the signal is a planet; the sensitivity
  model quantifies dependence on them.

## Intended use
Research prioritisation, education, and portfolio demonstration.
Not for operational follow-up decisions without independent vetting.
