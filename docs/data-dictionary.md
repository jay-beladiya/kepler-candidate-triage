# Data dictionary

Source: NASA Exoplanet Archive, Kepler Objects of Interest (KOI) cumulative
table, downloaded by script through the TAP service. Snapshot metadata
(date, row counts, SHA-256) lives in `data/raw/snapshot.json`. The raw CSV
is not committed; `python scripts/run_pipeline.py --force-download`
recreates it.

## Labels and identifiers (never features)

| Column | Meaning |
|---|---|
| `koi_disposition` | Archive disposition: CONFIRMED, CANDIDATE, or FALSE POSITIVE. Label source. |
| `koi_pdisposition` | Disposition using Kepler data only. Used only for a disagreement check. |
| `koi_score` | Disposition score. **Excluded — encodes the vetting outcome.** |
| `koi_fpflag_nt/ss/co/ec` | False-positive flags (not transit-like, stellar eclipse, centroid offset, ephemeris contamination). **Excluded — encode the vetting outcome.** |
| `kepid` | Host-star identifier. Used only as the cross-validation grouping key. |
| `kepoi_name`, `kepler_name` | Object names. Display only. |

## Core features (pre-disposition measurements)

| Column | Meaning |
|---|---|
| `koi_period` | Orbital period (days) |
| `koi_duration` | Transit duration (hours) |
| `koi_depth` | Transit depth (ppm) |
| `koi_model_snr` | Transit model signal-to-noise |
| `koi_impact` | Impact parameter |
| `koi_ror` | Planet/star radius ratio |
| `koi_sma` | Semi-major axis (AU) |
| `koi_incl` | Orbital inclination (degrees) |
| `koi_eccen` | Eccentricity |
| `koi_dor` | Planet-star distance over stellar radius |
| `koi_max_mult_ev` | Maximum multiple-event statistic |
| `koi_max_sngle_ev` | Maximum single-event statistic |
| `koi_bin_oedp_sig` | Odd-even depth difference significance |
| `koi_count` | Number of KOIs around the host star |
| `koi_tce_plnt_num` | Planet number within the threshold-crossing event set |
| `koi_steff` | Stellar effective temperature (K) |
| `koi_slogg` | Stellar surface gravity (log cgs) |
| `koi_srad` | Stellar radius (solar radii) |
| `koi_smet` | Stellar metallicity |
| `koi_smass` | Stellar mass (solar masses) |
| `koi_kepmag` | Kepler magnitude |

Columns that are entirely missing in the snapshot (`koi_longp`,
`koi_ingress`, `koi_sage`) are excluded from the feature list.

Engineered row-wise features: `log10_period`, `log10_duration`,
`log10_depth`, `log10_model_snr`, `duration_period_ratio`.

## Derived planet parameters (sensitivity set only)

These assume the signal is a planet, so the sensitivity model excludes them:
`koi_prad` (planet radius, Earth radii), `koi_teq` (equilibrium temperature,
K), `koi_insol` (insolation flux, Earth flux).

## Outputs

| File | Meaning |
|---|---|
| `data/processed/candidate_queue.csv` | Candidates ranked by calibrated probability, with measurements and `feat__*` model inputs |
| `data/processed/labelled_oof.csv` | Labelled KOIs with out-of-fold probabilities for error analysis |
| `reports/metrics.json` | All evaluation metrics, slices, importances, top candidates |
| `models/model_bundle.joblib` | Final model, isotonic calibrator, feature list, training medians |
