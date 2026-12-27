from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "koi_cumulative.csv"
SNAPSHOT_JSON = ROOT / "data" / "raw" / "snapshot.json"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
TAP_QUERY = "SELECT * FROM cumulative"

LABEL_COLUMN = "koi_disposition"
GROUP_COLUMN = "kepid"
POSITIVE_LABEL = "CONFIRMED"
NEGATIVE_LABEL = "FALSE POSITIVE"
CANDIDATE_LABEL = "CANDIDATE"

# Columns that encode the vetting outcome or identify the object.
# These must never enter a feature matrix.
BANNED_FEATURE_COLUMNS = {
    "koi_disposition",
    "koi_pdisposition",
    "koi_score",
    "koi_fpflag_nt",
    "koi_fpflag_ss",
    "koi_fpflag_co",
    "koi_fpflag_ec",
    "kepid",
    "kepoi_name",
    "kepler_name",
    "koi_tce_delivname",
    "ra",
    "dec",
}

# Pre-disposition transit / orbital / stellar measurements.
CORE_FEATURES = [
    "koi_period",
    "koi_duration",
    "koi_depth",
    "koi_model_snr",
    "koi_impact",
    "koi_ror",
    "koi_sma",
    "koi_incl",
    "koi_eccen",
    "koi_dor",
    "koi_max_mult_ev",
    "koi_max_sngle_ev",
    "koi_bin_oedp_sig",
    "koi_count",
    "koi_tce_plnt_num",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
    "koi_smet",
    "koi_smass",
    "koi_kepmag",
]

# Derived planet parameters: these assume the signal is a planet, so the
# sensitivity model excludes them.
DERIVED_FEATURES = ["koi_prad", "koi_teq", "koi_insol"]

EXTENDED_FEATURES = CORE_FEATURES + DERIVED_FEATURES

# Deterministic row-wise engineered features (no fitting, no leakage).
ENGINEERED_FEATURES = [
    "log10_period",
    "log10_duration",
    "log10_depth",
    "log10_model_snr",
    "duration_period_ratio",
]

RANDOM_STATE = 42
N_SPLITS = 5
