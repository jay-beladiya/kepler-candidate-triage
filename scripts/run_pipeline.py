"""Reproducible pipeline: download (if needed) -> train/evaluate -> artifacts."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kepler_triage.config import RAW_CSV
from kepler_triage.download import download_koi
from kepler_triage.train import main as train_main

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-download", action="store_true",
                        help="Re-download the KOI table even if a snapshot exists")
    args = parser.parse_args()
    if args.force_download or not RAW_CSV.exists():
        print("Downloading KOI cumulative table from NASA Exoplanet Archive TAP...")
        print(download_koi())
    else:
        print(f"Using existing snapshot at {RAW_CSV} (use --force-download to refresh)")
    metrics = train_main()
    print(f"Done. Booster={metrics['booster']} "
          f"PR-AUC={metrics['booster_extended_oof']['pr_auc']:.4f} "
          f"(prevalence baseline {metrics['prevalence_confirmed']:.4f})")
