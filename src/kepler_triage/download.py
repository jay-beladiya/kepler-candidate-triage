"""Download the KOI cumulative table from the NASA Exoplanet Archive TAP service."""
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd
import requests

from .config import LABEL_COLUMN, RAW_CSV, SNAPSHOT_JSON, TAP_QUERY, TAP_URL


def download_koi(timeout: int = 180) -> dict:
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(
        TAP_URL,
        params={"query": TAP_QUERY, "format": "csv"},
        timeout=timeout,
        headers={"User-Agent": "kepler-candidate-triage/0.1 (research project)"},
    )
    response.raise_for_status()
    content = response.content
    if len(content) < 100_000:
        raise RuntimeError(
            f"TAP response suspiciously small ({len(content)} bytes); "
            f"first bytes: {content[:200]!r}"
        )
    RAW_CSV.write_bytes(content)

    df = pd.read_csv(RAW_CSV, low_memory=False)
    if LABEL_COLUMN not in df.columns:
        raise RuntimeError(f"Downloaded table lacks {LABEL_COLUMN}; columns={list(df.columns)[:20]}")
    counts = df[LABEL_COLUMN].value_counts(dropna=False).to_dict()
    snapshot = {
        "source": "NASA Exoplanet Archive, KOI cumulative table (TAP)",
        "tap_url": TAP_URL,
        "query": TAP_QUERY,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "counts_by_disposition": {str(k): int(v) for k, v in counts.items()},
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
        "file": "data/raw/koi_cumulative.csv",
    }
    SNAPSHOT_JSON.write_text(json.dumps(snapshot, indent=2) + "\n")
    return snapshot


if __name__ == "__main__":
    print(json.dumps(download_koi(), indent=2))
