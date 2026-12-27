"""Phase-folded light-curve case studies from MAST via Lightkurve.

Picks three real objects from pipeline outputs:
  1. a confirmed planet the model scores highly (clean transit),
  2. a false positive the model scores highly (hard negative),
  3. a mid-ranked candidate (marginal case).
Downloads one Kepler quarter per object, flattens, folds at the KOI
period/epoch, and saves a figure per object. Requires lightkurve
(not in requirements.txt; install separately: pip install lightkurve).
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def pick_objects():
    labelled = pd.read_csv(ROOT / "data" / "processed" / "labelled_oof.csv")
    queue = pd.read_csv(ROOT / "data" / "processed" / "candidate_queue.csv")
    raw = pd.read_csv(ROOT / "data" / "raw" / "koi_cumulative.csv", low_memory=False)
    epoch = raw.set_index("kepoi_name")["koi_time0bk"].to_dict()

    confirmed = labelled[(labelled.y == 1) & labelled.koi_period.between(2, 30)
                         & (labelled.koi_model_snr > 30)] \
        .nlargest(1, "oof_probability_calibrated").iloc[0]
    false_pos = labelled[(labelled.y == 0) & labelled.koi_period.between(0.5, 30)] \
        .nlargest(1, "oof_probability_calibrated").iloc[0]
    mid = queue.iloc[len(queue) // 2]
    picks = []
    for kind, row in [("confirmed", confirmed), ("false_positive", false_pos),
                      ("candidate", mid)]:
        name = str(row["kepoi_name"])
        picks.append({
            "kind": kind, "kepoi_name": name, "kepid": int(row["kepid"]),
            "period_days": float(row["koi_period"]),
            "epoch_bkjd": float(epoch[name]),
            "probability": float(row.get("oof_probability_calibrated",
                                         row.get("probability_confirmed"))),
        })
    return picks


def main():
    import lightkurve as lk
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = ROOT / "reports" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for pick in pick_objects():
        try:
            search = lk.search_lightcurve(f"KIC {pick['kepid']}", mission="Kepler",
                                          cadence="long")
        except Exception as exc:  # network/MAST failures should not lose other picks
            results.append({**pick, "status": f"search failed: {exc}"})
            print(results[-1])
            continue
        if len(search) == 0:
            results.append({**pick, "status": "no light curve found"})
            continue
        try:
            lc = search[0].download().remove_nans().normalize()
        except Exception as exc:
            results.append({**pick, "status": f"download failed: {exc}"})
            print(results[-1])
            continue
        flat = lc.flatten(window_length=401)
        folded = flat.fold(period=pick["period_days"], epoch_time=pick["epoch_bkjd"])
        fig, ax = plt.subplots(figsize=(7, 4.5))
        folded.scatter(ax=ax, s=4, alpha=0.35, label="Phase-folded flux")
        folded.bin(200).scatter(ax=ax, s=18, color="crimson", label="Binned")
        ax.set_xlim(-0.25, 0.25)
        ax.set_title(f"{pick['kepoi_name']} ({pick['kind'].replace('_', ' ')}, "
                     f"P={pick['period_days']:.3f} d, score={pick['probability']:.2f})")
        ax.legend()
        fig.tight_layout()
        path = out_dir / f"lightcurve_{pick['kind']}_{pick['kepoi_name']}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        results.append({**pick, "status": "ok", "figure": str(path.relative_to(ROOT)),
                        "points": int(len(folded))})
        print(results[-1])
    (ROOT / "reports" / "lightcurve_cases.json").write_text(
        json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
