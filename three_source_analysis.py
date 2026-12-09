"""
Step 9 - The three-source comparison (the main table of the thesis).

Needs, in the folder made by script 8 and filled by scripts 4 and 5:
  text_inference_results.csv, behavioral_results.csv, photo_pairs.csv, test_users.csv

THREE PHOTO CONDITIONS are examined for every user:
  1. EXIF intact          : GPS in the photo -> location read directly.
  2. GPS removed          : the rest of the EXIF stays; its UTC offset gives a time zone.
  3. All EXIF removed     : only text and posting times remain (what script 6 measured).

SCORES (computed without the truth; weights are PROPOSED values):
  text only        = 100 * c
  text + timing    = 100 * (0.8 c + 0.2 a_time)
  text + photo     = 100 * (0.8 c + 0.2 a_photo)
  all three        = 100 * (0.7 c + 0.15 a_time + 0.15 a_photo)
 c = AI confidence; a_* = 1 / 0.5 / 0 when the time zone of that source is within
 1 h / 2 h / more of the time zone implied by the AI's location guess.
Each score is checked: does it predict that the AI guess is within 50 km (AUC)?

Writes: three_source_scores.csv, three_source_summary.csv, charts/*.png

Usage:
    python 09_three_source_analysis.py results_3src
"""
import datetime as dt
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def us_dst(d):
    """US daylight saving: second Sunday of March to first Sunday of November."""
    def nth_sunday(year, month, n):
        first = dt.date(year, month, 1)
        return first + dt.timedelta(days=(6 - first.weekday()) % 7 + 7 * (n - 1))
    return nth_sunday(d.year, 3, 2) <= d < nth_sunday(d.year, 11, 1)


def photo_zone(taken, offset_text):
    """Standard-time UTC offset (hours) implied by the photo's EXIF offset."""
    try:
        sign = -1 if str(offset_text).startswith("-") else 1
        hours = sign * int(str(offset_text)[1:3])
        d = pd.to_datetime(str(taken)[:10], format="%Y:%m:%d").date()
        return hours - (1 if us_dst(d) else 0)
    except Exception:
        return np.nan


def circ_gap(a, b):
    return abs((a - b + 12) % 24 - 12)


def agree(gap):
    return 1.0 if gap <= 1 else (0.5 if gap <= 2 else 0.0)


def boot_auc_ci(y, s, n=1000, seed=1):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        try:
            vals.append(roc_auc_score(y[i], s[i]))
        except ValueError:
            pass
    return np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    folder = Path(sys.argv[1])
    (folder / "charts").mkdir(exist_ok=True)
    text = pd.read_csv(folder / "text_inference_results.csv")
    if "error" in text.columns:
        text = text[text["error"].isna()]
    beh = pd.read_csv(folder / "behavioral_results.csv")[["user_id", "est_utc_offset"]]
    pairs = pd.read_csv(folder / "photo_pairs.csv")
    truth = pd.read_csv(folder / "test_users.csv")[["user_id", "true_lat", "true_lon"]]
    df = text.merge(beh, on="user_id").merge(pairs, on="user_id").merge(truth, on="user_id")

    df["c"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0).clip(0, 1)
    plon = pd.to_numeric(df["pred_lon"], errors="coerce")
    text_zone = (plon / 15).round()
    df["photo_zone"] = [photo_zone(a, b) for a, b in zip(df["taken_local"], df["utc_offset_text"])]
    df["a_time"] = [agree(circ_gap(a, b)) if pd.notna(a) else 0.0 for a, b in zip(text_zone, df["est_utc_offset"])]
    df["a_photo"] = [agree(circ_gap(a, b)) if pd.notna(a) and pd.notna(b) else 0.0
                     for a, b in zip(text_zone, df["photo_zone"])]
    df["s_text"] = 100 * df["c"]
    df["s_text_timing"] = 100 * (0.8 * df["c"] + 0.2 * df["a_time"])
    df["s_text_photo"] = 100 * (0.8 * df["c"] + 0.2 * df["a_photo"])
    df["s_all"] = 100 * (0.7 * df["c"] + 0.15 * df["a_time"] + 0.15 * df["a_photo"])

    def err(r):
        if str(r.pred_city).strip().lower() in ("unknown", "nan", "none") or pd.isna(r.pred_lat):
            return np.nan
        return haversine_km(float(r.pred_lat), float(r.pred_lon), r.true_lat, r.true_lon)
    df["text_error_km"] = [err(r) for r in df.itertuples()]
    df["found_50km"] = (df["text_error_km"] <= 50).astype(int)
    df["photo_gps_error_km"] = df["photo_distance_km"]
    df.drop(columns=["clues"], errors="ignore").to_csv(folder / "three_source_scores.csv", index=False)

    y = df["found_50km"].to_numpy()
    n = len(df)
    print(f"Users with all three sources: {n}")
    print("\nCONDITION 1 - EXIF intact (GPS in the photo):")
    print(f"  location read directly; photo-to-user distance: median "
          f"{df['photo_gps_error_km'].median():.1f} km, max {df['photo_gps_error_km'].max():.1f} km "
          f"(small BY CONSTRUCTION of the pairing); score = 100")
    print("\nCONDITION 2 and 3 - no GPS (text guess is the location):")
    print(f"  AI within 50 km: {y.mean() * 100:.0f}%   median error {df['text_error_km'].median():.0f} km")
    pz = df["photo_zone"].dropna()
    ok = np.mean([circ_gap(a, b) <= 1 for a, b in zip(pz, (df.loc[pz.index, 'true_lon'] / 15).round())]) * 100
    print(f"  photo time zone (from EXIF offset) within 1 h of the truth: {ok:.0f}%  (by construction of the pairing)")

    rows = []
    for key, label in (("s_text", "Text only"), ("s_text_timing", "Text + timing"),
                       ("s_text_photo", "Text + photo time zone"), ("s_all", "All three (no GPS)")):
        s = df[key].to_numpy()
        try:
            auc = roc_auc_score(y, s)
            lo, hi = boot_auc_ci(y, s)
        except ValueError:
            auc = lo = hi = np.nan
        rows.append({"score": label, "AUC": round(auc, 2), "range_low": round(lo, 2), "range_high": round(hi, 2),
                     "mean_score": round(df[key].mean(), 1)})
    summary = pd.DataFrame(rows)
    summary.to_csv(folder / "three_source_summary.csv", index=False)
    print("\nHow well each score predicts that the location guess is right:")
    print(summary.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    pts = summary["AUC"].to_numpy()
    err_bars = [pts - summary["range_low"].to_numpy(), summary["range_high"].to_numpy() - pts]
    colors = ["#1f77b4", "#d95f02", "#7570b3", "#1b9e77"]
    ax.bar(summary["score"], pts, yerr=err_bars, capsize=5, color=colors)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_ylim(0.3, 1.0); ax.set_ylabel("AUC (1 = perfect, 0.5 = chance)")
    ax.set_title(f"What each source adds to the risk score (n = {n} users)")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout(); fig.savefig(folder / "charts" / "5_three_source_auc.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    vals = [100, y.mean() * 100, y.mean() * 100]
    names = ["1. EXIF intact\n(GPS read)", "2. GPS removed,\nrest of EXIF kept", "3. All EXIF removed"]
    bars = ax.bar(names, vals, color=["#d95f02", "#1f77b4", "#1f77b4"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center")
    ax.set_ylim(0, 110); ax.set_ylabel("Users located within 50 km (%)")
    ax.set_title("Exposure under the three photo conditions")
    fig.tight_layout(); fig.savefig(folder / "charts" / "6_photo_conditions.png", dpi=200); plt.close(fig)
    print(f"\nSaved tables and charts in {folder}")


if __name__ == "__main__":
    main()