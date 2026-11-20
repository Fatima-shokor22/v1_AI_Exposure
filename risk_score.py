"""
Step 6 - Privacy Risk Score (0-100) and a first check that it means something.

For each test user, combines what the system found WITHOUT looking at the truth:
  text_conf  = how confident the AI was about its location guess (0-1)
  agreement  = does the time zone from the posting times match the time zone
               of the AI's guess?  1.0 if within 1 hour, 0.5 if 2 hours, else 0
Two scores are computed so the contribution of the timing source can be tested:
  risk_text      = 100 * text_conf
  risk_combined  = 100 * (0.8 * text_conf + 0.2 * agreement)
The 0.8 / 0.2 weights are a PROPOSED design choice and are stated as such.

Then the true locations are used (only here, for checking) to ask the key
question of the project: does a higher score really mean the location was
easier to find?  It prints correlation, AUC, and a table by score band.
(Photo/EXIF evidence will be added as a third source once photos are paired.)

Needs (in the folder): text_inference_results.csv, behavioral_results.csv,
                       test_users.csv
Writes: risk_scores.csv

Usage:
    python 06_risk_score.py results
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def circ_diff(a, b):
    return abs((a - b + 12) % 24 - 12)


def band(score):
    return "low (<30)" if score < 30 else ("medium (30-70)" if score <= 70 else "high (>70)")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    folder = Path(sys.argv[1])
    text = pd.read_csv(folder / "text_inference_results.csv")
    if "error" in text.columns:
        text = text[text["error"].isna()]
    beh = pd.read_csv(folder / "behavioral_results.csv")[["user_id", "est_utc_offset"]]
    truth = pd.read_csv(folder / "test_users.csv")[["user_id", "true_lat", "true_lon"]]
    df = text.merge(beh, on="user_id").merge(truth, on="user_id")

    df["text_conf"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0).clip(0, 1)
    pred_lon = pd.to_numeric(df["pred_lon"], errors="coerce")
    text_offset = (pred_lon / 15).round()
    gap = pd.Series([circ_diff(a, b) if pd.notna(a) else 12
                     for a, b in zip(text_offset, df["est_utc_offset"])], index=df.index)
    df["agreement"] = np.where(gap <= 1, 1.0, np.where(gap <= 2, 0.5, 0.0))
    df["risk_text"] = (100 * df["text_conf"]).round(1)
    df["risk_combined"] = (100 * (0.8 * df["text_conf"] + 0.2 * df["agreement"])).round(1)

    # ---- checking against the truth (not used to make the score) ----
    def err(r):
        unknown = str(r.pred_city).strip().lower() in ("unknown", "nan", "none")
        if unknown or pd.isna(r.pred_lat) or pd.isna(r.pred_lon):
            return np.nan
        return haversine_km(float(r.pred_lat), float(r.pred_lon), r.true_lat, r.true_lon)
    df["error_km"] = [err(r) for r in df.itertuples()]
    df["within_50km"] = df["error_km"] <= 50          # NaN counts as a miss
    out = df[["user_id", "pred_city", "pred_state", "text_conf", "agreement",
              "risk_text", "risk_combined", "error_km", "within_50km"]]
    out.to_csv(folder / "risk_scores.csv", index=False)
    print(f"Scored {len(out)} users -> {folder / 'risk_scores.csv'}")

    known = df.dropna(subset=["error_km"])
    for name in ("risk_text", "risk_combined"):
        rho = known[name].corr(-known["error_km"], method="spearman")
        try:
            auc = roc_auc_score(df["within_50km"], df[name])
        except ValueError:
            auc = float("nan")
        print(f"{name:14s} correlation with accuracy: {rho:+.2f}   AUC (found within 50 km): {auc:.2f}")

    df["band"] = df["risk_combined"].map(band)
    print("\nRisk band (combined score) vs what really happened:")
    for b in ("low (<30)", "medium (30-70)", "high (>70)"):
        g = df[df["band"] == b]
        if len(g):
            med = g["error_km"].median()
            print(f"  {b:15s} users: {len(g):2d}   within 50 km: {g['within_50km'].mean() * 100:3.0f}%"
                  f"   median error: {'n/a' if pd.isna(med) else f'{med:.0f} km'}")


if __name__ == "__main__":
    main()