"""
Step 7 - Experiments, baseline comparison and charts for Chapter 5.

Reads (from the results folder): risk_scores.csv, behavioral_results.csv,
test_users.csv, and the GeoText file (only to build the BASELINE from 300
users who are not in the test set).

Baselines (simple methods the system must beat to be worth anything):
  location baseline : always guess the median location of the 300 other users
  time-zone baseline: always guess the most common time zone of those users

Writes into <folder>/charts/ :
  1_accuracy_curve.png      share of users found within X km: AI text vs baseline
  2_score_bands.png         score band vs share of users really found within 50 km
  3_score_quality.png       how well each score predicts success (AUC, with ranges)
  4_timezone_vs_baseline.png time-zone guess vs baseline
and  summary_table.csv  with the numbers used in the charts.

Usage:
    python 07_experiments_and_charts.py results100 data\\full_text.txt
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

COLORS = {"ai": "#1f77b4", "base": "#9e9e9e", "alt": "#d95f02"}
KM_STEPS = [10, 25, 50, 100, 250, 500, 1000]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_training_users(geotext_path, exclude, n=300, min_tweets=15):
    cols = ["user_id", "timestamp", "ut_field", "lat", "lon", "text"]
    df = pd.read_csv(geotext_path, sep="\t", header=None, names=cols, dtype=str,
                     quoting=csv.QUOTE_NONE, encoding="utf-8",
                     encoding_errors="replace", on_bad_lines="skip")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    counts = df.groupby("user_id").size()
    pool = [u for u in counts[counts >= min_tweets].index if u not in exclude]
    chosen = pd.Series(pool).sample(n=min(n, len(pool)), random_state=7)
    return df[df["user_id"].isin(chosen)].groupby("user_id").first()[["lat", "lon"]]


def boot_ci(values, stat, n=1000, seed=1):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(values), len(values))
        try:
            vals.append(stat(idx))
        except ValueError:
            continue
    return np.percentile(vals, [2.5, 97.5])


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    folder, geotext = Path(sys.argv[1]), sys.argv[2]
    charts = folder / "charts"
    charts.mkdir(exist_ok=True)

    scores = pd.read_csv(folder / "risk_scores.csv")
    truth = pd.read_csv(folder / "test_users.csv")[["user_id", "true_lat", "true_lon"]]
    beh = pd.read_csv(folder / "behavioral_results.csv")[["user_id", "est_utc_offset"]]
    df = scores.merge(truth, on="user_id")
    n = len(df)

    train = load_training_users(geotext, set(truth["user_id"]))
    base_lat, base_lon = train["lat"].median(), train["lon"].median()
    base_zone = int((train["lon"] / 15).round().mode()[0])

    df["ai_err"] = df["error_km"].fillna(np.inf)           # no answer = a miss
    df["base_err"] = [haversine_km(base_lat, base_lon, r.true_lat, r.true_lon)
                      for r in df.itertuples()]

    rows = []
    for name, col in (("AI text", "ai_err"), ("Baseline (median location)", "base_err")):
        e = df[col]
        row = {"method": name, "users": n, "median_error_km": round(float(np.median(e)), 1)}
        for k in KM_STEPS:
            row[f"within_{k}km_%"] = round((e <= k).mean() * 100, 1)
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder / "summary_table.csv", index=False)

    # ---------- chart 1: accuracy curve ----------
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for col, label, c in (("ai_err", "AI reading tweets", COLORS["ai"]),
                          ("base_err", "Baseline (always the same place)", COLORS["base"])):
        ax.plot(KM_STEPS, [(df[col] <= k).mean() * 100 for k in KM_STEPS],
                marker="o", label=label, color=c)
    ax.set_xscale("log")
    ax.set_xticks(KM_STEPS)
    ax.set_xticklabels([str(k) for k in KM_STEPS])
    ax.set_xlabel("Distance from the true location (km, log scale)")
    ax.set_ylabel("Users found within this distance (%)")
    ax.set_title(f"How often the location is found (n = {n} users)")
    ax.set_ylim(0, 100); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(charts / "1_accuracy_curve.png", dpi=200); plt.close(fig)

    # ---------- chart 2: score bands ----------
    order = ["low (<30)", "medium (30-70)", "high (>70)"]
    def band(s): return order[0] if s < 30 else (order[1] if s <= 70 else order[2])
    df["band"] = df["risk_combined"].map(band)
    stats = [(b, (df["band"] == b).sum(),
              (df.loc[df["band"] == b, "ai_err"] <= 50).mean() * 100 if (df["band"] == b).any() else 0)
             for b in order]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar([s[0] for s in stats], [s[2] for s in stats], color=COLORS["ai"])
    for bar, s in zip(bars, stats):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{s[2]:.0f}%\n(n = {s[1]})", ha="center", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Privacy Risk Score band")
    ax.set_ylabel("Users really found within 50 km (%)")
    ax.set_title("Does a higher risk score mean easier to find?")
    fig.tight_layout(); fig.savefig(charts / "2_score_bands.png", dpi=200); plt.close(fig)

    # ---------- chart 3: score quality (AUC with ranges) ----------
    y = (df["ai_err"] <= 50).astype(int).to_numpy()
    aucs = {}
    for name in ("risk_text", "risk_combined"):
        s = df[name].to_numpy()
        point = roc_auc_score(y, s)
        lo, hi = boot_ci(s, lambda idx, s=s: roc_auc_score(y[idx], s[idx]))
        aucs[name] = (point, lo, hi)
    labels = ["Text only", "Text + timing"]
    pts = [aucs["risk_text"][0], aucs["risk_combined"][0]]
    err = [[p - aucs[k][1] for p, k in zip(pts, aucs)], [aucs[k][2] - p for p, k in zip(pts, aucs)]]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.bar(labels, pts, yerr=err, capsize=6, color=[COLORS["ai"], COLORS["alt"]])
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
    ax.text(1.45, 0.505, "chance", ha="right", fontsize=8)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("AUC (1 = perfect, 0.5 = chance)")
    ax.set_title("How well each score predicts a successful location guess")
    fig.tight_layout(); fig.savefig(charts / "3_score_quality.png", dpi=200); plt.close(fig)

    # ---------- chart 4: time zone vs baseline ----------
    tz = beh.merge(truth, on="user_id")
    true_zone = (tz["true_lon"] / 15).round().astype(int)
    gap = lambda a, b: abs((a - b + 12) % 24 - 12)
    ai_tz = np.mean([gap(a, b) <= 1 for a, b in zip(tz["est_utc_offset"], true_zone)]) * 100
    base_tz = np.mean([gap(base_zone, b) <= 1 for b in true_zone]) * 100
    fig, ax = plt.subplots(figsize=(6, 4.2))
    bars = ax.bar(["Posting-time guess", f"Baseline\n(always UTC{base_zone:+d})"],
                  [ai_tz, base_tz], color=[COLORS["alt"], COLORS["base"]])
    for bar, v in zip(bars, [ai_tz, base_tz]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Time zone within 1 hour of the truth (%)")
    ax.set_title(f"Timing source vs a simple guess (n = {len(tz)} users)")
    fig.tight_layout(); fig.savefig(charts / "4_timezone_vs_baseline.png", dpi=200); plt.close(fig)

    # ---------- printed summary ----------
    ai50 = (df["ai_err"] <= 50)
    lo50, hi50 = boot_ci(ai50.to_numpy(), lambda idx: ai50.to_numpy()[idx].mean())
    print(f"Users: {n}   (baseline point: {base_lat:.1f}, {base_lon:.1f}; baseline zone UTC{base_zone:+d})")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nAI found within 50 km: {ai50.mean() * 100:.0f}%  (95% range {lo50 * 100:.0f}-{hi50 * 100:.0f}%)")
    for k, label in (("risk_text", "text only"), ("risk_combined", "text + timing")):
        p, lo, hi = aucs[k]
        print(f"AUC {label:14s}: {p:.2f}  (95% range {lo:.2f}-{hi:.2f})")
    print(f"Time zone within 1 h: guess {ai_tz:.0f}%  vs baseline {base_tz:.0f}%")
    print(f"\nCharts saved in {charts}")


if __name__ == "__main__":
    main()