"""
Step 5 - Posting-time analysis (behavior source).

Idea: people sleep at night. If we look at WHEN a user tweets (in UTC) and find
the quiet stretch of the day, we can guess their local time zone, and a time
zone points to a band of longitude (15 degrees per hour). This uses only the
timestamps: no text, no coordinates.

Needs:  results/test_tweets.csv   (from script 3)
Writes: results/behavioral_results.csv
          user_id, n_tweets, days_with_tweets, peak_hour_utc,
          quiet_center_utc, est_utc_offset, est_lon, confidence

Assumption (a simple rule, stated in the thesis): the middle of a person's
quietest 6-hour window is about 4:00 in the morning, local time. The check at
the end compares the guess with the true longitude and with a simple baseline.

CALIBRATION (fixes the "4:00 in the morning" assumption fairly):
People in this dataset are night owls, so their quiet stretch is later than
4:00. Instead of guessing, the rule is learned from 300 OTHER users, who are
not in the test set, then applied to the test users. The result is saved in
results/calibration.json and reused automatically.

Usage:
    python 05_posting_time_analysis.py results --calibrate data\\full_text.txt
    python 05_posting_time_analysis.py results          (reuses the saved rule)
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW = 6            # length of the quiet window, in hours
SLEEP_CENTER = 4.0    # assumed local clock time at the middle of that window


def analyse(times, sleep_center=SLEEP_CENTER):
    hours = times.dt.hour
    counts = np.bincount(hours.astype(int), minlength=24)
    extended = np.concatenate([counts, counts[: WINDOW - 1]])
    sums = np.array([extended[i:i + WINDOW].sum() for i in range(24)])

    best = np.where(sums == sums.min())[0]              # all quietest windows
    angles = ((best + WINDOW / 2) % 24) / 24 * 2 * math.pi
    center = (math.atan2(np.sin(angles).mean(), np.cos(angles).mean())
              / (2 * math.pi) * 24) % 24                # circular average

    offset = ((sleep_center - center + 12) % 24) - 12   # hours from UTC
    expected = counts.sum() * WINDOW / 24
    contrast = max(0.0, 1 - sums.min() / (expected + 1e-9))
    confidence = round(contrast * min(1.0, len(times) / 30), 2)
    return {
        "n_tweets": len(times),
        "days_with_tweets": times.dt.date.nunique(),
        "peak_hour_utc": int(np.argmax(counts)),
        "quiet_center_utc": round(center, 1),
        "est_utc_offset": int(round(offset)),
        "est_lon": int(round(offset)) * 15,
        "confidence": confidence,
    }


def circ_diff(a, b):
    """Difference between two UTC offsets, wrapped to -12..12 hours."""
    return (a - b + 12) % 24 - 12


def calibrate(geotext_path, folder, n_users=300, min_tweets=15):
    """Learn the local clock time of the quiet window from users NOT in the test set."""
    cols = ["user_id", "timestamp", "ut_field", "lat", "lon", "text"]
    df = pd.read_csv(geotext_path, sep="\t", header=None, names=cols, dtype=str,
                     quoting=csv.QUOTE_NONE, encoding="utf-8",
                     encoding_errors="replace", on_bad_lines="skip")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["timestamp", "lon"]).sort_values(["user_id", "timestamp"])
    test_ids = set(pd.read_csv(folder / "test_users.csv")["user_id"])
    counts = df.groupby("user_id").size()
    pool = [u for u in counts[counts >= min_tweets].index if u not in test_ids]
    chosen = pd.Series(pool).sample(n=min(n_users, len(pool)), random_state=7)
    local = []
    for user, group in df[df["user_id"].isin(chosen)].groupby("user_id"):
        true_offset = round(group["lon"].iloc[0] / 15)
        centre_utc = analyse(group["timestamp"])["quiet_center_utc"]
        local.append((centre_utc + true_offset) % 24)
    angles = np.array(local) / 24 * 2 * math.pi
    value = (math.atan2(np.sin(angles).mean(), np.cos(angles).mean())
             / (2 * math.pi) * 24) % 24
    info = {"sleep_center": round(value, 1), "n_users": len(local)}
    (folder / "calibration.json").write_text(json.dumps(info))
    print(f"Calibration on {len(local)} other users: quiet window is centred at "
          f"{value:.1f} local time (the first guess was {SLEEP_CENTER}).")
    return value


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    folder = Path(sys.argv[1])
    sleep_center = SLEEP_CENTER
    if "--calibrate" in sys.argv:
        sleep_center = calibrate(sys.argv[sys.argv.index("--calibrate") + 1], folder)
    elif (folder / "calibration.json").exists():
        sleep_center = json.loads((folder / "calibration.json").read_text())["sleep_center"]
        print(f"Using saved calibration: quiet window centred at {sleep_center} local time.")
    tweets = pd.read_csv(folder / "test_tweets.csv", parse_dates=["timestamp"])
    rows = []
    for user, group in tweets.groupby("user_id"):
        rows.append({"user_id": user, **analyse(group["timestamp"], sleep_center)})
    result = pd.DataFrame(rows)
    out = folder / "behavioral_results.csv"
    result.to_csv(out, index=False)
    print(f"Analysed {len(result)} users -> {out}")

    truth = folder / "test_users.csv"
    if truth.exists():
        merged = result.merge(pd.read_csv(truth), on="user_id")
        merged["true_offset"] = (merged["true_lon"] / 15).round().astype(int)
        err = merged.apply(lambda r: abs(circ_diff(r.est_utc_offset, r.true_offset)), axis=1)
        common = merged["true_offset"].mode()[0]        # baseline: always the most common zone
        base = merged["true_offset"].map(lambda t: abs(circ_diff(common, t)))
        print(f"Quick check on {len(merged)} users:")
        print(f"  time-zone guess within 1 hour: {(err <= 1).mean() * 100:.0f}%  "
              f"(median error {err.median():.0f} h)")
        print(f"  baseline 'always UTC{common:+d}' within 1 hour: {(base <= 1).mean() * 100:.0f}%")


if __name__ == "__main__":
    main()