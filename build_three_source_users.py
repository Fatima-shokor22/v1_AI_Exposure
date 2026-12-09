"""
Step 8 - Build simulated users that have ALL THREE sources.

Each simulated user = a real GeoText user (tweets + timestamps) paired with a
real DoxBench photo record (EXIF) taken within RADIUS km of that user's true
location. This is the 'simulated user' defined in Chapter 2: a geotagged photo
and geotagged posts from the same place. The pairing is by region, so the photo
and the user are NOT the same real person. State this in the thesis.

Only the EXIF TABLE (exif.csv) is used, not the images.

Writes into the output folder:
  test_users.csv    user_id, true_lat, true_lon, n_tweets, first_time, last_time
  test_tweets.csv   user_id, timestamp, text            (for scripts 4 and 5)
  photo_pairs.csv   user_id, photo_id, photo_lat, photo_lon, photo_distance_km,
                    make, model, taken_local, utc_offset_text

Usage:
    python 08_build_three_source_users.py data\\full_text.txt data\\exif.csv results_3src [N_USERS] [RADIUS_KM]
"""
import csv
import html
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["user_id", "timestamp", "ut_field", "lat", "lon", "text"]


def dms_to_decimal(s):
    m = re.match(r"\s*(\d+) deg (\d+)' ([\d.]+)\"\s*([NSEW])", str(s))
    if not m:
        return np.nan
    v = int(m[1]) + int(m[2]) / 60 + float(m[3]) / 3600
    return -v if m[4] in "SW" else v


def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"@USER_[0-9a-f]+", "@user", text)
    text = re.sub(r"https?://\S+", "[link]", text)
    return re.sub(r"\s+", " ", text).strip()


def haversine_matrix(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1)[:, None], np.radians(lat2)[None, :]
    dl = np.radians(lon2)[None, :] - np.radians(lon1)[:, None]
    dp = p2 - p1
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    geotext, exif_csv, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    n_users = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    radius = float(sys.argv[5]) if len(sys.argv) > 5 else 50.0
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    ph = pd.read_csv(exif_csv, low_memory=False)
    ph["lat"] = ph["GPSLatitude"].map(dms_to_decimal)
    ph["lon"] = ph["GPSLongitude"].map(dms_to_decimal)
    ph = ph.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    print(f"{len(ph)} photo records with GPS")

    df = pd.read_csv(geotext, sep="\t", header=None, names=COLUMNS, dtype=str,
                     quoting=csv.QUOTE_NONE, encoding="utf-8",
                     encoding_errors="replace", on_bad_lines="skip")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["timestamp", "lat", "lon", "text"])
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0].sort_values(["user_id", "timestamp"])

    first = df.groupby("user_id").first()[["lat", "lon"]]
    counts = df.groupby("user_id").size()
    first = first[counts.reindex(first.index) >= 15]
    dist = haversine_matrix(first["lat"].to_numpy(), first["lon"].to_numpy(),
                            ph["lat"].to_numpy(), ph["lon"].to_numpy())
    near = dist <= radius
    eligible = np.where(near.any(axis=1))[0]
    print(f"{len(eligible)} users have a photo within {radius:.0f} km")
    if len(eligible) == 0:
        sys.exit("No pairs found. Try a larger radius.")

    chosen = rng.choice(eligible, size=min(n_users, len(eligible)), replace=False)
    used, pairs = set(), []
    for ui in chosen:
        options = [j for j in np.where(near[ui])[0] if j not in used] or list(np.where(near[ui])[0])
        pj = int(rng.choice(options))
        used.add(pj)
        pairs.append((first.index[ui], pj, float(dist[ui, pj])))

    ids = [p[0] for p in pairs]
    sub = df[df["user_id"].isin(ids)]
    f = sub.groupby("user_id").first()
    users = pd.DataFrame({
        "user_id": ids,
        "true_lat": f.loc[ids, "lat"].values, "true_lon": f.loc[ids, "lon"].values,
        "n_tweets": sub.groupby("user_id").size().reindex(ids).values,
        "first_time": sub.groupby("user_id")["timestamp"].min().reindex(ids).values,
        "last_time": sub.groupby("user_id")["timestamp"].max().reindex(ids).values,
    })
    users.to_csv(out_dir / "test_users.csv", index=False)
    sub[["user_id", "timestamp", "text"]].to_csv(out_dir / "test_tweets.csv", index=False)

    rows = []
    for uid, pj, d in pairs:
        r = ph.iloc[pj]
        rows.append({"user_id": uid, "photo_id": r["SourceFile"], "photo_lat": r["lat"],
                     "photo_lon": r["lon"], "photo_distance_km": round(d, 1),
                     "make": r.get("Make"), "model": r.get("Model"),
                     "taken_local": r.get("DateTimeOriginal"),
                     "utc_offset_text": r.get("OffsetTimeOriginal")})
    pd.DataFrame(rows).to_csv(out_dir / "photo_pairs.csv", index=False)
    dd = [p[2] for p in pairs]
    print(f"Saved {len(users)} simulated users ({len(set(used))} different photos), "
          f"median photo-to-user distance {np.median(dd):.1f} km -> {out_dir}")


if __name__ == "__main__":
    main()