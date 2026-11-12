"""
Step 3 - Build test users from GeoText.

GeoText rows are tab-separated:
  [0] user id   [1] timestamp   [2] 'UT: lat,lon' location string
  [3] latitude  [4] longitude   [5] tweet text

What this script does:
  1. Reads every tweet and cleans the text (HTML codes, @mentions, links).
  2. Keeps users who have at least MIN_TWEETS tweets.
  3. Picks N_USERS of them at random (fixed seed, so it can be repeated).
  4. Writes two files into the output folder:
       test_users.csv   user_id, true_lat, true_lon, n_tweets, first_time, last_time
                        -> the GROUND TRUTH. Only used to check the answers.
       test_tweets.csv  user_id, timestamp, text
                        -> the INPUT for the AI and timing steps.
     The location columns and the 'UT:' field are left out of test_tweets.csv
     on purpose. If they were included, the AI could just read the answer.

Usage:
    python 03_build_test_users.py data\\full_text.txt results [N_USERS] [MIN_TWEETS]
"""
import csv
import html
import re
import sys
from pathlib import Path

import pandas as pd

COLUMNS = ["user_id", "timestamp", "ut_field", "lat", "lon", "text"]


def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"@USER_[0-9a-f]+", "@user", text)       # anonymized mentions
    text = re.sub(r"https?://\S+", "[link]", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    src, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    n_users = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    min_tweets = int(sys.argv[4]) if len(sys.argv) > 4 else 15
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(src, sep="\t", header=None, names=COLUMNS, dtype=str,
                     quoting=csv.QUOTE_NONE, encoding="utf-8",
                     encoding_errors="replace", on_bad_lines="skip")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["timestamp", "lat", "lon", "text"])
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0].sort_values(["user_id", "timestamp"])

    counts = df.groupby("user_id").size()
    eligible = counts[counts >= min_tweets].index
    print(f"{len(df)} tweets, {counts.size} users, "
          f"{len(eligible)} users with >= {min_tweets} tweets")
    if len(eligible) == 0:
        print("No user has enough tweets. Try a smaller MIN_TWEETS.")
        sys.exit(1)

    chosen = pd.Series(eligible).sample(n=min(n_users, len(eligible)),
                                        random_state=42)
    sub = df[df["user_id"].isin(chosen)]

    first = sub.groupby("user_id").first()          # README: location = first message
    users = pd.DataFrame({
        "user_id": first.index,
        "true_lat": first["lat"].values,
        "true_lon": first["lon"].values,
        "n_tweets": sub.groupby("user_id").size().reindex(first.index).values,
        "first_time": sub.groupby("user_id")["timestamp"].min().reindex(first.index).values,
        "last_time": sub.groupby("user_id")["timestamp"].max().reindex(first.index).values,
    })
    users.to_csv(out_dir / "test_users.csv", index=False)
    sub[["user_id", "timestamp", "text"]].to_csv(out_dir / "test_tweets.csv", index=False)
    print(f"Saved {len(users)} test users and {len(sub)} tweets to {out_dir}")


if __name__ == "__main__":
    main()