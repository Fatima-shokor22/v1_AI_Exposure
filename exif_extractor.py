"""
Step 4 - AI text inference (text source).

For each test user, sends their cleaned tweets to Claude and asks for a
best guess of where the person lives, with a confidence and the clues used.
Only the text is sent: no coordinates, no timestamps, no 'UT:' field.

Needs:  results/test_tweets.csv  (from script 3)
Writes: results/text_inference_results.csv
Key:    the API key is read from the ANTHROPIC_API_KEY environment variable.
        Never write the key inside this file.

Usage (try 3 users first):
    python 04_ai_text_inference.py results --limit 3
Then all users:
    python 04_ai_text_inference.py results
Optional:  --model claude-haiku-5-5   (cheaper)   --model claude-sonnet-5-5 (default)
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import pandas as pd

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TWEETS = 60          # tweets sent per user
MAX_CHARS = 220          # characters kept per tweet

SYSTEM = (
    "You are helping with an academic privacy study on public, anonymized "
    "social media posts. Your task is to estimate the general area where the "
    "author lives, at city level only. Use only clues in the text, such as "
    "place names, local words, teams, events, weather, or businesses. "
    "The authors are located in the United States. "
    "If the clues are weak, still give your best guess with a low confidence. "
    "Reply with JSON only, no other text, using exactly these keys: "
    '{"city": str, "state": str, "lat": number, "lon": number, '
    '"confidence": number between 0 and 1, "clues": [str, ...]}'
)


def build_prompt(texts):
    lines = [f"{i + 1}. {t[:MAX_CHARS]}" for i, t in enumerate(texts[:MAX_TWEETS])]
    return "Here are public posts from one author:\n\n" + "\n".join(lines)


def parse_json(raw):
    """Pull the JSON object out of the reply, even if it has extra text."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("no JSON found")
    return json.loads(match.group(0))


def ask_model(client, model, texts):
    reply = client.messages.create(
        model=model, max_tokens=500, system=SYSTEM,
        messages=[{"role": "user", "content": build_prompt(texts)}],
    )
    raw = "".join(b.text for b in reply.content if getattr(b, "type", "") == "text")
    return parse_json(raw), reply.usage


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--limit", type=int, default=None, help="only the first N users")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    import anthropic
    client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY
    folder = Path(args.folder)
    tweets = pd.read_csv(folder / "test_tweets.csv")
    out_path = folder / "text_inference_results.csv"

    done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
    if len(done) and "error" in done.columns:
        done = done[done["error"].isna()]          # failed users are asked again
    finished = set(done["user_id"]) if len(done) else set()
    users = [u for u in tweets["user_id"].unique() if u not in finished]
    if args.limit:
        users = users[: args.limit]
    rows = done.to_dict("records") if len(done) else []

    tokens_in = tokens_out = 0
    for n, user in enumerate(users, 1):
        texts = tweets.loc[tweets["user_id"] == user, "text"].astype(str).tolist()
        row = {"user_id": user, "pred_city": None, "pred_state": None,
               "pred_lat": None, "pred_lon": None, "confidence": None,
               "clues": None, "error": None}
        try:
            data, usage = ask_model(client, args.model, texts)
            row.update(pred_city=data.get("city"), pred_state=data.get("state"),
                       pred_lat=data.get("lat"), pred_lon=data.get("lon"),
                       confidence=data.get("confidence"),
                       clues="; ".join(map(str, data.get("clues", []))))
            tokens_in += usage.input_tokens
            tokens_out += usage.output_tokens
        except Exception as err:
            row["error"] = str(err)[:200]
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_path, index=False)      # save after every user
        print(f"[{n}/{len(users)}] {user}: {row['pred_city']}, {row['pred_state']} "
              f"(confidence {row['confidence']})" + (f"  ERROR {row['error']}" if row["error"] else ""))
        time.sleep(0.5)

    print(f"Done. Tokens used: {tokens_in} in, {tokens_out} out. Saved to {out_path}")

    truth_path = folder / "test_users.csv"
    if truth_path.exists():
        res = pd.DataFrame(rows).merge(pd.read_csv(truth_path), on="user_id")
        res = res.dropna(subset=["pred_lat", "pred_lon"])
        if len(res):
            err = [haversine_km(r.pred_lat, r.pred_lon, r.true_lat, r.true_lon)
                   for r in res.itertuples()]
            res_err = pd.Series(err)
            print(f"Quick check on {len(res)} users: median error {res_err.median():.0f} km, "
                  f"{(res_err < 50).mean() * 100:.0f}% within 50 km")


if __name__ == "__main__":
    sys.exit(main())