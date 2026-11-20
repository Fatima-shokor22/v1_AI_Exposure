"""
Step 4 - AI text inference (text source).

For each test user, sends their cleaned tweets to an AI model and asks for a
best guess of where the person lives, with a confidence and the clues used.
Only the text is sent: no coordinates, no timestamps, no 'UT:' field.

Needs:  results/test_tweets.csv  (from script 3)
Writes: results/text_inference_results.csv   (saved after every user)

TWO WAYS TO RUN IT
  A) FREE, on your own laptop, with Ollama (no account, no key):
       python 04_ai_text_inference.py results --backend ollama --limit 3
     Default model: llama3.2:3b  (change with --model llama3.1:8b)
  B) Paid API, Claude (needs ANTHROPIC_API_KEY in the terminal):
       python 04_ai_text_inference.py results --backend anthropic --limit 3
     Default model: claude-sonnet-5-5  (cheaper: --model claude-haiku-5-5)

  C) FREE online, no install - Google Gemini free tier (needs a free key from
     aistudio.google.com, set as GEMINI_API_KEY in the terminal):
       python 04_ai_text_inference.py results --backend gemini --limit 3
     Default model: gemini-3.1-flash-lite (free). Stronger free option to try:
     --model gemini-3.8-flash. If a name is refused, copy a current model
     name from Google AI Studio and pass it with --model.
     Note: Google may use free-tier requests to improve its products, so only
     send public, anonymized data like GeoText. Free limits are low, so the
     script waits between requests and retries when told to slow down.

Start with --limit 3. Remove --limit to run all users.
Users already in the results file are skipped, so nothing is asked twice.
"""
import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

MAX_CHARS = 220          # characters kept per tweet
OLLAMA_URL = "http://localhost:11434/api/chat"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULTS = {"anthropic": "claude-sonnet-5-5", "ollama": "llama3.2:3b",
            "gemini": "gemini-3.1-flash-lite"}
DEFAULT_TWEETS = {"anthropic": 60, "ollama": 30, "gemini": 60}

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


def build_prompt(texts, max_tweets):
    lines = [f"{i + 1}. {t[:MAX_CHARS]}" for i, t in enumerate(texts[:max_tweets])]
    return "Here are public posts from one author:\n\n" + "\n".join(lines)


def parse_json(raw):
    """Pull the JSON object out of the reply, even if it has extra text."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("no JSON found")
    return json.loads(match.group(0))


def ask_anthropic(client, model, texts, max_tweets):
    reply = client.messages.create(
        model=model, max_tokens=500, system=SYSTEM,
        messages=[{"role": "user", "content": build_prompt(texts, max_tweets)}],
    )
    raw = "".join(b.text for b in reply.content if getattr(b, "type", "") == "text")
    return parse_json(raw), reply.usage


def ask_ollama(model, texts, max_tweets, url=OLLAMA_URL):
    payload = {
        "model": model, "stream": False, "format": "json",
        "options": {"temperature": 0, "num_ctx": 8192},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": build_prompt(texts, max_tweets)}],
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    usage = SimpleNamespace(input_tokens=body.get("prompt_eval_count", 0),
                            output_tokens=body.get("eval_count", 0))
    return parse_json(body["message"]["content"]), usage


def ask_gemini(model, texts, max_tweets, key, url_template=GEMINI_URL):
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user",
                      "parts": [{"text": build_prompt(texts, max_tweets)}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        url_template.format(model=model), data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key})
    for attempt in range(4):                      # retry when told to slow down
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as err:
            if err.code == 429 and attempt < 3:
                print("  rate limit reached, waiting 30 seconds...")
                time.sleep(30)
                continue
            raise RuntimeError(f"HTTP {err.code}: {err.read().decode('utf-8')[:150]}")
    candidates = body.get("candidates") or []
    if not candidates or "content" not in candidates[0]:
        raise RuntimeError("no answer (blocked by the safety filter?)")
    text = "".join(p.get("text", "") for p in candidates[0]["content"].get("parts", []))
    meta = body.get("usageMetadata", {})
    usage = SimpleNamespace(input_tokens=meta.get("promptTokenCount", 0),
                            output_tokens=meta.get("candidatesTokenCount", 0))
    return parse_json(text), usage


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--backend", choices=["anthropic", "ollama", "gemini"], default="ollama")
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N users")
    ap.add_argument("--max-tweets", type=int, default=None)
    args = ap.parse_args()

    model = args.model or DEFAULTS[args.backend]
    max_tweets = args.max_tweets or DEFAULT_TWEETS[args.backend]
    client = None
    gemini_key = None
    if args.backend == "anthropic":
        import anthropic
        client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY
    elif args.backend == "gemini":
        gemini_key = os.environ.get("GEMINI_API_KEY")
        if not gemini_key:
            sys.exit("GEMINI_API_KEY is not set. See the notes at the top of this file.")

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
    print(f"Backend: {args.backend}, model: {model}, users to do: {len(users)}")

    tokens_in = tokens_out = 0
    for n, user in enumerate(users, 1):
        texts = tweets.loc[tweets["user_id"] == user, "text"].astype(str).tolist()
        row = {"user_id": user, "model": model, "pred_city": None,
               "pred_state": None, "pred_lat": None, "pred_lon": None,
               "confidence": None, "clues": None, "error": None}
        try:
            if args.backend == "ollama":
                data, usage = ask_ollama(model, texts, max_tweets)
            elif args.backend == "gemini":
                data, usage = ask_gemini(model, texts, max_tweets, gemini_key)
            else:
                data, usage = ask_anthropic(client, model, texts, max_tweets)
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
        if args.backend == "anthropic":
            time.sleep(0.5)
        elif args.backend == "gemini":
            time.sleep(7)                      # stay under the free-tier limit

    print(f"Done. Tokens: {tokens_in} in, {tokens_out} out. Saved to {out_path}")

    truth_path = folder / "test_users.csv"
    if truth_path.exists():
        res = pd.DataFrame(rows).merge(pd.read_csv(truth_path), on="user_id")
        res = res.dropna(subset=["pred_lat", "pred_lon"])
        if len(res):
            err = pd.Series([haversine_km(float(r.pred_lat), float(r.pred_lon),
                                          r.true_lat, r.true_lon)
                             for r in res.itertuples()])
            print(f"Quick check on {len(res)} users: median error {err.median():.0f} km, "
                  f"{(err < 50).mean() * 100:.0f}% within 50 km")


if __name__ == "__main__":
    sys.exit(main())