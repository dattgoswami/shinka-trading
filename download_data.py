#!/usr/bin/env python3
"""
download_data.py -- fetch the experiment's data from Coinbase.

This is the only script here that touches the public internet.

PAPER-ONLY GUARDRAIL (non-negotiable): no wallets, no private keys, no
exchange write APIs, no live order code. This script performs unauthenticated
GET requests to Coinbase Exchange's PUBLIC market-data candles endpoint only.

What it does
------------
  1. Downloads hourly OHLCV candles for SOL-USD, BTC-USD, ETH-USD from
       GET https://api.exchange.coinbase.com/products/{PRODUCT}/candles
           ?granularity=3600&start=<ISO>&end=<ISO>
     paginating in windows of <= 300 candles per request (API limit), with a
     polite 0.4 s sleep between requests and retry-with-backoff on 429/5xx.
     Coinbase returns rows as [epoch_s, low, high, open, close, volume],
     newest first; this script reorders to time,open,high,low,close,volume
     ascending with ISO-8601 UTC timestamps.
  2. Validates: strictly ascending unique timestamps, no duplicate rows,
     logs every gap > 6 h (Coinbase omits candles for zero-volume/downtime
     hours; small gaps are normal and tolerated).
  3. Writes data/{sol,btc,eth}_usd_1h.csv.
  4. HOLDOUT SPLIT (physical separation): moves the final 90 days into
     data/holdout/{pair}_usd_holdout.csv and REMOVES those rows from the
     training CSVs. evaluate.py never reads the holdout.
  5. Compares every CSV with the sha256 recorded in data/MANIFEST.sha256 when
     the experiment ran. A training mismatch exits 1. A holdout mismatch is
     only reported: Coinbase has since filled in a few missing candles there.

The default --start / --end reproduce the published window. For a new
experiment, pass your own dates and --write-manifest.

Re-runs:
  --pair sol            restrict to one pair (repeatable; default all three)
  --skip-holdout-split  do NOT move the last 90 days; instead, if a holdout
                        file already exists, truncate the fresh train CSV at
                        the EXISTING holdout boundary (keeps the original
                        separation intact). If no holdout exists, the full
                        history is written to the train CSV -- a loud
                        contamination warning is printed.

Dependencies: requests, pandas, numpy.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(TASK_DIR, "data")
HOLDOUT_DIR = os.path.join(DATA_DIR, "holdout")

API_BASE = "https://api.exchange.coinbase.com"
GRANULARITY_S = 3600
MAX_CANDLES_PER_REQ = 300
POLITE_SLEEP_S = 0.4
MAX_RETRIES = 6
REQUEST_TIMEOUT_S = 30
USER_AGENT = "shinka-trading-research/0.1 (paper-only backtest data fetch)"

PAIRS: Dict[str, str] = {
    "sol": "SOL-USD",
    "btc": "BTC-USD",
    "eth": "ETH-USD",
}
DEFAULT_START = "2021-06-01T00:00:00Z"
DEFAULT_END = "2026-07-11T04:00:00Z"  # last candle of the published window
# Coinbase now also returns two stray SOL candles from before trading opened.
# They were not in the original download, so drop them.
FIRST_CANDLE = {"sol": "2021-06-17T16:00:00Z"}
HOLDOUT_DAYS = 90
GAP_WARN_HOURS = 6.0
COLUMNS = ["time", "open", "high", "low", "close", "volume"]


def _iso(ts: dt.datetime) -> str:
    return ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_window(
    session: requests.Session, product: str, start: dt.datetime, end: dt.datetime
) -> List[List[float]]:
    """One paginated request (<= 300 candles) with 429/5xx retry + backoff."""
    url = f"{API_BASE}/products/{product}/candles"
    params = {"granularity": GRANULARITY_S, "start": _iso(start), "end": _iso(end)}
    backoff = 2.0
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(url, params=params, timeout=REQUEST_TIMEOUT_S)
        except requests.RequestException as exc:
            print(f"    network error ({exc}); retry {attempt}/{MAX_RETRIES} "
                  f"in {backoff:.0f}s")
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
            continue
        if resp.status_code == 200:
            data = resp.json()
            if not isinstance(data, list):
                raise RuntimeError(f"Unexpected response for {product}: {data!r:.200}")
            return data
        if resp.status_code == 429:
            print(f"    429 rate-limited; retry {attempt}/{MAX_RETRIES} "
                  f"in {backoff:.0f}s")
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
            continue
        if 500 <= resp.status_code < 600:
            print(f"    {resp.status_code} server error; retry "
                  f"{attempt}/{MAX_RETRIES} in {backoff:.0f}s")
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
            continue
        raise RuntimeError(
            f"{product}: HTTP {resp.status_code}: {resp.text[:300]}"
        )
    raise RuntimeError(f"{product}: giving up after {MAX_RETRIES} retries")


def download_pair(
    product: str, start: dt.datetime, end: dt.datetime
) -> pd.DataFrame:
    """Download [start, end] hourly candles, ascending, deduplicated."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    window = dt.timedelta(seconds=GRANULARITY_S * MAX_CANDLES_PER_REQ)
    rows: List[List[float]] = []
    cursor = start
    n_req = 0
    while cursor < end:
        w_end = min(cursor + window, end)
        batch = fetch_window(session, product, cursor, w_end)
        rows.extend(batch)
        n_req += 1
        if n_req % 20 == 0:
            print(f"    {product}: {n_req} requests, {len(rows)} raw candles, "
                  f"cursor {_iso(cursor)}")
        cursor = w_end
        time.sleep(POLITE_SLEEP_S)

    if not rows:
        raise RuntimeError(f"{product}: no candles returned at all")

    # Coinbase row order: [time, low, high, open, close, volume], newest first.
    raw = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    raw["time"] = pd.to_datetime(raw["time"].astype(np.int64), unit="s", utc=True)
    raw = raw.sort_values("time").drop_duplicates(subset="time", keep="first")
    raw = raw.reset_index(drop=True)
    df = raw[COLUMNS].copy()
    print(f"    {product}: {n_req} requests -> {len(df)} unique candles "
          f"({df['time'].iloc[0]} .. {df['time'].iloc[-1]})")
    return df


def validate_frame(df: pd.DataFrame, label: str) -> Tuple[int, List[str]]:
    """Assert monotonic unique timestamps; return (#gaps>6h, gap descriptions)."""
    t = df["time"]
    if not t.is_monotonic_increasing:
        raise RuntimeError(f"{label}: timestamps not ascending after sort")
    if t.duplicated().any():
        raise RuntimeError(f"{label}: duplicate timestamps survived dedupe")
    if df[["open", "high", "low", "close", "volume"]].isna().any().any():
        raise RuntimeError(f"{label}: NaN values in OHLCV columns")
    if (df["close"] <= 0).any():
        raise RuntimeError(f"{label}: non-positive close prices")
    deltas_h = t.diff().dt.total_seconds().div(3600.0)
    gap_mask = deltas_h > GAP_WARN_HOURS
    gaps = []
    for idx in df.index[gap_mask]:
        gaps.append(
            f"{label}: gap {deltas_h[idx]:.1f}h before {t[idx]} "
            f"(prev {t[idx - 1]})"
        )
    return len(gaps), gaps


def write_csv(df: pd.DataFrame, path: str) -> None:
    out = df.copy()
    out["time"] = out["time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)


def split_holdout(
    df: pd.DataFrame, pair_key: str, skip_split: bool
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], str]:
    """
    Physically separate the final HOLDOUT_DAYS into the holdout frame.
    Returns (train_df, holdout_df_or_None, note).
    """
    holdout_path = os.path.join(HOLDOUT_DIR, f"{pair_key}_usd_holdout.csv")
    if skip_split:
        if os.path.isfile(holdout_path):
            existing = pd.read_csv(holdout_path)
            boundary = pd.to_datetime(existing["time"], utc=True).min()
            train_df = df[df["time"] < boundary].copy()
            note = (f"kept EXISTING holdout boundary {boundary}; "
                    f"train truncated to {len(train_df)} rows; holdout file untouched")
            return train_df, None, note
        note = ("WARNING: --skip-holdout-split with NO existing holdout file: "
                "train CSV contains the full history INCLUDING the would-be "
                "holdout window. Do NOT run evolution against this file until "
                "a split exists.")
        return df.copy(), None, note

    cutoff = df["time"].iloc[-1] - dt.timedelta(days=HOLDOUT_DAYS)
    train_df = df[df["time"] <= cutoff].copy()
    holdout_df = df[df["time"] > cutoff].copy()
    if len(holdout_df) == 0 or len(train_df) == 0:
        raise RuntimeError(f"{pair_key}: degenerate holdout split at {cutoff}")
    note = (f"split at {cutoff}: {len(train_df)} train rows, "
            f"{len(holdout_df)} holdout rows (physically separated)")
    return train_df, holdout_df, note


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest(pair_keys: List[str]) -> bool:
    """Compare downloaded CSVs with the recorded sha256s. True if train matches."""
    with open(os.path.join(DATA_DIR, "MANIFEST.sha256"), encoding="utf-8") as fh:
        recorded = {rel: sha for sha, rel in (line.split() for line in fh)}
    train_ok = True
    print("\nChecksums against data/MANIFEST.sha256")
    for key in pair_keys:
        for rel in (f"{key}_usd_1h.csv", f"holdout/{key}_usd_holdout.csv"):
            path = os.path.join(DATA_DIR, rel)
            match = os.path.isfile(path) and sha256_file(path) == recorded.get(rel)
            print(f"  {'OK      ' if match else 'DIFFERS '} {rel}")
            if not match and not rel.startswith("holdout/"):
                train_ok = False
    return train_ok


def write_manifest() -> str:
    """sha256 every CSV under data/ (train + holdout), relative paths."""
    entries = []
    for root, _dirs, files in os.walk(DATA_DIR):
        for name in sorted(files):
            if not name.endswith(".csv"):
                continue
            full = os.path.join(root, name)
            rel = os.path.relpath(full, DATA_DIR)
            entries.append(f"{sha256_file(full)}  {rel}")
    manifest_path = os.path.join(DATA_DIR, "MANIFEST.sha256")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(sorted(entries, key=lambda s: s.split("  ", 1)[1])) + "\n")
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download Coinbase public candles (paper-only research data)."
    )
    parser.add_argument(
        "--pair", action="append", choices=sorted(PAIRS.keys()),
        help="Pair key to (re)download; repeatable. Default: all of "
             f"{sorted(PAIRS.keys())}.",
    )
    parser.add_argument(
        "--skip-holdout-split", action="store_true",
        help="Do not move the last 90 days to data/holdout/. If a holdout "
             "file exists, the fresh train CSV is truncated at the existing "
             "holdout boundary instead (separation preserved).",
    )
    parser.add_argument("--start", type=str, default=DEFAULT_START,
                        help=f"ISO start (default {DEFAULT_START})")
    parser.add_argument("--end", type=str, default=DEFAULT_END,
                        help=f"ISO end, on the hour (default {DEFAULT_END})")
    parser.add_argument("--write-manifest", action="store_true",
                        help="Record new checksums instead of checking against "
                             "the published ones. Use for a new experiment.")
    args = parser.parse_args()

    pair_keys = args.pair or sorted(PAIRS.keys())
    start = dt.datetime.fromisoformat(args.start.replace("Z", "+00:00"))
    end = dt.datetime.fromisoformat(args.end.replace("Z", "+00:00"))
    print(f"Downloading {pair_keys} hourly candles {_iso(start)} .. {_iso(end)}")
    print("(public market data; unauthenticated; ~0.4s between requests)")

    summary_rows = []
    all_gaps: List[str] = []
    for key in pair_keys:
        product = PAIRS[key]
        print(f"[{key}] {product}")
        df = download_pair(product, start, end)
        if key in FIRST_CANDLE:
            first = pd.Timestamp(FIRST_CANDLE[key])
            df = df[df["time"] >= first].reset_index(drop=True)
        n_gaps, gaps = validate_frame(df, product)
        all_gaps.extend(gaps)

        train_df, holdout_df, note = split_holdout(df, key, args.skip_holdout_split)
        print(f"    {note}")

        train_path = os.path.join(DATA_DIR, f"{key}_usd_1h.csv")
        write_csv(train_df, train_path)
        holdout_rows = 0
        if holdout_df is not None:
            holdout_path = os.path.join(HOLDOUT_DIR, f"{key}_usd_holdout.csv")
            write_csv(holdout_df, holdout_path)
            holdout_rows = len(holdout_df)
        elif os.path.isfile(os.path.join(HOLDOUT_DIR, f"{key}_usd_holdout.csv")):
            holdout_rows = sum(
                1 for _ in open(os.path.join(HOLDOUT_DIR, f"{key}_usd_holdout.csv"))
            ) - 1

        summary_rows.append({
            "pair": product,
            "train_rows": len(train_df),
            "holdout_rows": holdout_rows,
            "first": str(train_df["time"].iloc[0]),
            "last_train": str(train_df["time"].iloc[-1]),
            "gaps_gt_6h": n_gaps,
        })

    if all_gaps:
        print(f"\nGaps > {GAP_WARN_HOURS:.0f}h detected ({len(all_gaps)}); "
              "logged below (tolerated, folds are bar-indexed):")
        for g in all_gaps:
            print(f"  {g}")

    if args.write_manifest:
        print(f"\nWrote {write_manifest()}")
        train_ok = True
    else:
        train_ok = check_manifest(pair_keys)

    print("\nSummary")
    print(f"{'pair':8} {'train_rows':>10} {'holdout_rows':>12} "
          f"{'gaps>6h':>8}  first .. last_train")
    for r in summary_rows:
        print(f"{r['pair']:8} {r['train_rows']:>10} {r['holdout_rows']:>12} "
              f"{r['gaps_gt_6h']:>8}  {r['first']} .. {r['last_train']}")
    if not train_ok:
        print("\nTraining data differs from the published experiment, so scores "
              "will not match.")
        return 1
    print("\nDone. data/holdout/ is off limits until evolution has finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
