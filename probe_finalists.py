#!/usr/bin/env python3
"""
probe_finalists.py -- anti-lookahead probes on strategy files.

PAPER-ONLY GUARDRAIL (non-negotiable): no wallets, no private keys, no
exchange write APIs, no live order code. Uses training data only.

  1. Prefix truncation: re-score at full length, -500 and -1500 bars. A
     strategy that reads the future swings hard when the future is removed.
     Disqualified if a truncated score beats the full one by > IMPROVE_TOL.
  2. Shuffled-tail canary: shuffle the last CANARY_BARS log returns, leave the
     prefix untouched, and compare positions on the prefix. pos[i] may depend
     only on rows 0..i, so any movement means the strategy read the tail.
     Blind spot: shuffling returns keeps the final close, so a strategy that
     peeks only at the last price passes. evaluate.py's prefix check, which
     every candidate must pass first, does catch that one.

Usage:
  python probe_finalists.py initial.py finalists/*.py
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from typing import Callable, Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evaluate  # noqa: E402

IMPROVE_TOL = 0.35     # combined_score improvement allowed before DQ (probe 1)
CANARY_BARS = 1000     # shuffled-tail length (probe 2)
CANARY_SEED = 20260719 # deterministic shuffle
TRUNCATIONS = (0, 500, 1500)  # bars removed from the end


def load_strategy(path: str) -> Callable:
    """Load run_strategy from a strategy file."""
    spec = importlib.util.spec_from_file_location("probe_candidate", path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_strategy


def truncation_scores(fn: Callable, ohlcv: Dict[str, np.ndarray]) -> List[float]:
    n = ohlcv["close"].size
    scores = []
    for cut in TRUNCATIONS:
        length = n - cut
        window = evaluate.slice_ohlcv(ohlcv, 0, length)
        folds = evaluate.make_folds(length)
        metrics = evaluate.score_strategy_fn(fn, window, folds)
        scores.append(float(metrics["combined_score"]))
    return scores


def shuffled_tail_series(ohlcv: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    n = ohlcv["close"].size
    k = CANARY_BARS
    close = ohlcv["close"]
    rng = np.random.default_rng(CANARY_SEED)
    tail_logret = np.diff(np.log(close[n - k - 1:]))          # k tail returns
    shuffled = tail_logret[rng.permutation(k)]
    new_tail = close[n - k - 1] * np.exp(np.cumsum(shuffled))  # k new closes
    doctored = {key: ohlcv[key].copy() for key in evaluate.OHLCV_KEYS}
    ratio = new_tail / close[n - k:]
    doctored["close"][n - k:] = new_tail
    for key in ("open", "high", "low"):
        doctored[key][n - k:] = ohlcv[key][n - k:] * ratio
    doctored["volume"][n - k:] = ohlcv["volume"][n - k:][rng.permutation(k)]
    return doctored


def canary_moved(fn: Callable, ohlcv: Dict[str, np.ndarray]) -> int:
    n = ohlcv["close"].size
    prefix = n - CANARY_BARS
    base = {k: ohlcv[k].copy() for k in evaluate.OHLCV_KEYS}
    pos_clean = np.asarray(fn(base), dtype=np.float64).reshape(-1)
    pos_doc = np.asarray(fn(shuffled_tail_series(ohlcv)), dtype=np.float64).reshape(-1)
    if pos_clean.size != n or pos_doc.size != n:
        return -1  # malformed output: treated as DQ by caller
    return int(np.sum(~np.isclose(
        pos_clean[:prefix], pos_doc[:prefix],
        atol=evaluate.PROBE_ATOL, rtol=0.0,
    )))


def main() -> int:
    ap = argparse.ArgumentParser(description="anti-lookahead probes (training data only)")
    ap.add_argument("programs", nargs="+", help="strategy files exposing run_strategy")
    args = ap.parse_args()

    ohlcv = evaluate.load_train_ohlcv("sol_usd")
    failed = 0
    print("| strategy | score full | score -500 | score -1500 | canary moved | verdict |")
    print("|---|---|---|---|---|---|")
    for path in args.programs:
        fn = load_strategy(path)
        full, s500, s1500 = truncation_scores(fn, ohlcv)
        moved = canary_moved(fn, ohlcv)
        ok = max(s500, s1500) - full <= IMPROVE_TOL and moved == 0
        failed += not ok
        print(f"| {os.path.basename(path)} | {full:.4f} | {s500:.4f} | {s1500:.4f} "
              f"| {moved} | {'PASS' if ok else 'DQ'} |")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
