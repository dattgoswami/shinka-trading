#!/usr/bin/env python3
"""
baselines.py -- fixed reference strategies through the EXACT evaluate.py
fold/cost machinery. Writes BASELINES.md: the bar evolution must beat.

PAPER-ONLY GUARDRAIL (non-negotiable): no wallets, no private keys, no
exchange write APIs, no live order code. Historical OHLCV backtesting only.

Strategies (all long/flat, causal: pos[i] uses rows 0..i only):
  1. buy_and_hold      -- always fully long.
  2. sma_cross_24_168  -- the initial.py seed (loaded from initial.py itself,
                          so the table always reflects the actual seed file).
  3. momentum_12h      -- long when close > close 12 bars ago.
  4. meanrev_24h       -- long when the z-score of close vs its 24h SMA is
                          below -1 (buy dips), flat otherwise.

Everything (folds, fees, shift, Sharpe, combined_score) is imported from
evaluate.py -- nothing is duplicated, so numbers are directly comparable to
evolution's combined_score.

Usage:
  python baselines.py
"""

from __future__ import annotations

import datetime as _dt
import importlib.util
import os
import sys
from typing import Callable, Dict, List

import numpy as np

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TASK_DIR)

import evaluate  # noqa: E402  (the single scoring authority)


# --------------------------------------------------------------------------
# Baseline strategy definitions
# --------------------------------------------------------------------------
def buy_and_hold(ohlcv: Dict[str, np.ndarray]) -> np.ndarray:
    """Always fully long."""
    return np.ones(ohlcv["close"].size, dtype=np.float64)


def _load_initial_run_strategy() -> Callable[[Dict[str, np.ndarray]], np.ndarray]:
    """Load run_strategy from the task dir's initial.py (the evolution seed)."""
    path = os.path.join(TASK_DIR, "initial.py")
    spec = importlib.util.spec_from_file_location("shinka_trading_initial", path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_strategy


def momentum_12h(ohlcv: Dict[str, np.ndarray]) -> np.ndarray:
    """Long when 12h momentum is positive: close[i] > close[i-12]."""
    close = ohlcv["close"]
    n = close.size
    pos = np.zeros(n, dtype=np.float64)
    if n > 12:
        pos[12:] = (close[12:] > close[:-12]).astype(np.float64)
    return pos


def meanrev_24h(ohlcv: Dict[str, np.ndarray]) -> np.ndarray:
    """
    24h mean-reversion: z = (close - SMA24) / std24 (both trailing, causal);
    long when z < -1.0 (price stretched below its short-term mean), else flat.
    """
    close = ohlcv["close"]
    n = close.size
    w = 24
    sma = np.full(n, np.nan)
    std = np.full(n, np.nan)
    if n >= w:
        csum = np.cumsum(np.concatenate(([0.0], close)))
        csum2 = np.cumsum(np.concatenate(([0.0], close * close)))
        s1 = csum[w:] - csum[:-w]
        s2 = csum2[w:] - csum2[:-w]
        sma[w - 1:] = s1 / w
        std[w - 1:] = np.sqrt(np.maximum(s2 / w - (s1 / w) ** 2, 0.0))
    z = (close - sma) / (std + 1e-12)
    pos = np.where(z < -1.0, 1.0, 0.0)
    pos[~np.isfinite(z)] = 0.0
    return pos.astype(np.float64)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def main() -> int:
    ohlcv = evaluate.load_train_ohlcv("sol_usd")
    n_bars = ohlcv["close"].size
    folds = evaluate.make_folds(n_bars)
    print(f"Train bars: {n_bars}; folds: {len(folds)} "
          f"(train {evaluate.TRAIN_BARS} / validate {evaluate.VAL_BARS} bars, "
          f"step {evaluate.STEP_BARS})")

    strategies: List[tuple] = [
        ("buy_and_hold", buy_and_hold),
        ("sma_cross_24_168 (initial.py)", _load_initial_run_strategy()),
        ("momentum_12h", momentum_12h),
        ("meanrev_24h", meanrev_24h),
    ]

    rows = []
    for name, fn in strategies:
        metrics = evaluate.score_strategy_fn(fn, ohlcv, folds)
        pub = metrics["public"]
        priv = metrics["private"]
        rows.append({
            "name": name,
            "combined_score": metrics["combined_score"],
            "mean_val_sharpe": pub["mean_val_sharpe"],
            "mean_val_total_return": pub["mean_val_total_return"],
            "worst_fold_max_drawdown": pub["worst_fold_max_drawdown"],
            "median_trades_per_fold": pub["median_trades_per_fold"],
            "mean_val_turnover": pub["mean_val_turnover"],
            "mean_val_exposure": pub["mean_val_exposure"],
            "mean_train_sharpe": priv["mean_train_sharpe"],
            "overfit_gap": priv["overfit_gap"],
        })
        print(f"  {name}: combined_score={metrics['combined_score']:.4f} "
              f"mean_val_sharpe={pub['mean_val_sharpe']:.3f}")

    now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# BASELINES -- the bar evolution must beat",
        "",
        "PAPER-ONLY: historical backtest numbers; hypothetical, fee-aware, "
        "not investment advice and not live trading.",
        "",
        f"Generated: {now}",
        f"Data: data/sol_usd_1h.csv ({n_bars} hourly bars, train split only)",
        f"Folds: {len(folds)} walk-forward "
        f"(train {evaluate.TRAIN_BARS} bars / validate {evaluate.VAL_BARS} bars, "
        f"step {evaluate.STEP_BARS}); fee {evaluate.FEE_BPS} bps per unit turnover; "
        "one-bar execution delay.",
        "",
        "| strategy | combined_score | mean val Sharpe | mean val return "
        "| worst fold maxDD | median trades/fold | mean turnover | exposure "
        "| train Sharpe | overfit gap |",
        "|" + "---|" * 10,
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['combined_score']:.4f} "
            f"| {r['mean_val_sharpe']:.3f} | {r['mean_val_total_return']:.4f} "
            f"| {r['worst_fold_max_drawdown']:.3f} "
            f"| {r['median_trades_per_fold']:.0f} | {r['mean_val_turnover']:.2f} "
            f"| {r['mean_val_exposure']:.3f} | {r['mean_train_sharpe']:.3f} "
            f"| {r['overfit_gap']:.3f} |"
        )
    lines += [
        "",
        "combined_score = mean(clipped per-fold validate Sharpe) "
        "- 0.5 * overfit gap - 2.0 low-trade penalty (median trades/fold < 8).",
        "Note: buy_and_hold and low-frequency baselines usually eat the "
        "low-trade penalty by design; compare evolved programs on BOTH "
        "combined_score and mean val Sharpe.",
        "",
    ]
    out_path = os.path.join(TASK_DIR, "BASELINES.md")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
