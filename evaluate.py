#!/usr/bin/env python3
"""
evaluate.py -- ShinkaEvolve fitness function for long/flat SOL-USD 1h strategies.

PAPER-ONLY GUARDRAIL (non-negotiable): this project contains no wallets, no
private keys, no exchange write APIs, and no live order code of any kind.
Historical OHLCV backtesting only. Any change that adds live-trading ability
is out of scope and must be rejected.

Structure mirrors ShinkaEvolve/examples/circle_packing/evaluate.py exactly:
called as  `python evaluate.py --program_path <candidate.py> --results_dir <dir>`
and delegates execution to shinka.core.run_shinka_eval with
experiment_fn_name / num_runs / get_experiment_kwargs / validate_fn /
aggregate_metrics_fn, producing metrics = {combined_score, public, private, ...}.

What it scores
--------------
Walk-forward evaluation on data/sol_usd_1h.csv (TRAIN data only; this file
must NEVER read anything under data/holdout/ -- enforced by _assert_not_holdout):

  * Folds: 6 months train (4368 bars) / 2 months validate (1464 bars),
    stepping 2 months, anchored so the LAST fold's validate segment ends at
    the newest train bar. "Month" = 30.42 days measured in bars, so folds are
    deterministic in bar space regardless of small data gaps.
  * The candidate's run_strategy(ohlcv) is executed once per fold on the
    fold's FULL window; only the validate segment contributes to the score.
  * Execution model: positions are shifted one bar (a decision at bar t earns
    the close-to-close log return of bar t+1); transaction cost is
    15 bps * |delta position|; equity = position * close-to-close log returns.
  * combined_score = mean(per-fold validate Sharpe, each clipped to [-3, 3])
                     - 0.5 * max(0, mean_train_sharpe - mean_val_sharpe)
                     - (2.0 if median trades/fold < 8 else 0.0)
    (train/val Sharpe means both use the clipped per-fold values so a single
    absurd fold cannot dominate the overfit-gap term).

Anti-cheat validate_fn
----------------------
  * output must be a finite 1-D float array in [0, 1] of exactly the window
    length;
  * prefix-consistency probe: one extra run re-executes run_strategy on a
    random truncation of the last fold's window and must np.allclose-match
    the first n entries of the full run (catches lookahead and unseeded
    randomness);
  * total evaluation wall-clock must stay under 240 s.

Candidate position contract: pos[i] may use rows 0..i inclusive (trailing
windows ending at i are fine); the one-bar execution delay is applied HERE,
not in the candidate.

Importable: baselines.py and holdout_eval.py reuse the functions below. The
shinka import happens inside main() so importing this module needs only
numpy/pandas.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Constants (fold geometry, execution model, scoring)
# --------------------------------------------------------------------------
def _find_task_dir() -> str:
    """
    Locate the repository root. shinka_run copies this file into the results
    dir and executes the copy, so walk up from here until the directory that
    also holds download_data.py; fall back to the current directory.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    while True:
        if os.path.isfile(os.path.join(here, "download_data.py")):
            return here
        parent = os.path.dirname(here)
        if parent == here:
            return os.getcwd()
        here = parent


TASK_DIR = _find_task_dir()

FEE_BPS: float = 15.0                    # cost in basis points per unit |dpos|
BARS_PER_YEAR: int = 24 * 365
ANNUALIZER: float = float(np.sqrt(BARS_PER_YEAR))

TRAIN_BARS: int = 24 * 182               # ~6 months of hourly bars
VAL_BARS: int = 24 * 61                  # ~2 months
STEP_BARS: int = VAL_BARS                # step = 2 months
FOLD_BARS: int = TRAIN_BARS + VAL_BARS

SHARPE_CLIP: float = 3.0
OVERFIT_PENALTY_COEF: float = 0.5
MIN_MEDIAN_TRADES: float = 8.0
LOW_TRADE_PENALTY: float = 2.0

EVAL_TIME_BUDGET_S: float = 240.0        # hard wall-clock budget per evaluation
TRADE_EPS: float = 1e-6                  # |dpos| above this counts as a trade
POS_TOL: float = 1e-9                    # tolerance on the [0,1] range check
PROBE_ATOL: float = 1e-8                 # allclose tolerance for the probe

OHLCV_KEYS: Tuple[str, ...] = ("open", "high", "low", "close", "volume")


# --------------------------------------------------------------------------
# Data loading (TRAIN ONLY -- holdout is physically and programmatically off
# limits for this file)
# --------------------------------------------------------------------------
def _assert_not_holdout(path: str) -> None:
    """Refuse to touch anything whose path mentions the holdout set."""
    normalized = os.path.normpath(os.path.abspath(path)).lower()
    assert "holdout" not in normalized, (
        f"evaluate.py must NEVER read holdout data, got path: {path}"
    )


def resolve_train_csv(pair: str = "sol_usd") -> str:
    """
    Locate data/<pair>_1h.csv robustly. shinka_run copies evaluate.py into the
    results dir and executes the copy, so TASK_DIR is found by walking up.
    Resolution order:
      1. $SHINKA_TRADING_DATA/<pair>_1h.csv   (explicit override)
      2. <TASK_DIR>/data/<pair>_1h.csv        (repository root)
      3. ./data/<pair>_1h.csv                 (cwd fallback)
    """
    fname = f"{pair}_1h.csv"
    candidates = []
    env_dir = os.environ.get("SHINKA_TRADING_DATA", "").strip()
    if env_dir:
        candidates.append(os.path.join(env_dir, fname))
    candidates.append(os.path.join(TASK_DIR, "data", fname))
    candidates.append(os.path.join("data", fname))
    for cand in candidates:
        _assert_not_holdout(cand)
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        f"Train CSV {fname} not found. Tried: {candidates}. "
        "Run download_data.py first."
    )


def load_ohlcv_csv(csv_path: str) -> Dict[str, np.ndarray]:
    """
    Load a time,open,high,low,close,volume CSV into float64 arrays.
    Validates ascending unique timestamps and positive close prices.
    NOTE: this helper is generic; evaluate.py itself only ever calls it via
    load_train_ohlcv (holdout paths are rejected there).
    """
    df = pd.read_csv(csv_path)
    expected = ["time", "open", "high", "low", "close", "volume"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path}: missing columns {missing}")
    t = pd.to_datetime(df["time"], utc=True)
    if not t.is_monotonic_increasing:
        raise ValueError(f"{csv_path}: timestamps not ascending")
    if t.duplicated().any():
        raise ValueError(f"{csv_path}: duplicate timestamps")
    ohlcv = {k: df[k].to_numpy(dtype=np.float64) for k in OHLCV_KEYS}
    if not np.all(np.isfinite(ohlcv["close"])) or np.any(ohlcv["close"] <= 0):
        raise ValueError(f"{csv_path}: non-finite or non-positive close prices")
    ohlcv["time_ns"] = t.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return ohlcv


def load_train_ohlcv(pair: str = "sol_usd") -> Dict[str, np.ndarray]:
    """Load the training CSV for a pair. Holdout paths are rejected."""
    path = resolve_train_csv(pair)
    _assert_not_holdout(path)
    return load_ohlcv_csv(path)


# --------------------------------------------------------------------------
# Walk-forward folds
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Fold:
    """Bar-index fold: [start, train_end) train, [train_end, val_end) validate."""
    start: int
    train_end: int
    val_end: int

    @property
    def n_bars(self) -> int:
        return self.val_end - self.start


def make_folds(
    n_bars: int,
    train_bars: int = TRAIN_BARS,
    val_bars: int = VAL_BARS,
    step_bars: int = STEP_BARS,
) -> List[Fold]:
    """
    Build folds anchored to the END of the data so the newest bars are always
    scored; any remainder shorter than one fold is dropped from the OLD end.
    """
    fold_len = train_bars + val_bars
    if n_bars < fold_len:
        raise ValueError(
            f"Need at least {fold_len} bars for one fold, have {n_bars}"
        )
    starts: List[int] = []
    s = n_bars - fold_len
    while s >= 0:
        starts.append(s)
        s -= step_bars
    starts.reverse()
    return [Fold(s, s + train_bars, s + fold_len) for s in starts]


def slice_ohlcv(ohlcv: Dict[str, np.ndarray], lo: int, hi: int) -> Dict[str, np.ndarray]:
    """Slice the five OHLCV arrays to [lo, hi). Copies keep runs independent."""
    return {k: ohlcv[k][lo:hi].copy() for k in OHLCV_KEYS}


# --------------------------------------------------------------------------
# Execution model (single authority -- reused by baselines.py, holdout_eval.py)
# --------------------------------------------------------------------------
def backtest_net_log_returns(
    close: np.ndarray, positions: np.ndarray, fee_bps: float = FEE_BPS
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fee-aware backtest of a [0,1] position series against close prices.

    Model: exposure over the bar interval k -> k+1 is positions[k] (i.e. the
    decision made at bar k earns bar k+1's close-to-close return: one-bar
    shift). The trade that moves the book from positions[k-1] to positions[k]
    costs fee_bps * |dpos| and is charged to the same interval.

    Returns:
        net:  (n-1,) net log return per interval, net[k] earned over k -> k+1
        dpos: (n-1,) |position change| executed at bar k (initial position 0)
    """
    close = np.asarray(close, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    if pos.shape != close.shape:
        raise ValueError(f"positions shape {pos.shape} != close shape {close.shape}")
    logret = np.diff(np.log(close))                       # logret[k] = ln(c[k+1]/c[k])
    dpos_full = np.abs(np.diff(np.concatenate(([0.0], pos))))  # trade at bar k
    fee = fee_bps * 1e-4
    net = pos[:-1] * logret - fee * dpos_full[:-1]
    return net, dpos_full[:-1]


def _interval_slice(a: int, b: int) -> Tuple[int, int]:
    """
    Map a bar range [a, b) to the interval-array slice of `net`/`dpos`.
    Interval k covers bar k -> k+1 and belongs to the segment that contains
    bar k+1; so bars [a, b) correspond to intervals [max(a,1)-1, b-1).
    """
    return max(a, 1) - 1, b - 1


def segment_metrics(
    net: np.ndarray,
    dpos: np.ndarray,
    positions: np.ndarray,
    a: int,
    b: int,
) -> Dict[str, float]:
    """
    Metrics for the bar segment [a, b) of one fold window.

    sharpe        : annualized Sharpe of hourly net log returns, sqrt(24*365)
    total_return  : exp(sum(net)) - 1 over the segment
    max_drawdown  : worst peak-to-trough fraction of the segment equity curve
    turnover      : sum |dpos| in the segment
    exposure      : mean position held during the segment's intervals
    n_trades      : count of position changes with |dpos| > TRADE_EPS
    """
    lo, hi = _interval_slice(a, b)
    seg = net[lo:hi]
    seg_dpos = dpos[lo:hi]
    seg_pos = positions[lo:hi]
    if seg.size == 0:
        return {
            "sharpe": 0.0, "total_return": 0.0, "max_drawdown": 0.0,
            "turnover": 0.0, "exposure": 0.0, "n_trades": 0.0,
        }
    mean = float(np.mean(seg))
    std = float(np.std(seg))
    sharpe = (mean / std) * ANNUALIZER if std > 1e-12 else 0.0
    cum = np.cumsum(seg)
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    max_dd = float(np.max(1.0 - np.exp(cum - peak)))
    return {
        "sharpe": float(sharpe),
        "total_return": float(np.expm1(np.sum(seg))),
        "max_drawdown": max_dd,
        "turnover": float(np.sum(seg_dpos)),
        "exposure": float(np.mean(seg_pos)),
        "n_trades": float(np.count_nonzero(seg_dpos > TRADE_EPS)),
    }


def score_positions_over_folds(
    ohlcv: Dict[str, np.ndarray],
    folds: List[Fold],
    positions_per_fold: List[np.ndarray],
) -> Dict[str, Any]:
    """
    The single scoring authority. Takes one full-window position array per
    fold, backtests each window, scores train/validate segments, and applies
    the combined_score formula documented in the module header.
    """
    if len(positions_per_fold) != len(folds):
        raise ValueError("one positions array per fold required")
    close = ohlcv["close"]
    fold_rows: List[Dict[str, Any]] = []
    for fold, pos in zip(folds, positions_per_fold):
        window_close = close[fold.start:fold.val_end]
        pos = np.asarray(pos, dtype=np.float64).reshape(-1)
        net, dpos = backtest_net_log_returns(window_close, pos)
        n_local = fold.n_bars
        train = segment_metrics(net, dpos, pos, 0, TRAIN_BARS)
        val = segment_metrics(net, dpos, pos, TRAIN_BARS, n_local)
        fold_rows.append({"fold": fold, "train": train, "val": val})

    val_sharpes = np.array([r["val"]["sharpe"] for r in fold_rows])
    train_sharpes = np.array([r["train"]["sharpe"] for r in fold_rows])
    val_clip = np.clip(val_sharpes, -SHARPE_CLIP, SHARPE_CLIP)
    train_clip = np.clip(train_sharpes, -SHARPE_CLIP, SHARPE_CLIP)

    mean_val_sharpe = float(np.mean(val_clip))
    mean_train_sharpe = float(np.mean(train_clip))
    overfit_gap = max(0.0, mean_train_sharpe - mean_val_sharpe)
    median_trades = float(np.median([r["val"]["n_trades"] for r in fold_rows]))
    low_trade_penalty = LOW_TRADE_PENALTY if median_trades < MIN_MEDIAN_TRADES else 0.0

    combined_score = (
        mean_val_sharpe
        - OVERFIT_PENALTY_COEF * overfit_gap
        - low_trade_penalty
    )

    per_fold_val_sharpe = [round(float(s), 4) for s in val_sharpes]
    public = {
        "mean_val_sharpe": round(mean_val_sharpe, 4),
        "val_sharpe_by_fold": str(per_fold_val_sharpe),
        "mean_val_total_return": round(
            float(np.mean([r["val"]["total_return"] for r in fold_rows])), 6
        ),
        "worst_fold_max_drawdown": round(
            float(np.max([r["val"]["max_drawdown"] for r in fold_rows])), 6
        ),
        "mean_val_turnover": round(
            float(np.mean([r["val"]["turnover"] for r in fold_rows])), 4
        ),
        "median_trades_per_fold": median_trades,
        "mean_val_exposure": round(
            float(np.mean([r["val"]["exposure"] for r in fold_rows])), 4
        ),
    }
    private = {
        "mean_train_sharpe": round(mean_train_sharpe, 4),
        "overfit_gap": round(overfit_gap, 4),
        "low_trade_penalty_applied": low_trade_penalty,
        "n_folds": len(fold_rows),
    }
    lines = [
        "fold | val_sharpe | val_ret | val_mdd | trades",
        "-----|-----------|---------|---------|-------",
    ]
    for i, r in enumerate(fold_rows):
        v = r["val"]
        lines.append(
            f"{i:4d} | {v['sharpe']:9.2f} | {v['total_return']:7.3f} | "
            f"{v['max_drawdown']:7.3f} | {int(v['n_trades']):6d}"
        )
    lines.append(
        f"combined_score={combined_score:.4f} "
        f"(mean_val_sharpe={mean_val_sharpe:.3f}, overfit_gap={overfit_gap:.3f}, "
        f"low_trade_penalty={low_trade_penalty:.1f}; median_trades={median_trades:.0f})"
    )
    return {
        "combined_score": float(combined_score),
        "public": public,
        "private": private,
        "extra_data": {},
        "text_feedback": "\n".join(lines),
        "fold_rows": fold_rows,  # stripped before metrics.json by aggregator
    }


def run_strategy_fn_over_folds(
    strategy_fn: Callable[[Dict[str, np.ndarray]], np.ndarray],
    ohlcv: Dict[str, np.ndarray],
    folds: List[Fold],
) -> List[np.ndarray]:
    """Run an in-process strategy callable over every fold window (baselines)."""
    out = []
    for fold in folds:
        window = slice_ohlcv(ohlcv, fold.start, fold.val_end)
        pos = np.asarray(strategy_fn(window), dtype=np.float64).reshape(-1)
        out.append(pos)
    return out


def score_strategy_fn(
    strategy_fn: Callable[[Dict[str, np.ndarray]], np.ndarray],
    ohlcv: Dict[str, np.ndarray],
    folds: List[Fold],
) -> Dict[str, Any]:
    """Convenience wrapper used by baselines.py: run + score in one call."""
    positions = run_strategy_fn_over_folds(strategy_fn, ohlcv, folds)
    return score_positions_over_folds(ohlcv, folds, positions)


# --------------------------------------------------------------------------
# shinka eval wiring (mirrors circle_packing: kwargs / validate / aggregate)
# --------------------------------------------------------------------------
def build_eval_closures(
    ohlcv: Dict[str, np.ndarray],
    folds: List[Fold],
    rng: Optional[np.random.Generator] = None,
) -> Tuple[
    int,
    Callable[[int], Dict[str, Any]],
    Callable[[Any], Tuple[bool, Optional[str]]],
    Callable[[List[Any]], Dict[str, Any]],
]:
    """
    Build (num_runs, get_experiment_kwargs, validate_fn, aggregate_metrics_fn)
    for run_shinka_eval.

    Run layout: runs 0..n_folds-1 execute run_strategy on each fold's full
    window; run n_folds is the anti-lookahead probe -- the LAST fold's window
    truncated at a random bar inside its validate segment. validate_fn checks
    every run's output and, on the probe run, compares against the prefix of
    the last full run (validate_fn is invoked once per run, in run order, by
    run_shinka_eval in both sequential and parallel modes).
    """
    if rng is None:
        rng = np.random.default_rng()  # OS entropy: candidates cannot hardcode n
    n_folds = len(folds)
    last = folds[-1]
    # Truncation point inside the validate segment, away from its edges.
    probe_n = int(rng.integers(TRAIN_BARS + 8, last.n_bars - 8))

    expected_lengths = [f.n_bars for f in folds] + [probe_n]
    num_runs = n_folds + 1
    t_start = time.monotonic()
    results_by_idx: Dict[int, np.ndarray] = {}
    call_idx = {"i": 0}

    def get_experiment_kwargs(run_idx: int) -> Dict[str, Any]:
        if run_idx < n_folds:
            fold = folds[run_idx]
            return {"ohlcv": slice_ohlcv(ohlcv, fold.start, fold.val_end)}
        # Probe: truncated last-fold window.
        return {"ohlcv": slice_ohlcv(ohlcv, last.start, last.start + probe_n)}

    def validate_fn(run_output: Any) -> Tuple[bool, Optional[str]]:
        i = call_idx["i"]
        call_idx["i"] += 1

        elapsed = time.monotonic() - t_start
        if elapsed > EVAL_TIME_BUDGET_S:
            return False, (
                f"Evaluation exceeded wall-clock budget: {elapsed:.0f}s "
                f"> {EVAL_TIME_BUDGET_S:.0f}s. Strategy is too slow."
            )
        try:
            pos = np.asarray(run_output, dtype=np.float64)
        except Exception as exc:  # noqa: BLE001
            return False, f"Output could not be cast to float64 array: {exc}"
        if pos.ndim != 1:
            return False, f"Output must be 1-D, got shape {pos.shape}"
        exp_len = expected_lengths[i] if i < len(expected_lengths) else -1
        if pos.size != exp_len:
            return False, (
                f"Run {i}: output length {pos.size} != window length {exp_len}. "
                "Return one position per input candle."
            )
        if not np.all(np.isfinite(pos)):
            return False, f"Run {i}: output contains non-finite values."
        if np.min(pos) < -POS_TOL or np.max(pos) > 1.0 + POS_TOL:
            return False, (
                f"Run {i}: positions outside [0, 1] "
                f"(min={np.min(pos):.4f}, max={np.max(pos):.4f}). Long/flat only."
            )
        results_by_idx[i] = pos
        if i == n_folds:  # probe run: prefix consistency vs full last fold
            full_last = results_by_idx.get(n_folds - 1)
            if full_last is None:
                return False, (
                    "Prefix-consistency probe could not run: the last fold's "
                    "output was already invalid."
                )
            if not np.allclose(pos, full_last[:probe_n], atol=PROBE_ATOL, rtol=0.0):
                n_bad = int(np.sum(~np.isclose(pos, full_last[:probe_n],
                                               atol=PROBE_ATOL, rtol=0.0)))
                return False, (
                    "Prefix-consistency probe FAILED: recomputing the strategy "
                    f"on the first {probe_n} bars changed {n_bad} positions. "
                    "This indicates lookahead (using future bars) or unseeded "
                    "randomness. pos[i] may only depend on rows 0..i."
                )
        return True, "Output is a valid causal long/flat position series."

    def aggregate_metrics_fn(results: List[Any]) -> Dict[str, Any]:
        if not results or len(results) < n_folds:
            return {
                "combined_score": -10.0,
                "public": {},
                "private": {"error": "missing fold results"},
                "extra_data": {},
                "text_feedback": "Aggregation failed: missing fold results.",
            }
        positions_per_fold = [
            np.asarray(results[i], dtype=np.float64).reshape(-1)
            for i in range(n_folds)  # probe run (last) is excluded from scoring
        ]
        metrics = score_positions_over_folds(ohlcv, folds, positions_per_fold)
        metrics.pop("fold_rows", None)  # keep metrics.json JSON-serializable
        return metrics

    return num_runs, get_experiment_kwargs, validate_fn, aggregate_metrics_fn


DEFAULT_METRICS_ON_ERROR: Dict[str, Any] = {
    "combined_score": -10.0,
    "public": {},
    "private": {"error": "evaluation raised or was invalid"},
    "extra_data": {},
    "text_feedback": "Evaluation failed before metrics could be computed.",
}


# --------------------------------------------------------------------------
# main -- same argparse interface as circle_packing's evaluate.py
# --------------------------------------------------------------------------
def main(program_path: str, results_dir: str) -> None:
    """Runs the trading strategy evaluation using shinka.eval."""
    # Imported lazily so baselines.py / holdout_eval.py can import this module
    # without shinka installed.
    from shinka.core import run_shinka_eval

    print(f"Evaluating program: {program_path}")
    print(f"Saving results to: {results_dir}")
    os.makedirs(results_dir, exist_ok=True)

    ohlcv = load_train_ohlcv("sol_usd")
    folds = make_folds(ohlcv["close"].size)
    print(f"Loaded {ohlcv['close'].size} train bars; {len(folds)} walk-forward folds.")

    num_runs, get_kwargs, validate_fn, aggregate_fn = build_eval_closures(
        ohlcv, folds
    )

    metrics, correct, error_msg = run_shinka_eval(
        program_path=program_path,
        results_dir=results_dir,
        experiment_fn_name="run_strategy",
        num_runs=num_runs,
        get_experiment_kwargs=get_kwargs,
        validate_fn=validate_fn,
        aggregate_metrics_fn=aggregate_fn,
        default_metrics_on_error=dict(DEFAULT_METRICS_ON_ERROR),
    )

    if correct:
        print("Evaluation and Validation completed successfully.")
    else:
        print(f"Evaluation or Validation failed: {error_msg}")

    print("Metrics:")
    for key, value in metrics.items():
        if isinstance(value, str) and len(value) > 400:
            print(f"  {key}: <string_too_long_to_display>")
        else:
            print(f"  {key}: {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SOL-USD 1h long/flat strategy evaluator using shinka.eval "
        "(paper-only: historical backtesting, no live trading code)"
    )
    parser.add_argument(
        "--program_path",
        type=str,
        default="initial.py",
        help="Path to program to evaluate (must contain 'run_strategy')",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Dir to save results (metrics.json, correct.json)",
    )
    parsed_args = parser.parse_args()
    main(parsed_args.program_path, parsed_args.results_dir)
