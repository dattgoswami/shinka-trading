#!/usr/bin/env python3
"""
holdout_eval.py -- one-shot out-of-sample check on evolved strategies.

==========================================================================
  Run this ONCE, by a human, AFTER all evolution runs have finished. It
  reads data/holdout/ -- the 90 days that evaluate.py refuses to touch. Running it during evolution
  (or acting on its numbers to pick/tune strategies and then evolving more)
  burns the holdout and invalidates the experiment. It refuses to run
  without --confirm-holdout for exactly that reason.
==========================================================================

PAPER-ONLY GUARDRAIL (non-negotiable): no wallets, no private keys, no
exchange write APIs, no live order code. Historical OHLCV backtesting only.

What it does
------------
  1. For each --results_dir of a completed shinka run, opens the program
     database (<results_dir>/programs.sqlite; via shinka.utils.
     load_programs_to_df when shinka is importable, plain sqlite3 otherwise)
     and pulls the top-K correct programs by combined_score.
  2. Executes each program's run_strategy on WARMUP + HOLDOUT bars:
     the last `--warmup_bars` train bars are prepended for indicator warmup
     (train data lies strictly before the holdout in time, so this is
     causal), and ONLY the holdout segment is scored.
  3. Uses the exact evaluate.py execution model (one-bar shift, 15 bps).
  4. Writes HOLDOUT.md: per-program train combined_score vs holdout
     Sharpe / total return / max drawdown / trades, a buy-and-hold holdout
     row, and a verdict line:
        EDGE      median top-K holdout Sharpe > buy-hold Sharpe + 0.5
        MARGINAL  median top-K holdout Sharpe > buy-hold Sharpe
        NO-EDGE   otherwise
     This rule is too lenient: it ignores confidence intervals, and the
     unevolved seed alone would earn MARGINAL. It is kept as it ran. See
     RESULTS.md for why the conclusion is NO-EDGE.
     One 90-day window is a necessary check, not sufficient proof; real
     money stays gated on a sustained edge across multiple holdout windows.

Usage:
  python holdout_eval.py --confirm-holdout \
      --results_dir results/run-a [--results_dir results/run-b] [--top_k 5]
  python holdout_eval.py --confirm-holdout --program finalists/*.py
"""

from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import os
import sqlite3
import sys
import tempfile
import traceback
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TASK_DIR)

import evaluate  # noqa: E402  (execution model + metrics; never edits it)

HOLDOUT_CSV = os.path.join(TASK_DIR, "data", "holdout", "sol_usd_holdout.csv")
TRAIN_CSV = os.path.join(TASK_DIR, "data", "sol_usd_1h.csv")

EDGE_MARGIN = 0.5  # Sharpe margin over buy-hold required for "EDGE"


# --------------------------------------------------------------------------
# Program database access
# --------------------------------------------------------------------------
def load_top_programs(results_dir: str, top_k: int) -> List[Dict[str, Any]]:
    """
    Top-K correct programs by combined_score from <results_dir>/programs.sqlite.
    Prefers shinka.utils.load_programs_to_df; falls back to raw sqlite3 so the
    script also works without shinka on the path. Deduplicates identical code.
    """
    rows: List[Dict[str, Any]] = []
    try:
        from shinka.utils import load_programs_to_df  # type: ignore

        df = load_programs_to_df(results_dir, verbose=False)
        if df is None or len(df) == 0:
            return []
        df = df[df["correct"].astype(bool)]
        df = df.sort_values("combined_score", ascending=False)
        for _, r in df.iterrows():
            rows.append({
                "id": str(r["id"]),
                "generation": int(r["generation"]),
                "combined_score": float(r["combined_score"]),
                "code": str(r["code"]),
            })
    except Exception:  # noqa: BLE001  -- fall back to raw sqlite
        db_path = os.path.join(results_dir, "programs.sqlite")
        if not os.path.isfile(db_path):
            print(f"  WARNING: no programs.sqlite in {results_dir}")
            return []
        conn = sqlite3.connect(db_path)
        try:
            cur = conn.execute(
                "SELECT id, generation, combined_score, code, correct "
                "FROM programs WHERE correct = 1 "
                "ORDER BY combined_score DESC"
            )
            for pid, gen, score, code, _correct in cur.fetchall():
                rows.append({
                    "id": str(pid),
                    "generation": int(gen) if gen is not None else -1,
                    "combined_score": float(score) if score is not None else float("nan"),
                    "code": str(code),
                })
        finally:
            conn.close()

    seen_code = set()
    unique: List[Dict[str, Any]] = []
    for r in rows:
        key = hash(r["code"])
        if key in seen_code:
            continue
        seen_code.add(key)
        r["results_dir"] = results_dir
        unique.append(r)
        if len(unique) >= top_k:
            break
    return unique


def exec_program_run_strategy(code: str, ohlcv: Dict[str, np.ndarray]) -> np.ndarray:
    """Write program code to a temp file, import it, call run_strategy."""
    with tempfile.NamedTemporaryFile(
        "w", suffix=".py", prefix="holdout_prog_", delete=False, encoding="utf-8"
    ) as fh:
        fh.write(code)
        tmp_path = fh.name
    try:
        spec = importlib.util.spec_from_file_location("holdout_candidate", tmp_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        pos = np.asarray(module.run_strategy(ohlcv), dtype=np.float64).reshape(-1)
        return pos
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# --------------------------------------------------------------------------
# Holdout scoring
# --------------------------------------------------------------------------
def build_holdout_window(warmup_bars: int) -> tuple[Dict[str, np.ndarray], int]:
    """
    Concatenate the last `warmup_bars` train bars with the full holdout CSV.
    Returns (ohlcv, holdout_start_index). Scoring uses only bars from
    holdout_start_index onward. Warns if the train/holdout seam is not
    contiguous in time.
    """
    train = evaluate.load_ohlcv_csv(TRAIN_CSV)
    holdout = evaluate.load_ohlcv_csv(HOLDOUT_CSV)
    w = min(warmup_bars, train["close"].size)
    ohlcv = {
        k: np.concatenate((train[k][-w:], holdout[k]))
        for k in evaluate.OHLCV_KEYS
    }
    seam_gap_h = (holdout["time_ns"][0] - train["time_ns"][-1]) / 3.6e12
    if not (0 < seam_gap_h <= 6):
        print(f"  WARNING: train->holdout seam gap is {seam_gap_h:.1f} hours")
    return ohlcv, w


def score_on_holdout(
    positions: np.ndarray, close: np.ndarray, holdout_start: int
) -> Dict[str, float]:
    """Backtest full window, report metrics for the holdout segment only."""
    net, dpos = evaluate.backtest_net_log_returns(close, positions)
    return evaluate.segment_metrics(
        net, dpos, positions, holdout_start, close.size
    )


def holdout_net_segment(
    positions: np.ndarray, close: np.ndarray, holdout_start: int
) -> np.ndarray:
    """
    The holdout-segment net log returns that score_on_holdout's metrics are
    computed from -- same execution model, same interval slicing.
    """
    net, _dpos = evaluate.backtest_net_log_returns(close, positions)
    lo, hi = evaluate._interval_slice(holdout_start, close.size)
    return net[lo:hi]


def bootstrap_sharpe_ci(
    seg: np.ndarray, n_boot: int, seed: int, alpha: float = 0.05
) -> tuple[float, float]:
    """
    Percentile-bootstrap CI for the annualized Sharpe of `seg`, resampling
    bars IID with replacement (fixed seed, so the interval is reproducible).

    IID resampling destroys serial dependence, so for autocorrelated hourly
    returns this interval is if anything too NARROW: treat it as a floor on
    the uncertainty, not a full accounting of it.
    """
    if seg.size < 2 or n_boot <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = seg[rng.integers(0, seg.size, size=(n_boot, seg.size))]
    mean = draws.mean(axis=1)
    std = draws.std(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sharpes = np.where(
            std > 1e-12, (mean / std) * evaluate.ANNUALIZER, 0.0
        )
    return (
        float(np.percentile(sharpes, 100 * alpha / 2)),
        float(np.percentile(sharpes, 100 * (1 - alpha / 2))),
    )


def load_survivor_ids(path: Optional[str]) -> set:
    """Full program ids from a survivors.txt (run<TAB>id per line)."""
    if not path or not os.path.isfile(path):
        return set()
    ids = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].strip():
                ids.add(parts[1].strip())
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(
        description="One-shot holdout evaluation of evolved strategies "
        "(paper-only backtest; see module docstring)."
    )
    parser.add_argument(
        "--results_dir", action="append", default=[],
        help="Completed shinka run results dir (repeatable).",
    )
    parser.add_argument("--program", nargs="+", default=[],
                        help="Strategy file(s) to score directly, without a "
                             "results dir.")
    parser.add_argument("--top_k", type=int, default=5,
                        help="Programs per results_dir to test (default 5).")
    parser.add_argument("--warmup_bars", type=int, default=500,
                        help="Train bars prepended for indicator warmup "
                             "(default 500; scored bars are holdout only).")
    parser.add_argument("--out", type=str,
                        default=os.path.join(TASK_DIR, "HOLDOUT.md"),
                        help="Output markdown path (default HOLDOUT.md).")
    parser.add_argument("--control_file", type=str, default="",
                        help="Un-evolved baseline scored alongside the "
                             "evolved programs (e.g. initial.py). Reported "
                             "as a control row; never counted in the median "
                             "that decides the verdict.")
    parser.add_argument("--control_train_score", type=float, default=float("nan"),
                        help="Known train combined_score of --control_file.")
    parser.add_argument("--survivors", type=str, default="",
                        help="survivors.txt (run<TAB>id): marks the "
                             "pre-registered finalists in the output.")
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="Bootstrap resamples for the holdout-Sharpe CI "
                             "(0 disables).")
    parser.add_argument("--bootstrap_seed", type=int, default=12345,
                        help="Seed for the bootstrap RNG (reproducibility).")
    parser.add_argument(
        "--confirm-holdout", action="store_true",
        help="Required. Confirms evolution is fully DONE and a human is "
             "deliberately spending the holdout.",
    )
    args = parser.parse_args()
    if not args.results_dir and not args.program:
        parser.error("pass --results_dir or --program")

    print("=" * 74)
    print("ONE SHOT: this script reads data/holdout/. Run it once, after")
    print("all evolution has finished. Its numbers must never feed back into")
    print("strategy selection or another evolution run on the same holdout.")
    print("=" * 74)
    if not args.confirm_holdout:
        print("Refusing to run: pass --confirm-holdout if evolution is done "
              "and you are deliberately spending the holdout.")
        return 2
    if not os.path.isfile(HOLDOUT_CSV):
        print(f"Missing {HOLDOUT_CSV}. Run download_data.py first.")
        return 1

    ohlcv, holdout_start = build_holdout_window(args.warmup_bars)
    close = ohlcv["close"]
    n = close.size
    print(f"Window: {n} bars ({holdout_start} warmup + {n - holdout_start} holdout)")

    # Buy-and-hold holdout baseline.
    bh_metrics = score_on_holdout(np.ones(n), close, holdout_start)
    bh_lo, bh_hi = bootstrap_sharpe_ci(
        holdout_net_segment(np.ones(n), close, holdout_start),
        args.bootstrap, args.bootstrap_seed,
    )
    print(f"buy_and_hold holdout: sharpe={bh_metrics['sharpe']:.3f} "
          f"[{bh_lo:.3f}, {bh_hi:.3f}] "
          f"return={bh_metrics['total_return']:.4f} mdd={bh_metrics['max_drawdown']:.3f}")

    survivor_ids = load_survivor_ids(args.survivors)

    # (label, programs, is_control): the control is scored on the same holdout
    # in the same single read, but never enters the verdict median.
    groups: List[tuple] = []
    if args.control_file:
        with open(args.control_file, encoding="utf-8") as fh:
            groups.append((
                "(control)",
                [{"id": os.path.splitext(os.path.basename(args.control_file))[0],
                  "generation": -1,
                  "combined_score": args.control_train_score,
                  "code": fh.read()}],
                True,
            ))
    if args.program:
        files = []
        for path in args.program:
            with open(path, encoding="utf-8") as fh:
                files.append({"id": os.path.splitext(os.path.basename(path))[0][-8:],
                              "generation": -1, "combined_score": float("nan"),
                              "code": fh.read()})
        groups.append(("(files)", files, False))
    for rd in args.results_dir:
        groups.append((rd, load_top_programs(rd, args.top_k), False))

    records: List[Dict[str, Any]] = []
    for rd, programs, is_control in groups:
        print(f"{rd}: testing {len(programs)} "
              f"{'control' if is_control else 'top'} program(s)")
        for prog in programs:
            rec: Dict[str, Any] = {
                "results_dir": rd,
                "id": prog["id"][:8],
                "is_control": is_control,
                "survivor": prog["id"] in survivor_ids,
                "generation": prog["generation"],
                "train_score": prog["combined_score"],
            }
            try:
                pos = exec_program_run_strategy(prog["code"], ohlcv)
                if pos.size != n or not np.all(np.isfinite(pos)):
                    raise ValueError(
                        f"invalid positions (len={pos.size}, expected {n})"
                    )
                pos = np.clip(pos, 0.0, 1.0)
                m = score_on_holdout(pos, close, holdout_start)
                ci_lo, ci_hi = bootstrap_sharpe_ci(
                    holdout_net_segment(pos, close, holdout_start),
                    args.bootstrap, args.bootstrap_seed,
                )
                rec.update({
                    "holdout_sharpe": m["sharpe"],
                    "holdout_sharpe_ci_lo": ci_lo,
                    "holdout_sharpe_ci_hi": ci_hi,
                    "holdout_return": m["total_return"],
                    "holdout_mdd": m["max_drawdown"],
                    "holdout_trades": m["n_trades"],
                    "holdout_exposure": m["exposure"],
                    "error": "",
                })
            except Exception as exc:  # noqa: BLE001
                rec.update({
                    "holdout_sharpe": float("nan"),
                    "holdout_sharpe_ci_lo": float("nan"),
                    "holdout_sharpe_ci_hi": float("nan"),
                    "holdout_return": float("nan"),
                    "holdout_mdd": float("nan"),
                    "holdout_trades": float("nan"),
                    "holdout_exposure": float("nan"),
                    "error": f"{type(exc).__name__}: {exc}",
                })
                traceback.print_exc()
            records.append(rec)

    # The control is scored for comparison only -- the verdict median stays
    # exactly what it was: evolved top-K programs.
    ok = [r for r in records if not r["error"] and not r["is_control"]]
    if ok:
        med_sharpe = float(np.median([r["holdout_sharpe"] for r in ok]))
        best_by_train = max(ok, key=lambda r: r["train_score"])
    else:
        med_sharpe = float("nan")
        best_by_train = None

    bh_sharpe = bh_metrics["sharpe"]
    if ok and med_sharpe > bh_sharpe + EDGE_MARGIN:
        verdict = "EDGE"
    elif ok and med_sharpe > bh_sharpe:
        verdict = "MARGINAL"
    else:
        verdict = "NO-EDGE"

    now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# HOLDOUT -- one-shot out-of-sample check",
        "",
        "PAPER-ONLY: hypothetical fee-aware backtest on a 90-day holdout; "
        "not investment advice.",
        "",
        f"Generated: {now}",
        f"Holdout: data/holdout/sol_usd_holdout.csv "
        f"({n - holdout_start} bars scored; {holdout_start} warmup bars from "
        "the train tail, causal), fee "
        f"{evaluate.FEE_BPS} bps, one-bar execution delay.",
        "",
        f"Sharpe CI: {args.bootstrap} IID percentile-bootstrap resamples, "
        f"seed {args.bootstrap_seed} (too narrow if returns autocorrelate).",
        "",
        "| run | program | mark | gen | train combined_score | holdout Sharpe "
        "| Sharpe 95% CI | holdout return | holdout maxDD | trades | error |",
        "|" + "---|" * 11,
    ]
    for r in sorted(records, key=lambda x: -np.nan_to_num(x["train_score"])):
        mark = ("control" if r["is_control"]
                else "survivor" if r["survivor"] else "")
        lines.append(
            f"| {os.path.basename(r['results_dir'])} | {r['id']} | {mark} "
            f"| {r['generation']} | {r['train_score']:.4f} "
            f"| {r['holdout_sharpe']:.3f} "
            f"| [{r['holdout_sharpe_ci_lo']:.3f}, {r['holdout_sharpe_ci_hi']:.3f}] "
            f"| {r['holdout_return']:.4f} "
            f"| {r['holdout_mdd']:.3f} | {r['holdout_trades']:.0f} "
            f"| {r['error']} |"
        )
    lines += [
        f"| (baseline) | buy_and_hold | baseline | - | - | {bh_sharpe:.3f} "
        f"| [{bh_lo:.3f}, {bh_hi:.3f}] "
        f"| {bh_metrics['total_return']:.4f} | {bh_metrics['max_drawdown']:.3f} "
        f"| {bh_metrics['n_trades']:.0f} |  |",
        "",
    ]
    if best_by_train is not None and np.isfinite(best_by_train["train_score"]):
        lines.append(
            f"Best-by-train program {best_by_train['id']}: train "
            f"{best_by_train['train_score']:.4f} -> holdout Sharpe "
            f"{best_by_train['holdout_sharpe']:.3f} "
            f"(buy-hold {bh_sharpe:.3f})."
        )
    lines += [
        "",
        f"VERDICT: {verdict} -- median top-K holdout Sharpe "
        f"{med_sharpe:.3f} vs buy-and-hold {bh_sharpe:.3f} "
        f"(EDGE needs > buy-hold + {EDGE_MARGIN}; MARGINAL needs > buy-hold).",
        "",
        "Caveat: one 90-day window is necessary evidence, not sufficient. "
        "Real-money consideration stays gated on a sustained edge across "
        "multiple, never-reused holdout windows.",
        "",
    ]
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"Wrote {args.out}")
    print(f"VERDICT: {verdict} (median top-K holdout Sharpe {med_sharpe:.3f} "
          f"vs buy-hold {bh_sharpe:.3f})")
    # Machine-readable summary next to the markdown.
    with open(args.out + ".json", "w", encoding="utf-8") as fh:
        json.dump({"verdict": verdict, "median_topk_holdout_sharpe": med_sharpe,
                   "buy_hold_holdout_sharpe": bh_sharpe,
                   "buy_hold_sharpe_ci": [bh_lo, bh_hi],
                   "bootstrap": {"resamples": args.bootstrap,
                                 "seed": args.bootstrap_seed,
                                 "method": "IID percentile bootstrap"},
                   "holdout_bars_scored": int(n - holdout_start),
                   "records": records},
                  fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
