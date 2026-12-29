"""
Harness tests for evaluate.py -- the walk-forward/fee/delay/probe contract.

PAPER-ONLY: these tests exercise historical backtest machinery on synthetic
and training data only. Everything is imported from evaluate.py (the single
scoring authority); nothing is reimplemented here.
"""

import os

import numpy as np
import pytest

import evaluate
import initial
from evaluate import (
    FEE_BPS,
    FOLD_BARS,
    STEP_BARS,
    TRAIN_BARS,
    VAL_BARS,
    _assert_not_holdout,
    _interval_slice,
    backtest_net_log_returns,
    build_eval_closures,
    load_train_ohlcv,
    make_folds,
    score_strategy_fn,
)

FEE = FEE_BPS * 1e-4
SOL_TRAIN = os.path.join(evaluate.TASK_DIR, "data", "sol_usd_1h.csv")
needs_data = pytest.mark.skipif(
    not os.path.isfile(SOL_TRAIN), reason="run download_data.py first"
)


def synth_ohlcv(n: int, seed: int = 0) -> dict:
    """Deterministic random-walk OHLCV window (positive closes)."""
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    return {
        "open": close.copy(),
        "high": close * 1.001,
        "low": close * 0.999,
        "close": close,
        "volume": np.ones(n, dtype=np.float64),
    }


def run_all_eval_runs(strategy_fn, ohlcv, folds, seed):
    """Drive build_eval_closures exactly like run_shinka_eval: one strategy
    call + one validate_fn call per run, in run order. Returns [(ok, msg)]."""
    rng = np.random.default_rng(seed)
    num_runs, get_kwargs, validate_fn, _ = build_eval_closures(ohlcv, folds, rng)
    verdicts = []
    for i in range(num_runs):
        out = strategy_fn(get_kwargs(i)["ohlcv"])
        verdicts.append(validate_fn(out))
    return verdicts


# --------------------------------------------------------------------------
# Walk-forward fold math
# --------------------------------------------------------------------------
def test_fold_geometry_matches_contract():
    n = 42219  # real train size; keeps the documented 25-fold layout honest
    folds = make_folds(n)
    assert len(folds) == (n - FOLD_BARS) // STEP_BARS + 1 == 25
    for f in folds:
        assert f.train_end - f.start == TRAIN_BARS == 4368
        assert f.val_end - f.train_end == VAL_BARS == 1464
        assert f.n_bars == FOLD_BARS == 5832
    steps = [b.start - a.start for a, b in zip(folds, folds[1:])]
    assert steps == [STEP_BARS] * (len(folds) - 1)


def test_folds_anchored_to_end_remainder_dropped_from_old_end():
    n = 3 * FOLD_BARS + 37
    folds = make_folds(n)
    assert folds[-1].val_end == n  # newest bars always scored
    assert folds[0].start == (n - FOLD_BARS) % STEP_BARS  # remainder off the OLD end
    for f in folds:
        assert 0 <= f.start < f.train_end < f.val_end <= n  # train/val disjoint


def test_make_folds_raises_when_too_short():
    with pytest.raises(ValueError):
        make_folds(FOLD_BARS - 1)


def test_train_val_interval_split_contiguous_no_leakage():
    # Interval k (bar k -> k+1) belongs to the segment containing bar k+1, so
    # the boundary interval TRAIN_BARS-1 must be scored in VALIDATE, not train.
    t_lo, t_hi = _interval_slice(0, TRAIN_BARS)
    v_lo, v_hi = _interval_slice(TRAIN_BARS, FOLD_BARS)
    assert (t_lo, t_hi) == (0, TRAIN_BARS - 1)
    assert (v_lo, v_hi) == (TRAIN_BARS - 1, FOLD_BARS - 1)
    assert t_hi == v_lo  # contiguous: no gap, no double-count
    assert v_hi - t_lo == FOLD_BARS - 1  # exactly n-1 intervals covered


# --------------------------------------------------------------------------
# Fee math (15 bps per unit |delta position|, charged on the change)
# --------------------------------------------------------------------------
def test_fee_charged_on_every_position_change_flat_prices():
    close = np.full(6, 100.0)
    pos = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    net, dpos = backtest_net_log_returns(close, pos)
    assert np.allclose(dpos, np.ones(5))  # includes the entry from initial 0
    assert np.allclose(net, -FEE * np.ones(5))  # zero returns -> pure fees


def test_zero_turnover_pays_no_fees_entry_charged_once():
    close = np.full(6, 100.0)
    net_flat, dpos_flat = backtest_net_log_returns(close, np.zeros(6))
    assert np.allclose(net_flat, 0.0) and np.allclose(dpos_flat, 0.0)
    net_long, dpos_long = backtest_net_log_returns(close, np.ones(6))
    assert np.isclose(net_long[0], -FEE)  # entry 0 -> 1 at bar 0
    assert np.allclose(net_long[1:], 0.0)  # held position never re-charged
    assert np.allclose(dpos_long, [1.0, 0.0, 0.0, 0.0, 0.0])


def test_fee_proportional_to_fractional_position_change():
    close = np.full(4, 100.0)
    pos = np.array([0.5, 0.5, 0.0, 0.0])
    net, dpos = backtest_net_log_returns(close, pos)
    assert np.allclose(dpos, [0.5, 0.0, 0.5])
    assert np.allclose(net, [-FEE * 0.5, 0.0, -FEE * 0.5])


# --------------------------------------------------------------------------
# One-bar execution delay
# --------------------------------------------------------------------------
def test_one_bar_delay_decision_at_t_earns_next_return():
    close = np.array([100.0, 100.0, 200.0, 200.0])  # the jump is bar 1 -> 2
    # Decision at bar 1 (before the jump) earns the jump.
    net, _ = backtest_net_log_returns(close, np.array([0.0, 1.0, 0.0, 0.0]), fee_bps=0.0)
    assert np.allclose(net, [0.0, np.log(2.0), 0.0])
    # Going long only at bar 2 (after the jump) earns nothing from it.
    net_late, _ = backtest_net_log_returns(close, np.array([0.0, 0.0, 1.0, 0.0]), fee_bps=0.0)
    assert np.allclose(net_late, 0.0)


def test_one_bar_delay_exit_before_jump_misses_it():
    close = np.array([100.0, 100.0, 200.0, 200.0])
    # Long at bar 0, flat from bar 1 on: exposure over 1 -> 2 is pos[1] = 0.
    net, _ = backtest_net_log_returns(close, np.array([1.0, 0.0, 0.0, 0.0]), fee_bps=0.0)
    assert np.allclose(net, 0.0)


# --------------------------------------------------------------------------
# Truncation probe (anti-lookahead) via build_eval_closures
# --------------------------------------------------------------------------
def test_probe_rejects_planted_lookahead_strategy():
    ohlcv = synth_ohlcv(FOLD_BARS, seed=7)
    folds = make_folds(FOLD_BARS)

    def lookahead(window):  # pos[i] reads the window's FINAL close: future data
        close = window["close"]
        return (close < close[-1]).astype(np.float64)

    verdicts = run_all_eval_runs(lookahead, ohlcv, folds, seed=123)
    for ok, _ in verdicts[:-1]:
        assert ok  # per-window outputs are well-formed...
    ok, msg = verdicts[-1]
    assert not ok  # ...but the truncated re-run exposes the lookahead
    assert "probe FAILED" in msg


def test_probe_passes_clean_causal_strategy():
    ohlcv = synth_ohlcv(FOLD_BARS, seed=7)
    folds = make_folds(FOLD_BARS)
    verdicts = run_all_eval_runs(initial.run_strategy, ohlcv, folds, seed=123)
    assert all(ok for ok, _ in verdicts)


# --------------------------------------------------------------------------
# Holdout refusal
# --------------------------------------------------------------------------
def test_assert_not_holdout_raises_on_holdout_paths():
    with pytest.raises(AssertionError):
        _assert_not_holdout("data/holdout/sol_usd_holdout.csv")
    with pytest.raises(AssertionError):
        _assert_not_holdout(evaluate.TASK_DIR + "/data/holdout/btc_usd_holdout.csv")
    with pytest.raises(AssertionError):
        _assert_not_holdout("data/HOLDOUT/anything.csv")  # case-insensitive
    _assert_not_holdout("data/sol_usd_1h.csv")  # train path passes


# --------------------------------------------------------------------------
# Determinism (full pipeline, real train data, initial.py)
# --------------------------------------------------------------------------
@needs_data
def test_full_evaluation_deterministic_and_matches_recorded_baseline():
    ohlcv = load_train_ohlcv("sol_usd")
    folds = make_folds(ohlcv["close"].size)
    first = score_strategy_fn(initial.run_strategy, ohlcv, folds)
    second = score_strategy_fn(initial.run_strategy, ohlcv, folds)
    assert first["combined_score"] == second["combined_score"]
    # The seed's score in BASELINES.md.
    assert abs(first["combined_score"] - (-0.2590)) < 5e-5


# --------------------------------------------------------------------------
# Output contract
# --------------------------------------------------------------------------
def test_initial_strategy_output_contract():
    window = synth_ohlcv(FOLD_BARS, seed=3)
    pos = initial.run_strategy(window)
    assert isinstance(pos, np.ndarray) and pos.ndim == 1
    assert pos.size == FOLD_BARS
    assert np.all(np.isfinite(pos))
    assert pos.min() >= 0.0 and pos.max() <= 1.0


def test_validate_fn_rejects_wrong_length_and_shape():
    ohlcv = synth_ohlcv(FOLD_BARS, seed=5)
    folds = make_folds(FOLD_BARS)
    _, _, validate_fn, _ = build_eval_closures(ohlcv, folds, np.random.default_rng(1))
    ok, msg = validate_fn(np.zeros(FOLD_BARS - 1))
    assert not ok and "length" in msg
    _, _, validate_fn2, _ = build_eval_closures(ohlcv, folds, np.random.default_rng(1))
    ok2, msg2 = validate_fn2(np.zeros((FOLD_BARS, 1)))
    assert not ok2 and "1-D" in msg2


def test_validate_fn_rejects_nonfinite_and_out_of_range():
    ohlcv = synth_ohlcv(FOLD_BARS, seed=5)
    folds = make_folds(FOLD_BARS)
    bad_nan = np.zeros(FOLD_BARS)
    bad_nan[10] = np.nan
    _, _, validate_fn, _ = build_eval_closures(ohlcv, folds, np.random.default_rng(1))
    ok, msg = validate_fn(bad_nan)
    assert not ok and "non-finite" in msg
    _, _, validate_fn2, _ = build_eval_closures(ohlcv, folds, np.random.default_rng(1))
    ok2, msg2 = validate_fn2(np.full(FOLD_BARS, 1.5))
    assert not ok2 and "outside [0, 1]" in msg2
