"""Checks on the published artifacts, plus an independent replay of the backtest."""

import glob
import importlib.util
import json
import math
import os
import shutil

import numpy as np
import pytest

import evaluate
from probe_finalists import canary_moved, load_strategy
from test_harness import needs_data, synth_ohlcv

ROOT = evaluate.TASK_DIR
FINALISTS = {"2868db53": -0.0593, "0a10f9d7": -0.2542, "e6bb3994": -0.2572}


def finalist(id8):
    (path,) = glob.glob(os.path.join(ROOT, "finalists", f"*_{id8}.py"))
    return load_strategy(path)


def test_second_engine_agrees_with_the_scoring_engine():
    """Bar-by-bar replay in plain Python, written separately from evaluate.py."""
    ohlcv = synth_ohlcv(2000, seed=7)
    close = ohlcv["close"]
    pos = np.random.default_rng(8).random(close.size)
    equity, book = 1.0, 0.0
    for k in range(close.size - 1):
        cost = evaluate.FEE_BPS * 1e-4 * abs(pos[k] - book)
        book = pos[k]
        equity *= math.exp(book * math.log(close[k + 1] / close[k]) - cost)
    net, _ = evaluate.backtest_net_log_returns(close, pos)
    assert equity == pytest.approx(math.exp(net.sum()), rel=1e-10)


def test_canary_catches_a_strategy_that_reads_the_future():
    ohlcv = synth_ohlcv(3000)

    def reads_a_day_ahead(o):
        close = o["close"]
        ahead = np.concatenate((close[24:], np.full(24, close[-1])))
        return (ahead > close).astype(float)

    def reads_last_price(o):
        return (o["close"] < o["close"][-1] * 0.999).astype(float)

    assert canary_moved(reads_a_day_ahead, ohlcv) > 0
    assert canary_moved(reads_last_price, ohlcv) == 0  # the documented blind spot
    assert canary_moved(finalist("2868db53"), ohlcv) == 0


def test_copy_in_a_results_dir_finds_the_repository(tmp_path):
    """shinka_run executes a copy of evaluate.py from inside results/<run>/."""
    repo = tmp_path / "repo"
    run_dir = repo / "results" / "run-a"
    run_dir.mkdir(parents=True)
    (repo / "download_data.py").write_text("")
    copy = run_dir / "evaluate.py"
    shutil.copy(os.path.join(ROOT, "evaluate.py"), copy)
    spec = importlib.util.spec_from_file_location("evaluate_copy", copy)
    module = importlib.util.module_from_spec(spec)
    # dataclasses looks the module up by name while the class is created
    import sys
    sys.modules["evaluate_copy"] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules["evaluate_copy"]
    assert os.path.samefile(module.TASK_DIR, repo)


@needs_data
@pytest.mark.parametrize("id8, expected", FINALISTS.items())
def test_finalists_reproduce_their_training_scores(id8, expected):
    ohlcv = evaluate.load_train_ohlcv("sol_usd")
    folds = evaluate.make_folds(ohlcv["close"].size)
    score = evaluate.score_strategy_fn(finalist(id8), ohlcv, folds)["combined_score"]
    assert score == pytest.approx(expected, abs=5e-5)


def test_published_holdout_results_support_the_write_up():
    with open(os.path.join(ROOT, "holdout_results.json"), encoding="utf-8") as fh:
        results = json.load(fh)
    rows = results["records"]
    assert len(rows) == 17
    traded = [r for r in rows if r["holdout_trades"] > 0]
    assert all(r["holdout_sharpe_ci_lo"] < 0 < r["holdout_sharpe_ci_hi"] for r in traded)
    # one finalist behaves exactly like the unevolved seed
    by_id = {r["id"]: r for r in rows}
    for key in ("holdout_sharpe", "holdout_return", "holdout_mdd", "holdout_trades"):
        assert by_id["0a10f9d7"][key] == by_id["initial"][key]
    behaviours = {(r["holdout_sharpe"], r["holdout_return"], r["holdout_trades"]) for r in rows}
    assert len(behaviours) == 7
