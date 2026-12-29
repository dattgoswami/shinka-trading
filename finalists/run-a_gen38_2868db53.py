"""
initial.py -- evolvable baseline long/flat SOL-USD 1h strategy (ShinkaEvolve seed).

PAPER-ONLY GUARDRAIL (non-negotiable): no wallets, no private keys, no
exchange write APIs, no live order code anywhere in this project. This file
maps historical OHLCV arrays to hypothetical position targets. Nothing else.

Contract (FIXED -- the evaluator depends on it):
    run_strategy(ohlcv: dict) -> np.ndarray
      * ohlcv has keys "open", "high", "low", "close", "volume", each a
        1-D np.float64 array of equal length n (one row per hourly candle,
        ascending time).
      * return a 1-D float array of length n: target position in [0, 1]
        per candle (1 = fully long SOL, 0 = flat; fractional sizes allowed).
      * CAUSALITY: position[i] may use ONLY rows 0..i (trailing windows that
        end at i are fine). The evaluator applies the one-bar execution delay
        itself, and a prefix-truncation probe rejects any lookahead.
      * Must be deterministic: no unseeded randomness (the probe rejects it).
      * NumPy only inside the strategy. Vectorized but causal.

Baseline: SMA(24) / SMA(168) crossover, long when the fast average is above
the slow one, with a volatility filter that goes flat when 24h realized vol
(stdev of hourly log returns) exceeds a threshold. Warmup bars are flat.
"""

import numpy as np


# EVOLVE-BLOCK-START
# Strategy parameters (tunable by evolution).
FAST_WINDOW: int = 12          # fast SMA lookback, hours
SLOW_WINDOW: int = 168         # slow SMA lookback, hours (1 week)
VOL_WINDOW: int = 24           # realized-vol lookback, hours
VOL_THRESHOLD: float = 0.03    # go flat when hourly-return stdev exceeds this


def _trailing_mean(x: np.ndarray, window: int) -> np.ndarray:
    """
    Causal trailing mean: out[i] = mean(x[i-window+1 .. i]).
    out[i] is NaN for i < window-1 (insufficient history).
    Uses only data up to and including index i -- no lookahead.
    """
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return out
    csum = np.cumsum(np.concatenate(([0.0], x)))
    out[window - 1:] = (csum[window:] - csum[:-window]) / float(window)
    return out


def _trailing_std(x: np.ndarray, window: int) -> np.ndarray:
    """
    Causal trailing standard deviation over the last `window` values
    (population std). NaN during warmup. No lookahead.
    """
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return out
    csum = np.cumsum(np.concatenate(([0.0], x)))
    csum2 = np.cumsum(np.concatenate(([0.0], x * x)))
    s1 = csum[window:] - csum[:-window]
    s2 = csum2[window:] - csum2[:-window]
    var = np.maximum(s2 / window - (s1 / window) ** 2, 0.0)
    out[window - 1:] = np.sqrt(var)
    return out


def strategy_core(ohlcv: dict) -> np.ndarray:
    """
    Evolvable core: compute the target position series from OHLCV arrays.
    Keep it causal (row i uses rows 0..i only), deterministic, and finish by
    sanitizing to finite values in [0, 1].
    """
    close = np.asarray(ohlcv["close"], dtype=np.float64)
    n = close.size

    alpha_fast = 2 / (FAST_WINDOW + 1)
    alpha_slow = 2 / (SLOW_WINDOW + 1)

    ema_close = np.zeros_like(close, dtype=np.float64)
    ema_close[0] = close[0]

    for i in range(1, n):
        ema_close[i] = alpha_fast * close[i] + (1 - alpha_fast) * ema_close[i-1]

    fast = _trailing_mean(close, FAST_WINDOW)
    slow = _trailing_mean(ema_close, SLOW_WINDOW)

    # Calculate the percentage difference between EMA and SMA
    diff_ema_sma = 100 * (fast - slow) / fast

    logret = np.zeros(n, dtype=np.float64)
    if n > 1:
        logret[1:] = np.diff(np.log(close))
    vol = _trailing_std(logret, VOL_WINDOW)

    # Long when trend is up AND volatility is acceptable; flat otherwise.
    # NaN comparisons are False, so warmup bars fall through to 0.
    long_signal = fast > slow
    vol_ok = vol <= VOL_THRESHOLD
    pos = np.where(long_signal & vol_ok, 1.0, 0.0)

    # Adjust positions based on the percentage difference
    pos += diff_ema_sma / 100

    # Sanitize: warmup NaNs flat, clamp to the [0, 1] contract.
    pos[~np.isfinite(fast) | ~np.isfinite(slow) | ~np.isfinite(vol)] = 0.0
    pos = np.clip(np.nan_to_num(pos, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return pos
# EVOLVE-BLOCK-END


# This part remains fixed (not evolved): the evaluator calls run_strategy.
def run_strategy(ohlcv: dict) -> np.ndarray:
    """Fixed entry point: cast the evolved core's output to a 1-D float64 array."""
    positions = np.asarray(strategy_core(ohlcv), dtype=np.float64).reshape(-1)
    return positions