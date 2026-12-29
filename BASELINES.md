# BASELINES -- the bar evolution must beat

PAPER-ONLY: historical backtest numbers; hypothetical, fee-aware, not investment advice and not live trading.

Generated: 2026-07-20 02:34 UTC
Data: data/sol_usd_1h.csv (42219 hourly bars, train split only)
Folds: 25 walk-forward (train 4368 bars / validate 1464 bars, step 1464); fee 15.0 bps per unit turnover; one-bar execution delay.

| strategy | combined_score | mean val Sharpe | mean val return | worst fold maxDD | median trades/fold | mean turnover | exposure | train Sharpe | overfit gap |
|---|---|---|---|---|---|---|---|---|---|
| buy_and_hold | -2.1373 | -0.068 | 0.0991 | 0.708 | 0 | 0.00 | 1.000 | 0.070 | 0.139 |
| sma_cross_24_168 (initial.py) | -0.2590 | -0.062 | 0.0843 | 0.467 | 13 | 14.16 | 0.476 | 0.331 | 0.394 |
| momentum_12h | -1.7312 | -1.731 | -0.2004 | 0.609 | 198 | 198.92 | 0.491 | -2.067 | 0.000 |
| meanrev_24h | -2.2075 | -2.208 | -0.2302 | 0.642 | 162 | 162.36 | 0.267 | -2.314 | 0.000 |

combined_score = mean(clipped per-fold validate Sharpe) - 0.5 * overfit gap - 2.0 low-trade penalty (median trades/fold < 8).
Note: buy_and_hold and low-frequency baselines usually eat the low-trade penalty by design; compare evolved programs on BOTH combined_score and mean val Sharpe.
