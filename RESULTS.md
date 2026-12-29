# Results: NO-EDGE

Paper-only research on historical data. Not investment advice.

**Nothing here can be told apart from luck.** The best finalist had a holdout Sharpe of 0.455 with a
95% confidence interval of [-3.42, 4.42].

## The holdout, read once

90 days of hourly SOL-USD candles ending 2026-07-11, split off before evolution started. 2,155
hourly returns were scored, with 15 bps cost per unit of position change and a one-bar delay.

| strategy | training score | holdout Sharpe | 95% CI | return | max drawdown | trades |
|---|---|---|---|---|---|---|
| finalist `e6bb3994` | -0.2572 | 0.455 | [-3.418, 4.420] | +4.28% | 15.2% | 21 |
| finalist `2868db53` | -0.0593 | 0.348 | [-3.600, 4.497] | +3.34% | 14.4% | 27 |
| finalist `0a10f9d7` | -0.2542 | -0.138 | [-4.128, 3.800] | -1.27% | 17.6% | 21 |
| seed `initial.py` (control) | -0.2590 | -0.138 | [-4.128, 3.800] | -1.27% | 17.6% | 21 |
| buy and hold | -2.1373 | -0.385 | [-4.460, 3.590] | -5.56% | 38.0% | 0 |

The three finalists were fixed before the holdout was read. The same read also scored other top
programs from both runs for context. All 17 rows are in [holdout_results.json](holdout_results.json).

## Why the script said MARGINAL and I say NO-EDGE

`holdout_eval.py` prints `MARGINAL` when the median evolved strategy beats buy and hold. It did:
0.079 against -0.385. That rule turned out to be too lenient, for three reasons.

1. **The intervals are huge.** The standard error of an annualized Sharpe from 2,155 hourly returns is
   about 2.0. The best result, 0.455, is less than a quarter of one standard error from zero.
2. **The window is too short.** Telling a true Sharpe of 0.455 apart from zero at 95% confidence would
   take about 18.6 years of hourly data.
3. **The rule rewards losing less.** It compares against buy and hold, not against zero or the seed. The
   unevolved seed would have earned `MARGINAL` by itself. On made-up falling prices, the script even
   printed `EDGE` for strategies that lost money.

I left the rule in the script as it ran, so the mismatch stays visible.

The best case for a signal: two finalists made money while SOL fell, with less than half its
drawdown. That comes from timing, not just from holding less. But it rests on 21 to 27 trades, and
that few can look good by chance.

## What I didn't expect: different code, same strategy

Eight of the 17 scored rows have identical holdout results, including the unevolved seed and one of
the three finalists. Only seven distinct behaviours exist among the 17.

Finalists were deduplicated by comparing code. `0a10f9d7` is different code: it raises a volatility
limit from 0.03 to 0.04. That limit made no difference during the holdout, so it traded exactly like
the seed. Next time I would deduplicate by the positions a strategy takes, not by its text.

## Training scores

25 walk-forward folds. The seed is the bar evolution had to beat.

| strategy | score |
|---|---|
| best evolved (`2868db53`) | -0.0593 |
| seed: 24h/168h moving-average cross | -0.2590 |
| 12h momentum | -1.7312 |
| buy and hold | -2.1373 |
| 24h mean reversion | -2.2075 |

Evolution improved the training score but never made it positive.

| run | model | programs | valid | best |
|---|---|---|---|---|
| run-a | qwen2.5-coder:7b | 41 | 15 | -0.0593 |
| run-b | qwen3:8b | 26 | 18 | -0.2542 |

## Limits

- The shuffled-tail check misses a strategy that peeks only at the final price. The main lookahead
  check covers that case.
- One asset, one 90-day window, in a falling market. That flatters strategies that sit out half the time.
- Small local models, which mostly made small changes to the seed.
- Evolution can't be replayed exactly, because model sampling isn't seeded. Scoring can.
- Some evolved programs trade over 1,000 times while holding almost nothing. The score penalizes too
  few trades, but it should also penalize this.
- Coinbase has since filled in a few missing candles, so a fresh download has 2,159 holdout rows
  instead of 2,156. Holdout numbers will differ slightly. Training data matches exactly.

## What would change my mind

Several separate 90-day windows, each read once, with the pass rule fixed in advance and requiring the
confidence interval to clear zero. More assets, and duplicates removed by behaviour.
