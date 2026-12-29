# shinka-trading

**Can LLM-driven program evolution find an hourly trading strategy that holds up on data it has never
seen? I built a test that could tell me no, and it did.**

> **Paper only.** Historical backtests, no wallets, no keys, no order code. Not investment advice.

[ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) had local language models evolve a simple
SOL-USD strategy, producing 67 programs. Three finalists were then scored once on 90 days of
held-out data.

| | holdout Sharpe | 95% confidence interval |
|---|---|---|
| Best finalist | 0.455 | [-3.42, 4.42] |
| Unevolved seed | -0.138 | [-4.13, 3.80] |
| Buy and hold | -0.385 | [-4.46, 3.59] |

**Verdict: NO-EDGE.** Every interval spans zero, and one of the three finalists traded exactly like the
strategy evolution started from. [RESULTS.md](RESULTS.md) has the full numbers and reasoning.

## How the test avoids fooling itself

```
 seed strategy ──▶ LLM rewrites it ──▶ score on 25 walk-forward folds ──▶ keep the best
                         ▲                          │
                         └──────────────────────────┘
                                                    ▼
                              3 finalists fixed ──▶ holdout, read once ──▶ verdict
```

- **Separate holdout.** The last 90 days are cut out of the training files, and the scoring code
  refuses any path containing "holdout".
- **Lookahead checks.** Each candidate is re-run on a shortened window. If earlier positions change, it
  read the future and is rejected. Finalists also face a shuffled-tail check.
- **Realistic trading.** Decisions act one bar later, and every position change costs 15 bps.
- **A score that punishes overfitting.** Mean validation Sharpe, minus half the gap between training and
  validation, minus a penalty for trading too rarely.
- **A second backtest engine.** The tests replay trades bar by bar in plain Python and compare results.

## Run it

Needs Python 3.11 or newer.

```bash
git clone https://github.com/dattgoswami/shinka-trading && cd shinka-trading
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python download_data.py            # public Coinbase candles, a few minutes
python -m pytest -q                # includes the published training scores
python baselines.py                # rewrites BASELINES.md
python probe_finalists.py initial.py finalists/*.py
```

`download_data.py` fetches the same window I used and checks the training files against
[recorded checksums](data/MANIFEST.sha256).

### Evolve your own

You need [Ollama](https://ollama.com) running with a coding model.

```bash
pip install -r requirements-evolve.txt
ollama pull qwen2.5-coder:7b

shinka_run --task-dir . --results_dir results/run-a --num_generations 40 \
  --set evo.llm_models='["local/qwen2.5-coder:7b@http://127.0.0.1:11434/v1"]' \
  --set evo.embedding_model=null --set evo.max_api_costs=1.0 \
  --set db.num_islands=2 --set job.time=00:05:00 \
  --max-evaluation-jobs 2 --max-proposal-jobs 2
```

This holdout has been used, so don't treat it as unseen data. For a new experiment, choose new dates
with `--start` and `--end`, add `--write-manifest`, and run `holdout_eval.py` once at the end.

ShinkaEvolve runs code written by a model on your machine. Use a container or a spare account if that
worries you.

## Files

| file | what it does |
|---|---|
| `initial.py` | The seed strategy. Evolution rewrites the marked block |
| `evaluate.py` | Scoring: folds, fees, delay, lookahead check |
| `finalists/` | The three strategies picked before the holdout was read |
| `holdout_eval.py` | The one-time holdout check |
| `probe_finalists.py` | Extra lookahead checks |
| `baselines.py`, [`BASELINES.md`](BASELINES.md) | Four simple strategies to beat |

## License

[Apache-2.0](LICENSE). Built on ShinkaEvolve by Sakana AI. This project is not affiliated with Sakana AI.
