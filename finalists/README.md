# Finalists

The three strategies picked before the holdout was read, exactly as evolution wrote them. Each file
still carries the seed's header comment, because evolution only rewrites the marked block.

| file | model that wrote it | training score | what changed from the seed |
|---|---|---|---|
| `run-a_gen38_2868db53.py` | qwen2.5-coder:7b | -0.0593 | 12-hour fast average, smoothed slow average, small trend-strength term |
| `run-b_gen12_0a10f9d7.py` | qwen3:8b | -0.2542 | Volatility limit raised from 0.03 to 0.04, nothing else |
| `run-a_gen31_e6bb3994.py` | qwen2.5-coder:7b | -0.2572 | Exponential averages instead of simple ones |

The seed (`initial.py`) scores -0.2590. `pytest` checks all four scores once the data is downloaded.
