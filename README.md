# TabPFN Thinking Compass

A small benchmark and decision rule for a practical question: when is TabPFN-4 Thinking worth its extra latency and token cost?

**Video:** [When should TabPFN-4 think?](https://youtu.be/NM31QRHdWLg)

## Short answer

Do not turn Thinking on by default. In this benchmark it helped only on the large, imbalanced multiclass problem, and even there the gain was small: **+0.0062 balanced accuracy** for **106x more wall time** and **23x more measured token cost**. On binary census classification it slightly hurt balanced accuracy while costing **47x more tokens**.

The companion recommender therefore uses a conservative rule:

```text
Use Thinking only for large multiclass or strongly imbalanced classification.
Keep it off for small datasets, ordinary binary classification, and regression unless a held-out trial proves otherwise.
```

## Results

Hardware: CPU-only x86_64 Linux runner, no GPU. TabPFN-4 was accessed through `tabpfn-client` with `model_path="v4_default"`; Thinking runs used `thinking_effort="medium"` and a 1,200 second timeout.

| dataset | rows / columns | mode | balanced accuracy / RMSE | wall time | measured cost |
|---|---:|---|---:|---:|---:|
| Covertype | 120,000 / 54 | off | 0.93613 bal. acc. | 11.8 s | 46,227 |
| Covertype | 120,000 / 54 | medium Thinking | **0.94232 bal. acc.** | 1,252.3 s | 1,076,317 |
| Adult | 30,000 / 14 | off | **0.80165 bal. acc.** | 7.2 s | 13,226 |
| Adult | 30,000 / 14 | medium Thinking | 0.79976 bal. acc. | 433.4 s | 625,121 |
| California Housing | 15,000 / 8 | off | 0.36211 RMSE | 5.2 s | 12,000 |

The California regression row is included as a cost/runtime control. I did not spend another large Thinking fit budget on it after the two classification runs showed how expensive medium Thinking can be; that absence is reported rather than hidden.

![Thinking lift](docs/assets/thinking_lift.png)

### Covertype

![Covertype Pareto](docs/assets/pareto_covertype.png)

Thinking improved balanced accuracy from 0.93613 to 0.94232. Accuracy moved only from 0.96763 to 0.96875, so most of the benefit was on minority classes. This is the one case where the extra compute plausibly has value.

### Adult

![Adult Pareto](docs/assets/pareto_adult.png)

Thinking did not help. Accuracy rose by only 0.0006, balanced accuracy fell by 0.0019, runtime rose from 7.2 seconds to 7.2 minutes, and measured cost rose from 13k to 625k tokens.

## What kind of data benefited?

The positive case had all of these properties:

- many rows (120k in context),
- more than two classes,
- severe class imbalance (minority class about 0.5%),
- enough repeated structure that extra fit search can choose a better pipeline.

The negative case was binary, mixed-type census data. TabPFN-4 was already strong without Thinking, and extra pipeline search did not produce a better held-out bias/variance tradeoff.

This is only two Thinking comparisons, so the rule is intentionally narrow rather than a universal law.

## Use the recommender

```bash
uv sync
uv run python scripts/recommend.py your_table.csv --target outcome --task classification
```

The recommender only uses leakage-free metadata: row/column counts, feature types, missingness, class count, and class balance.

## Reproduce the benchmark

```bash
uv sync
export TABPFN_TOKEN=...
uv run python scripts/run_benchmark.py \
  --datasets covertype adult california-housing \
  --modes off medium \
  --thinking-timeout-s 1200
uv run python scripts/summarize_results.py
```

Outputs:

- `results/benchmark.jsonl` — raw run records,
- `results/benchmark_summary.csv` — flat result table,
- `results/thinking_lift.csv` — quality lift versus off,
- `docs/assets/pareto_*.png` — runtime/quality plots,
- `docs/assets/thinking_lift.png` — comparison chart.

## Honest negatives and limitations

- Thinking was not a free accuracy upgrade. Adult got slightly worse on balanced accuracy.
- Medium Thinking can dominate both runtime and token budget; covertype consumed over 1M measured tokens.
- The benchmark uses one seed. The direction is clear, but small lifts should not be treated as exact constants.
- Regression Thinking is untested here because the classification runs already showed a large fixed fit cost.
- The rule is a deployment heuristic, not a substitute for validating on your own data.

## Development

```bash
uv run pytest -q
uv run ruff check .
```
