# TabPFN Thinking Compass

**[Test a thinking time limit](https://himanshu748.github.io/tabpfn-workshop/compass/#lab)** · Interactive replay using recorded results. No API key required.

[![CI](https://github.com/himanshu748/tabpfn-thinking-compass/actions/workflows/ci.yml/badge.svg)](https://github.com/himanshu748/tabpfn-thinking-compass/actions/workflows/ci.yml)

Advent of TabPFN-4, Door 8 (TabPFN-4 Thinking). A small benchmark and decision rule for a practical question: when is TabPFN-4 Thinking worth its extra latency and token cost?

**Video:** [When should TabPFN-4 think?](https://youtu.be/NM31QRHdWLg)

## Short answer

Do not turn Thinking on by default. In this benchmark it helped only on the large, imbalanced multiclass problem, and even there the gain was small: **+0.0062 balanced accuracy** for **106x more wall time** and **23x more measured token cost**. On binary census classification it slightly hurt balanced accuracy while costing **47x more tokens**. On California Housing regression, micro, mini and medium Thinking all landed on the same model and cut RMSE by only **0.34%** (0.36211 to 0.36087) for about **40x more wall time** and **12x more tokens**. Paying for a higher effort level bought nothing there. On a small, wide and imbalanced table (ozone alert days, 1,800 rows, 72 columns, 6% positives), mini Thinking caught **one more of the 44 alert days** in the test set with no extra false alarms, while ROC AUC slipped by 0.002, for 19x the wall time and 4x the tokens.

The companion recommender therefore uses a conservative rule:

```text
Use Thinking only for large multiclass or strongly imbalanced classification.
Keep it off for small datasets, ordinary binary classification, and regression. On the one regression trial, the gain was real but tiny.
If you do try it, start at the lowest effort level: on regression, micro matched medium.
```

## Results

Hardware: CPU-only x86_64 Linux runner, no GPU. TabPFN-4 was accessed through `tabpfn-client` with `model_path="v4_default"`. Covertype and Adult Thinking runs used `thinking_effort="medium"` with a 1,200 second timeout; the California Housing runs used micro (300 s timeout), mini and medium (1,200 s timeout); ozone used mini (900 s timeout).

| dataset | rows / columns | mode | balanced accuracy / RMSE | wall time | measured cost |
|---|---:|---|---:|---:|---:|
| Covertype | 120,000 / 54 | off | 0.93613 bal. acc. | 11.8 s | 46,227 |
| Covertype | 120,000 / 54 | medium Thinking | **0.94232 bal. acc.** | 1,252.3 s | 1,076,317 |
| Adult | 30,000 / 14 | off | **0.80165 bal. acc.** | 7.2 s | 13,226 |
| Adult | 30,000 / 14 | medium Thinking | 0.79976 bal. acc. | 433.4 s | 625,121 |
| California Housing | 15,000 / 8 | off | 0.36211 RMSE (R² 0.9014) | 5.2 s | 12,000 |
| California Housing | 15,000 / 8 | micro Thinking | **0.36087 RMSE** (R² 0.9020) | 203.4 s | ~142,768 ‡ |
| California Housing | 15,000 / 8 | mini Thinking | **0.36087 RMSE** (R² 0.9020) | 209.7 s | 144,210 |
| California Housing | 15,000 / 8 | medium Thinking | **0.36087 RMSE** (R² 0.9020) | 209.5 s | 151,742 |
| Ozone | 1,800 / 72 | off | 0.69013 bal. acc. (ROC AUC 0.9462) | 3.9 s | 12,000 |
| Ozone | 1,800 / 72 | mini Thinking | **0.70150 bal. acc.** (ROC AUC 0.9442) | 75.9 s | 47,782 |

All three effort levels used the same split and seed as the off row and converged on the same model: micro and mini match to every printed digit, and medium differs only in the seventh decimal (RMSE 0.3608739 vs 0.3608741). Each spent about 191 seconds in the Thinking fit regardless of effort. The mini row was added by a separate run on December 16; micro (December 16) and medium (December 18) were run by the `tabpfn-run` GitHub Actions workflow.

‡ The micro run's raw usage delta in `results/benchmark.jsonl` is 732,522, because a scale-benchmark job in another repo ran inside the same window. That job's three TabPFN calls each cost exactly their quotes (12,000 + 35,900 + 541,854 = 589,754), so the micro run itself cost about 732,522 − 589,754 = 142,768 tokens. The raw value is kept unchanged; the derivation lives in `results/cost_adjustments.csv` and the plots use the adjusted value.

**Thinking quotes are loose upper bounds.** The server's pre-run quotes (`results/cost_estimates.jsonl`) versus what each run actually used:

| effort | quote | measured | quote / measured |
|---|---:|---:|---:|
| micro | 247,200 | ~142,768 ‡ | 1.7x |
| mini | 741,600 | 144,210 | 5.1x |
| medium | 2,966,400 | 151,742 | 19.5x |
| mini, ozone | 741,600 | 47,782 | 15.5x |

That matters for budgeting. On December 16 medium did not fit the 1,627,195 tokens left that day by its quote, so it was queued instead of forced, and it ran after the next daily reset with nothing else on the account (usage went from 0 to 151,742, so this one is a clean measurement). Plain predictions, by contrast, cost exactly their quote in the companion scale benchmark.

![Thinking lift](docs/assets/thinking_lift.png)

### Covertype

![Covertype Pareto](docs/assets/pareto_covertype.png)

Thinking improved balanced accuracy from 0.93613 to 0.94232. Accuracy moved only from 0.96763 to 0.96875, so most of the benefit was on minority classes. This is the one case where the extra compute plausibly has value.

### Adult

![Adult Pareto](docs/assets/pareto_adult.png)

Thinking did not help. Accuracy rose by only 0.0006, balanced accuracy fell by 0.0019, runtime rose from 7.2 seconds to 7.2 minutes, and measured cost rose from 13k to 625k tokens.

### California Housing

![California Housing Pareto](docs/assets/pareto_california-housing.png)

Thinking helped regression a little: RMSE fell by 0.00124 and R² rose from 0.9014 to 0.9020. That gain took about 200 seconds instead of 5 and roughly 143k tokens instead of 12k. For a model that already explains 90% of the variance, this is not worth turning on by default.

### Ozone (small, wide, imbalanced)

![Ozone Pareto](docs/assets/pareto_ozone.png)

Added on December 22 to test the rule from the other side. OpenML's ozone-level-8hr has 72 numeric weather readings and about 6% alert days, so it is small and strongly imbalanced at once, and the two halves of the rule point in opposite directions. Mini Thinking lifted balanced accuracy from 0.69013 to 0.70150 and accuracy from 0.95571 to 0.95714. Both changes are exactly one extra alert day caught out of 44, with no new false alarms. ROC AUC fell from 0.9462 to 0.9442, so the ranking did not get better. One case is well within what another seed could undo, so the rule stays as it is. On a table this small, though, mini cost only about 48k tokens and 76 seconds, so trying it is cheap. This run was the only TabPFN job on the account in its window: usage went from 216,000 to 275,782, exactly the sum of the two rows.

## What kind of data benefited?

The positive case had all of these properties:

- many rows (120k in context),
- more than two classes,
- severe class imbalance (minority class about 0.5%),
- enough repeated structure that extra fit search can choose a better pipeline.

The negative case was binary, mixed-type census data. TabPFN-4 was already strong without Thinking, and extra pipeline search did not produce a better held-out bias/variance tradeoff.

This is four datasets with one seed each, so the rule is intentionally narrow rather than a universal law.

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
  --datasets covertype adult california-housing ozone \
  --modes off medium \
  --thinking-timeout-s 1200
uv run python scripts/summarize_results.py
```

### Budget check before a Thinking run

`--estimate-only` prints the current usage and a server quote for every dataset/mode without fitting anything (the quote sends only table shapes and consumes no quota). `--max-estimated-tokens` skips, rather than starts, any run quoted above the cap.

```bash
uv run python scripts/run_benchmark.py --datasets california-housing \
  --modes micro mini medium --estimate-only

# then run the largest effort that fits, on the same split and seed as the off row
uv run python scripts/run_benchmark.py --datasets california-housing \
  --modes medium --thinking-timeout-s 1200 --max-estimated-tokens 3000000
```

Thinking is priced as `thinking_fit` plus `thinking_predict`. The original runs passed the test table to the `thinking_fit` quote, which the client rejects, so the two Thinking rows in `results/benchmark.jsonl` have `estimated_cost: null`. Their `actual_cost_delta` values are real usage readings; the quote path is fixed for new runs.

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
- Regression Thinking is measured on one dataset and one seed. The 0.34% RMSE gain is small enough that a second seed could erase it, and the three effort levels agreeing may be specific to an 8-feature numeric table.
- The two existing Thinking rows have no pre-run quote (see the budget check note above); only their measured usage deltas are available.
- The Covertype and Adult classification runs called `predict` and then `predict_proba`. Their measured cost covers fit and `predict` only; the second, separately billed prediction happened after the usage reading. New runs take labels from a single `predict_proba` call, so the ozone rows include everything that was billed.
- The Adult rows stored ROC AUC as NaN, because both probability columns were passed to a binary score. The fix scores the positive-class column; Adult's balanced accuracy, which the comparison uses, was never affected.
- The rule is a deployment heuristic, not a substitute for validating on your own data.

## Development

```bash
uv run pytest -q
uv run ruff check .
```
