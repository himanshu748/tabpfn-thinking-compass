from __future__ import annotations

from typing import Any

import pandas as pd


def dataset_profile(X: pd.DataFrame, y: pd.Series, task: str) -> dict[str, Any]:
    """Leakage-free shape/type profile used by the recommender."""
    values = y.dropna()
    profile: dict[str, Any] = {
        "rows": len(X),
        "columns": int(X.shape[1]),
        "numeric_columns": int(sum(pd.api.types.is_numeric_dtype(X[c]) for c in X.columns)),
        "categorical_columns": int(
            sum(
                pd.api.types.is_object_dtype(X[c])
                or pd.api.types.is_categorical_dtype(X[c])
                or pd.api.types.is_bool_dtype(X[c])
                for c in X.columns
            )
        ),
        "missing_rate": float(X.isna().mean().mean()),
        "task": task,
    }
    if task == "classification":
        counts = values.value_counts()
        profile.update(
            {
                "classes": int(counts.size),
                "minority_rate": float(counts.min() / max(len(values), 1)),
            }
        )
    else:
        profile.update(
            {
                "target_std": float(values.std()),
                "target_skew": float(values.skew()),
            }
        )
    return profile


def recommend_thinking(profile: dict[str, Any]) -> tuple[bool, str]:
    """Small deterministic rule distilled from the held-out benchmark.

    The thresholds are intentionally conservative: Thinking is only recommended
    where its fit cost plausibly buys signal, not as a default.
    """
    rows = int(profile["rows"])
    columns = int(profile["columns"])
    task = str(profile["task"])
    categorical = int(profile.get("categorical_columns", 0))
    classes = int(profile.get("classes", 2))
    minority = float(profile.get("minority_rate", 1.0))

    if rows < 30_000:
        return False, "small datasets did not recover the added fit cost"
    if task != "classification":
        return False, (
            "regression Thinking cut RMSE by only 0.34% on California Housing "
            "at about 12x the tokens, and micro matched medium; keep it off by default"
        )
    if rows >= 100_000 and (classes > 2 or minority < 0.2):
        return True, "large multiclass or imbalanced data was where Thinking paid off"
    if categorical > 0 and classes == 2:
        return False, "mixed-type binary classification did not repay the extra fit cost"
    if columns > rows / 4:
        return False, "very wide relative to its rows; the benchmark showed no reliable gain"
    return False, "default to off unless the set is large, multiclass, or strongly imbalanced"
