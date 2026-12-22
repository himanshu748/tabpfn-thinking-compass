from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tabpfn_client
from sklearn.datasets import fetch_california_housing, fetch_covtype, fetch_openml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tabpfn_client import TabPFNClassifier, TabPFNRegressor
from tabpfn_client.service_wrapper import ServiceClient

from thinking_compass import dataset_profile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def _clean_categories(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col in X.columns:
        if pd.api.types.is_categorical_dtype(X[col]):
            X[col] = X[col].astype(object)
        elif pd.api.types.is_object_dtype(X[col]):
            X[col] = X[col].replace({"?": np.nan, "": np.nan})
    return X


def load_dataset(name: str) -> tuple[pd.DataFrame, pd.Series, str, dict[str, Any]]:
    if name == "covertype":
        bunch = fetch_covtype(as_frame=True, shuffle=True, random_state=0)
        X, y = bunch.data, bunch.target.astype(int)
        X = X.iloc[:150_000]
        y = y.iloc[:150_000]
        return _clean_categories(X), y, "classification", {
            "source": "sklearn fetch_covtype",
            "story": "forest cover type from cartographic cells",
        }
    if name == "adult":
        bunch = fetch_openml("adult", version=2, as_frame=True)
        X, y = _clean_categories(bunch.data), bunch.target.astype(str)
        return X, y, "classification", {
            "source": "OpenML adult v2",
            "story": "income above $50k from census attributes",
        }
    if name == "california-housing":
        bunch = fetch_california_housing(as_frame=True)
        return bunch.data, bunch.target, "regression", {
            "source": "sklearn California housing",
            "story": "median district home value",
        }
    if name == "ozone":
        bunch = fetch_openml(data_id=1487, as_frame=True)  # ozone-level-8hr
        X, y = _clean_categories(bunch.data), bunch.target.astype(str)
        return X, y, "classification", {
            "source": "OpenML ozone-level-8hr (data_id 1487)",
            "story": "ozone alert day from 72 weather readings, about 6% positives",
        }
    raise ValueError(f"unknown dataset {name}")


def split_dataset(
    X: pd.DataFrame, y: pd.Series, task: str, train_rows: int, test_rows: int, seed: int
):
    stratify = y if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=train_rows,
        test_size=test_rows,
        random_state=seed,
        stratify=stratify,
    )
    return X_train, X_test, y_train, y_test


class BudgetSkip(Exception):
    """Raised before fitting when a run's quote is above --max-estimated-tokens."""


def usage_now() -> float | None:
    try:
        response = ServiceClient.get_api_usage(os.environ["TABPFN_TOKEN"])
        return float(response["current_usage"])
    except Exception:  # noqa: BLE001
        return None


def _quote(X_train: pd.DataFrame, X_test: pd.DataFrame | None, **kwargs: Any) -> float | None:
    try:
        response = tabpfn_client.estimate_cost(X_train, X_test, model_version="v4", **kwargs)
        return float(response.estimated_cost)
    except Exception:  # noqa: BLE001
        return None


def estimate(X_train: pd.DataFrame, X_test: pd.DataFrame, thinking: bool, effort: str | None) -> float | None:
    """Server quote for one fit+predict. Sends only table shapes and consumes no quota.

    Thinking is priced as two operations: ``thinking_fit`` (which must not be given
    X_test) plus ``thinking_predict``. Earlier runs passed X_test to ``thinking_fit``,
    so the client rejected the call and those rows stored ``estimated_cost: null``.
    """
    if not thinking:
        return _quote(X_train, X_test, operation="predict")
    fit = _quote(X_train, None, operation="thinking_fit", thinking_effort=effort)
    predict = _quote(X_train, X_test, operation="thinking_predict", thinking_effort=effort)
    if fit is None:
        return None
    return fit + (predict or 0.0)


def over_budget(estimated: float | None, cap: float | None) -> bool:
    """True when a run's quote exceeds the per-run cap (an unknown quote counts as over)."""
    if cap is None:
        return False
    return estimated is None or estimated > cap


SIZES = {
    "covertype": (120_000, 8_000),
    "adult": (30_000, 5_000),
    "california-housing": (15_000, 5_000),
    # small, wide and imbalanced: tests the "keep it off for small data" and
    # "use it for strongly imbalanced classification" halves of the rule at once
    "ozone": (1_800, 700),
}


def labels_from_proba(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Hard labels from one predict_proba call, so a run is billed for one prediction.

    Calling ``predict`` and then ``predict_proba`` sends two billed requests, and the
    second one fell outside the measured usage window in the first runs.
    """
    return np.asarray(classes)[np.argmax(proba, axis=1)]


def auc_score(y_true: pd.Series, proba: np.ndarray, classes: np.ndarray) -> float:
    """ROC AUC for binary or multiclass output.

    Binary scores must be the positive-class column: passing both columns made
    sklearn raise, so the Adult rows stored NaN for ROC AUC.
    """
    if len(classes) == 2:
        return float(roc_auc_score(np.asarray(y_true) == classes[1], proba[:, 1]))
    return float(roc_auc_score(y_true, proba, multi_class="ovr", labels=classes))


def prepare(dataset: str, seed: int):
    X, y, task, meta = load_dataset(dataset)
    X_train, X_test, y_train, y_test = split_dataset(X, y, task, *SIZES[dataset], seed=seed)
    return X, task, meta, X_train, X_test, y_train, y_test


def run_one(
    dataset: str,
    mode: str,
    seed: int,
    thinking_timeout_s: int,
    max_estimated_tokens: float | None = None,
) -> dict[str, Any]:
    X, task, meta, X_train, X_test, y_train, y_test = prepare(dataset, seed)
    thinking = mode != "off"
    effort = None if mode == "off" else mode
    metric_name = "accuracy" if task == "classification" else "rmse"
    estimator_cls = TabPFNClassifier if task == "classification" else TabPFNRegressor
    model = estimator_cls(
        model_path="v4_default",
        thinking_mode=thinking,
        thinking_effort=effort,
        thinking_metric=metric_name,
        thinking_timeout_s=min(thinking_timeout_s, 900) if effort == "mini" else thinking_timeout_s,
        random_state=seed,
    )
    estimated_cost = estimate(X_train, X_test, thinking, effort)
    if over_budget(estimated_cost, max_estimated_tokens):
        raise BudgetSkip(f"quote {estimated_cost} exceeds cap {max_estimated_tokens}")
    before = usage_now()
    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    if task == "classification":
        proba = np.asarray(model.predict_proba(X_test))
        classes = np.asarray(getattr(model, "classes_", np.unique(y_train)))
        pred = labels_from_proba(proba, classes)
    else:
        pred = model.predict(X_test)
    predict_seconds = time.perf_counter() - started
    after = usage_now()

    metrics: dict[str, float] = {}
    if task == "classification":
        metrics["accuracy"] = float(accuracy_score(y_test, pred))
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_test, pred))
        try:
            metrics["roc_auc_ovr"] = auc_score(y_test, proba, classes)
        except Exception as exc:  # noqa: BLE001
            metrics["roc_auc_ovr"] = float("nan")
            meta["probability_warning"] = str(exc)
    else:
        metrics["rmse"] = float(mean_squared_error(y_test, pred) ** 0.5)
        metrics["mae"] = float(mean_absolute_error(y_test, pred))
        metrics["r2"] = float(r2_score(y_test, pred))

    return {
        "dataset": dataset,
        "task": task,
        "mode": mode,
        "seed": seed,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "columns": int(X.shape[1]),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "total_seconds": fit_seconds + predict_seconds,
        "estimated_cost": estimated_cost,
        "actual_cost_delta": None if before is None or after is None else after - before,
        "metrics": metrics,
        "profile": dataset_profile(X_train, y_train, task),
        "dataset_meta": meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["covertype", "adult", "california-housing"])
    parser.add_argument("--modes", nargs="+", default=["off", "mini", "medium"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--thinking-timeout-s", type=int, default=900)
    parser.add_argument("--out", default=str(RESULTS / "benchmark.jsonl"))
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="print current usage and a server quote per dataset/mode, then exit without fitting",
    )
    parser.add_argument(
        "--max-estimated-tokens",
        type=float,
        default=None,
        help="skip (do not start) any run whose server quote exceeds this many tokens",
    )
    args = parser.parse_args()

    if not os.environ.get("TABPFN_TOKEN"):
        raise SystemExit("TABPFN_TOKEN is required")
    tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])

    if args.estimate_only:
        print(json.dumps({"current_usage": usage_now()}))
        for dataset in args.datasets:
            _, _, _, X_train, X_test, _, _ = prepare(dataset, args.seed)
            for mode in args.modes:
                thinking = mode != "off"
                quote = estimate(X_train, X_test, thinking, None if not thinking else mode)
                print(json.dumps({"dataset": dataset, "mode": mode, "estimated_cost": quote}))
        return

    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("status") == "ok":
                    done.add((row["dataset"], row["mode"], row["seed"]))

    with out.open("a") as fh:
        for dataset in args.datasets:
            for mode in args.modes:
                if (dataset, mode, args.seed) in done:
                    print(f"skip {dataset} {mode}", flush=True)
                    continue
                print(f"running {dataset} {mode}", flush=True)
                try:
                    row = run_one(
                        dataset, mode, args.seed, args.thinking_timeout_s, args.max_estimated_tokens
                    )
                    row["status"] = "ok"
                except BudgetSkip as exc:
                    print(f"skip {dataset} {mode}: {exc}", flush=True)
                    continue
                except Exception as exc:  # noqa: BLE001
                    row = {
                        "dataset": dataset,
                        "mode": mode,
                        "seed": args.seed,
                        "status": "failed",
                        "error": repr(exc),
                    }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(json.dumps(row)[:500], flush=True)


if __name__ == "__main__":
    main()
