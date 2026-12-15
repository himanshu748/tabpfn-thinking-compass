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


def usage_now() -> float | None:
    try:
        response = ServiceClient.get_api_usage(os.environ["TABPFN_TOKEN"])
        return float(response["current_usage"])
    except Exception:  # noqa: BLE001
        return None


def estimate(X_train: pd.DataFrame, X_test: pd.DataFrame, thinking: bool, effort: str | None) -> float | None:
    try:
        op = "thinking_fit" if thinking else "predict"
        response = tabpfn_client.estimate_cost(
            X_train,
            X_test,
            model_version="v4",
            operation=op,
            thinking_effort=effort if thinking else None,
        )
        return float(response.estimated_cost)
    except Exception:  # noqa: BLE001
        return None


def run_one(
    dataset: str,
    mode: str,
    seed: int,
    thinking_timeout_s: int,
) -> dict[str, Any]:
    X, y, task, meta = load_dataset(dataset)
    caps = {"covertype": (120_000, 8_000), "adult": (30_000, 5_000), "california-housing": (15_000, 5_000)}
    X_train, X_test, y_train, y_test = split_dataset(X, y, task, *caps[dataset], seed=seed)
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
    before = usage_now()
    estimated_cost = estimate(X_train, X_test, thinking, effort)
    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    pred = model.predict(X_test)
    predict_seconds = time.perf_counter() - started
    after = usage_now()

    metrics: dict[str, float] = {}
    if task == "classification":
        metrics["accuracy"] = float(accuracy_score(y_test, pred))
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_test, pred))
        try:
            proba = model.predict_proba(X_test)
            classes = np.unique(y_train)
            metrics["roc_auc_ovr"] = float(roc_auc_score(y_test, proba, multi_class="ovr", labels=classes))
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
    args = parser.parse_args()

    if not os.environ.get("TABPFN_TOKEN"):
        raise SystemExit("TABPFN_TOKEN is required")
    tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])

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
                    row = run_one(dataset, mode, args.seed, args.thinking_timeout_s)
                    row["status"] = "ok"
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
