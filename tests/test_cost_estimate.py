from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_benchmark.py"
spec = importlib.util.spec_from_file_location("run_benchmark", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

X_TRAIN = pd.DataFrame({"a": range(10), "b": range(10)})
X_TEST = pd.DataFrame({"a": range(3), "b": range(3)})


@pytest.fixture
def fake_quotes(monkeypatch):
    calls = []

    def fake(X_train, X_test=None, **kwargs):
        if kwargs.get("operation") == "thinking_fit" and X_test is not None:
            raise ValueError("thinking_fit does not use X_test")
        calls.append((kwargs["operation"], X_test is None, kwargs.get("thinking_effort")))
        prices = {"predict": 100, "thinking_fit": 5_000, "thinking_predict": 300}
        return SimpleNamespace(estimated_cost=prices[kwargs["operation"]])

    monkeypatch.setattr(bench.tabpfn_client, "estimate_cost", fake)
    return calls


def test_off_mode_quotes_predict_only(fake_quotes):
    assert bench.estimate(X_TRAIN, X_TEST, thinking=False, effort=None) == 100
    assert fake_quotes == [("predict", False, None)]


def test_thinking_quote_sums_fit_and_predict_without_test_on_fit(fake_quotes):
    assert bench.estimate(X_TRAIN, X_TEST, thinking=True, effort="mini") == 5_300
    assert ("thinking_fit", True, "mini") in fake_quotes
    assert ("thinking_predict", False, "mini") in fake_quotes


def test_over_budget():
    assert bench.over_budget(1_000.0, None) is False
    assert bench.over_budget(1_000.0, 2_000.0) is False
    assert bench.over_budget(3_000.0, 2_000.0) is True
    assert bench.over_budget(None, 2_000.0) is True
