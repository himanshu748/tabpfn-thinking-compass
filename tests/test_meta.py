import pandas as pd

from thinking_compass import dataset_profile, recommend_thinking


def test_profile_classification():
    X = pd.DataFrame({"a": [1, 2, 3, 4], "b": ["x", "x", "y", "z"]})
    y = pd.Series([0, 0, 0, 1])
    p = dataset_profile(X, y, "classification")
    assert p["rows"] == 4
    assert p["categorical_columns"] == 1
    assert p["classes"] == 2
    assert p["minority_rate"] == 0.25


def test_recommender_is_conservative_for_small_data():
    use, reason = recommend_thinking({"rows": 1000, "columns": 10, "task": "classification"})
    assert use is False
    assert "small" in reason
