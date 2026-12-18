from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def load() -> pd.DataFrame:
    rows = []
    for line in (RESULTS / "benchmark.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("status") != "ok":
            continue
        flat = {k: v for k, v in row.items() if k not in {"metrics", "profile", "dataset_meta"}}
        flat.update(row["metrics"])
        flat.update({f"profile_{k}": v for k, v in row["profile"].items()})
        rows.append(flat)
    return pd.DataFrame(rows)


def apply_cost_adjustments(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Add a comparison cost column without touching the raw usage delta.

    `results/cost_adjustments.csv` documents runs whose usage window overlapped
    another job on the same account. Raw deltas stay in `actual_cost_delta`.
    """
    df = df.copy()
    df["cost_for_comparison"] = df["actual_cost_delta"]
    df["cost_note"] = ""
    if not path.exists():
        return df
    adjustments = pd.read_csv(path)
    for _, adj in adjustments.iterrows():
        mask = (
            (df["dataset"] == adj["dataset"])
            & (df["mode"] == adj["mode"])
            & (df["seed"] == adj["seed"])
            & (df["actual_cost_delta"] == adj["raw_actual_cost_delta"])
        )
        df.loc[mask, "cost_for_comparison"] = adj["adjusted_cost"]
        df.loc[mask, "cost_note"] = "adjusted, see results/cost_adjustments.csv"
    return df


def main() -> None:
    df = apply_cost_adjustments(load(), RESULTS / "cost_adjustments.csv")
    df.to_csv(RESULTS / "benchmark_summary.csv", index=False)
    cols = [
        c
        for c in [
            "dataset",
            "mode",
            "accuracy",
            "balanced_accuracy",
            "roc_auc_ovr",
            "rmse",
            "total_seconds",
            "actual_cost_delta",
            "cost_for_comparison",
        ]
        if c in df.columns
    ]
    print(df[cols].to_string(index=False))

    for dataset, part in df.groupby("dataset"):
        task = part["task"].iloc[0]
        metric = "balanced_accuracy" if task == "classification" else "rmse"
        part = part.sort_values("total_seconds")
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.scatter(part["total_seconds"], part[metric], s=64)
        # merge labels of points that sit on top of each other (same metric to 5 dp,
        # within 15% runtime), e.g. micro / mini / medium on California Housing
        groups: list[list[pd.Series]] = []
        for _, row in part.iterrows():
            for group in groups:
                ref = group[0]
                if round(ref[metric], 5) == round(row[metric], 5) and (
                    abs(ref["total_seconds"] - row["total_seconds"]) <= 0.15 * ref["total_seconds"]
                ):
                    group.append(row)
                    break
            else:
                groups.append([row])
        for group in groups:
            modes = " / ".join(str(r["mode"]) for r in group)
            costs = " / ".join(f"{r['cost_for_comparison'] / 1000:.0f}k" for r in group)
            anchor = group[-1]
            ax.annotate(
                f"{modes}\n{costs} tokens",
                (anchor["total_seconds"], anchor[metric]),
                xytext=(-10, 10) if len(group) > 1 else (9, -24),
                textcoords="offset points",
                ha="right" if len(group) > 1 else "left",
            )
        ax.margins(x=0.15, y=0.15)
        ax.set_xscale("log")
        ax.set_xlabel("fit + predict seconds (log scale)")
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(f"{dataset}: accuracy vs compute")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(ASSETS / f"pareto_{dataset}.png", dpi=180)
        plt.close(fig)

    pivot_rows = []
    for dataset, part in df.groupby("dataset"):
        task = part["task"].iloc[0]
        metric = "balanced_accuracy" if task == "classification" else "rmse"
        base = part.loc[part["mode"] == "off", metric].iloc[0]
        for _, row in part.iterrows():
            lift = row[metric] - base if task == "classification" else base - row[metric]
            pivot_rows.append({"dataset": dataset, "mode": row["mode"], "metric": metric, "lift": lift, "seconds": row["total_seconds"]})
    lift_df = pd.DataFrame(pivot_rows)
    lift_df.to_csv(RESULTS / "thinking_lift.csv", index=False)

    compared = [
        (dataset, part)
        for dataset, part in lift_df.groupby("dataset")
        if len(part) > 1 and (part["mode"] != "off").any()
    ]
    fig, axes = plt.subplots(1, len(compared), figsize=(5 * len(compared), 3.8), squeeze=False)
    for ax, (dataset, part) in zip(axes[0], compared, strict=True):
        part = part.set_index("mode").reindex(["off", "micro", "mini", "low", "medium", "high"]).dropna(how="all")
        colors = ["#6b7280" if m == "off" else "#2563eb" for m in part.index]
        ax.bar(part.index, part["lift"], color=colors)
        ax.axhline(0, color="#111827", linewidth=0.8)
        ax.set_title(dataset)
        ax.set_ylabel("quality gain vs off")
    fig.suptitle("Where Thinking earns its compute")
    fig.tight_layout()
    fig.savefig(ASSETS / "thinking_lift.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
