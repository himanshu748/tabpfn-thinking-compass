from __future__ import annotations

import argparse

import pandas as pd

from thinking_compass import dataset_profile, recommend_thinking


def main() -> None:
    parser = argparse.ArgumentParser(description="Recommend whether TabPFN-4 Thinking is likely to pay off.")
    parser.add_argument("csv", help="labeled CSV file")
    parser.add_argument("--target", required=True, help="target column")
    parser.add_argument("--task", choices=["classification", "regression"], required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.csv)
    y = frame.pop(args.target)
    profile = dataset_profile(frame, y, args.task)
    use_thinking, reason = recommend_thinking(profile)
    print(f"use_thinking={use_thinking}")
    print(f"reason={reason}")
    print(profile)


if __name__ == "__main__":
    main()
