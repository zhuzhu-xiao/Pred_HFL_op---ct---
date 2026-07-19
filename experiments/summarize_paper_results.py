from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = (
    "reward",
    "service_cost",
    "mean_delay_s",
    "mean_energy_j",
    "timeout_rate",
    "mutual_information",
    "epsilon",
    "distortion_m",
    "max_window_sum",
)


def summarize_runs(frame: pd.DataFrame) -> pd.DataFrame:
    learned = frame[frame.train_seed >= 0]
    per_run = learned.groupby(["algorithm", "train_seed"], as_index=False)[list(METRICS)].mean()
    rows = []
    for algorithm, group in per_run.groupby("algorithm"):
        row: dict[str, float | int | str] = {
            "algorithm": algorithm,
            "training_seeds": int(len(group)),
        }
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_min"] = float(values.min())
            row[f"{metric}_max"] = float(values.max())
        rows.append(row)
    fixed = frame[frame.algorithm == "fixed_grid"]
    if not fixed.empty:
        row = {"algorithm": "fixed_grid", "training_seeds": 0}
        for metric in METRICS:
            values = fixed[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_min"] = float(values.min())
            row[f"{metric}_max"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows)


def compare_with_dual(frame: pd.DataFrame) -> pd.DataFrame:
    learned = frame[frame.train_seed >= 0]
    per_run = learned.groupby(["algorithm", "train_seed"], as_index=False)[list(METRICS)].mean()
    dual = per_run[per_run.algorithm == "dual"].set_index("train_seed")
    rows = []
    comparisons = sorted(set(per_run.algorithm) - {"dual"})
    for comparison in comparisons:
        other = per_run[per_run.algorithm == comparison].set_index("train_seed")
        common = dual.index.intersection(other.index)
        for metric in METRICS:
            if metric == "reward":
                advantage = dual.loc[common, metric] - other.loc[common, metric]
            else:
                advantage = other.loc[common, metric] - dual.loc[common, metric]
            denominator = max(abs(float(other.loc[common, metric].mean())), 1e-12)
            rows.append(
                {
                    "comparison": comparison,
                    "metric": metric,
                    "pairs": int(len(common)),
                    "advantage_mean": float(advantage.mean()),
                    "advantage_min": float(advantage.min()),
                    "advantage_max": float(advantage.max()),
                    "positive_pairs": int((advantage > 0).sum()),
                    "relative_advantage_percent": float(100.0 * advantage.mean() / denominator),
                }
            )

    fixed = frame[frame.algorithm == "fixed_grid"]
    if not fixed.empty:
        fixed_mean = fixed[list(METRICS)].mean()
        for metric in METRICS:
            if metric == "reward":
                advantage = dual[metric] - fixed_mean[metric]
            else:
                advantage = fixed_mean[metric] - dual[metric]
            denominator = max(abs(float(fixed_mean[metric])), 1e-12)
            rows.append(
                {
                    "comparison": "fixed_grid",
                    "metric": metric,
                    "pairs": int(len(advantage)),
                    "advantage_mean": float(advantage.mean()),
                    "advantage_min": float(advantage.min()),
                    "advantage_max": float(advantage.max()),
                    "positive_pairs": int((advantage > 0).sum()),
                    "relative_advantage_percent": float(100.0 * advantage.mean() / denominator),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmation", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.confirmation)
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    summary = summarize_runs(frame)
    comparison = compare_with_dual(frame)
    summary.to_csv(root / "performance_summary.csv", index=False)
    comparison.to_csv(root / "dual_comparisons.csv", index=False)
    report = {
        "summary": summary.to_dict(orient="records"),
        "comparisons": comparison.to_dict(orient="records"),
    }
    (root / "paper_result_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
