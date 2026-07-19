from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


METRICS = [
    "reward",
    "service_cost",
    "mean_delay_s",
    "mean_energy_j",
    "timeout_rate",
    "mutual_information",
    "epsilon",
    "distortion_m",
    "shield_intervention",
    "shield_action_gap",
    "max_window_sum",
]


def ci(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or np.allclose(values.std(ddof=1), 0.0):
        return float(values.mean()), float(values.mean())
    low, high = stats.t.interval(
        0.95, len(values) - 1, loc=values.mean(), scale=stats.sem(values)
    )
    return float(low), float(high)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    per_run = frame.groupby(["method", "train_seed"], as_index=False)[METRICS].mean()
    rows = []
    for method, group in per_run.groupby("method"):
        row = {"method": method, "n_training_seeds": len(group)}
        for metric in METRICS:
            values = group[metric].to_numpy()
            low, high = ci(values)
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def compare(frame: pd.DataFrame, reference: str = "dual") -> pd.DataFrame:
    per_run = frame.groupby(["method", "train_seed"], as_index=False)[METRICS].mean()
    ref = per_run[per_run.method == reference].set_index("train_seed")
    rows = []
    for method in sorted(set(per_run.method) - {reference}):
        other = per_run[per_run.method == method].set_index("train_seed")
        common = ref.index.intersection(other.index)
        for metric in METRICS:
            # Positive means that the dual method is better for every reported metric.
            if metric == "reward":
                diff = ref.loc[common, metric] - other.loc[common, metric]
            else:
                diff = other.loc[common, metric] - ref.loc[common, metric]
            low, high = ci(diff.to_numpy())
            diff_values = diff.to_numpy(dtype=float)
            if len(diff_values) < 2:
                p_value = float("nan")
                effect_dz = float("nan")
            elif np.allclose(diff_values.std(ddof=1), 0.0):
                p_value = 1.0 if np.isclose(diff_values.mean(), 0.0) else 0.0
                effect_dz = 0.0 if np.isclose(diff_values.mean(), 0.0) else float("nan")
            else:
                p_value = float(stats.ttest_1samp(diff_values, 0.0).pvalue)
                effect_dz = float(diff_values.mean() / diff_values.std(ddof=1))
            rows.append(
                {
                    "reference": reference,
                    "comparison": method,
                    "metric": metric,
                    "n_pairs": len(common),
                    "advantage_mean": diff.mean(),
                    "ci_low": low,
                    "ci_high": high,
                    "positive_pairs": int((diff > 0).sum()),
                    "p_value_two_sided": p_value,
                    "cohen_dz": effect_dz,
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/formal")
    args = parser.parse_args()
    root = Path(args.root)
    frame = pd.read_csv(root / "all_confirmation.csv")
    raw = pd.read_csv(root / "all_confirmation_no_shield.csv")
    summary = summarize(frame)
    comparisons = compare(frame)
    raw_summary = summarize(raw)
    raw_comparisons = compare(raw)
    summary.to_csv(root / "summary.csv", index=False)
    comparisons.to_csv(root / "comparisons.csv", index=False)
    raw_summary.to_csv(root / "summary_no_shield.csv", index=False)
    raw_comparisons.to_csv(root / "comparisons_no_shield.csv", index=False)
    report = {
        "primary_reward_comparisons": comparisons[
            comparisons.metric == "reward"
        ].to_dict(orient="records"),
        "raw_reward_comparisons": raw_comparisons[
            raw_comparisons.metric == "reward"
        ].to_dict(orient="records"),
    }
    (root / "statistical_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
