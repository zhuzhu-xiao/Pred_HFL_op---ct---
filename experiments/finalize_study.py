from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analyze_results import ci, compare, summarize
from config import ExperimentConfig
from evaluate import evaluate
from mec_env import MECEnvironment


def duplicate_fixed(frame: pd.DataFrame, train_seeds: list[int]) -> pd.DataFrame:
    copies = []
    for seed in train_seeds:
        copy = frame.copy()
        copy["method"] = "fixed_grid"
        copy.insert(1, "train_seed", seed)
        copies.append(copy)
    return pd.concat(copies, ignore_index=True)


def analyze_convergence(training: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize predeclared training outcomes at the training-seed level."""
    rows = []
    for (algorithm, seed), group in training.groupby(["algorithm", "train_seed"]):
        group = group.sort_values("step")
        rows.append(
            {
                "method": algorithm,
                "train_seed": int(seed),
                "final_reward": float(group.iloc[-1].reward),
                # Each logged point summarizes an equal 1024-step rollout, so
                # their mean is the full-training average return.
                "training_reward_mean": float(group.reward.mean()),
                "final_shield_intervention": float(group.iloc[-1].shield_intervention),
                "training_shield_intervention_mean": float(
                    group.shield_intervention.mean()
                ),
            }
        )
    per_run = pd.DataFrame(rows)
    metrics = [
        "final_reward",
        "training_reward_mean",
        "final_shield_intervention",
        "training_shield_intervention_mean",
    ]
    summary_rows = []
    for method, group in per_run.groupby("method"):
        row = {"method": method, "n_training_seeds": len(group)}
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            low, high = ci(values)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        summary_rows.append(row)

    comparison_rows = []
    ref = per_run[per_run.method == "dual"].set_index("train_seed")
    for method in sorted(set(per_run.method) - {"dual"}):
        other = per_run[per_run.method == method].set_index("train_seed")
        common = ref.index.intersection(other.index)
        for metric in metrics:
            if metric in ("final_reward", "training_reward_mean"):
                diff = ref.loc[common, metric] - other.loc[common, metric]
            else:
                diff = other.loc[common, metric] - ref.loc[common, metric]
            values = diff.to_numpy(dtype=float)
            low, high = ci(values)
            comparison_rows.append(
                {
                    "reference": "dual",
                    "comparison": method,
                    "metric": metric,
                    "n_pairs": len(values),
                    "advantage_mean": float(values.mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "positive_pairs": int((values > 0).sum()),
                    "p_value_two_sided": float(stats.ttest_1samp(values, 0.0).pvalue),
                    "cohen_dz": float(values.mean() / values.std(ddof=1)),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(comparison_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/formal")
    parser.add_argument("--config", default="study_config.yaml")
    parser.add_argument("--confirmation-seeds", default="10000:10030")
    args = parser.parse_args()
    root = Path(args.root)
    cfg = ExperimentConfig.load(args.config)
    start, stop = map(int, args.confirmation_seeds.split(":"))
    confirmation_seeds = list(range(start, stop))

    learned = pd.read_csv(root / "all_confirmation.csv")
    learned_raw = pd.read_csv(root / "all_confirmation_no_shield.csv")
    train_seeds = sorted(learned.train_seed.unique().astype(int).tolist())
    selected = json.loads((root / "fixed_grid_selection.json").read_text(encoding="utf-8"))
    fixed_method = selected["method"]
    fixed = evaluate(
        cfg,
        confirmation_seeds,
        baseline=fixed_method,
        use_shield=True,
        deterministic=False,
    )
    fixed_raw = evaluate(
        cfg,
        confirmation_seeds,
        baseline=fixed_method,
        use_shield=False,
        deterministic=False,
    )
    fixed.to_csv(root / "fixed_grid_confirmation.csv", index=False)
    fixed_raw.to_csv(root / "fixed_grid_confirmation_no_shield.csv", index=False)
    combined = pd.concat([learned, duplicate_fixed(fixed, train_seeds)], ignore_index=True)
    combined_raw = pd.concat(
        [learned_raw, duplicate_fixed(fixed_raw, train_seeds)], ignore_index=True
    )
    combined.to_csv(root / "confirmation_with_fixed.csv", index=False)
    combined_raw.to_csv(root / "confirmation_no_shield_with_fixed.csv", index=False)

    summary = summarize(combined)
    comparisons = compare(combined)
    raw_summary = summarize(combined_raw)
    raw_comparisons = compare(combined_raw)
    summary.to_csv(root / "summary.csv", index=False)
    comparisons.to_csv(root / "comparisons.csv", index=False)
    raw_summary.to_csv(root / "summary_no_shield.csv", index=False)
    raw_comparisons.to_csv(root / "comparisons_no_shield.csv", index=False)

    training = pd.read_csv(root / "all_training.csv")
    convergence_summary, convergence_comparisons = analyze_convergence(training)
    convergence_summary.to_csv(root / "convergence_summary.csv", index=False)
    convergence_comparisons.to_csv(root / "convergence_comparisons.csv", index=False)
    diagnostic_columns = [
        column
        for column in training.columns
        if column.endswith("_kl") or column.endswith("_clip")
    ]
    (
        training.groupby("algorithm", as_index=False)[diagnostic_columns]
        .mean(numeric_only=True)
        .to_csv(root / "optimizer_diagnostics.csv", index=False)
    )

    env = MECEnvironment(cfg.env, 0)
    audit_rows = []
    for epsilon in np.linspace(0.0, cfg.env.epsilon_max, 16):
        audit = env.privacy.audit(float(epsilon))
        audit_rows.append(audit.__dict__)
    pd.DataFrame(audit_rows).to_csv(root / "privacy_audit.csv", index=False)

    report = {
        "fixed_grid_selected": selected,
        "primary_reward": comparisons[comparisons.metric == "reward"].to_dict(
            orient="records"
        ),
        "raw_reward": raw_comparisons[raw_comparisons.metric == "reward"].to_dict(
            orient="records"
        ),
        "primary_timeout": comparisons[
            comparisons.metric == "timeout_rate"
        ].to_dict(orient="records"),
        "convergence_final_reward": convergence_comparisons[
            convergence_comparisons.metric == "final_reward"
        ].to_dict(orient="records"),
        "privacy_audit_passed": bool(pd.DataFrame(audit_rows).passed.all()),
        "max_window_sum": float(combined.max_window_sum.max()),
    }
    (root / "statistical_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
