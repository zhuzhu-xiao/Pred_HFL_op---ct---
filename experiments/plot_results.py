from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


LABELS = {
    "dual": "Dual-Factor PPO",
    "single_joint": "Single-Joint PPO",
    "single": "Single-Factor PPO",
    "fixed_grid": "Fixed-Grid",
}
COLORS = {
    "dual": "#1368CE",
    "single_joint": "#E45756",
    "single": "#F3A712",
    "fixed_grid": "#4C956C",
}
ORDER = ["dual", "single_joint", "single", "fixed_grid"]


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if len(values) < 2 or np.allclose(values.std(ddof=1), 0.0):
        return mean, 0.0
    half = stats.t.ppf(0.975, len(values) - 1) * stats.sem(values)
    return mean, half


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 140,
            "savefig.dpi": 300,
        }
    )


def save(fig, directory: Path, stem: str):
    fig.tight_layout()
    fig.savefig(directory / f"{stem}.png", bbox_inches="tight")
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def convergence(training: pd.DataFrame, directory: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for method in ORDER[:3]:
        group = training[training.algorithm == method]
        for ax, metric, ylabel in [
            (axes[0], "reward", "Training return (higher is better)"),
            (axes[1], "shield_intervention", "Shield intervention rate"),
        ]:
            pivot = group.pivot(index="step", columns="train_seed", values=metric)
            mean = pivot.mean(axis=1)
            sem = pivot.sem(axis=1)
            critical = stats.t.ppf(0.975, max(1, pivot.shape[1] - 1))
            half = critical * sem
            ax.plot(mean.index, mean.values, label=LABELS[method], color=COLORS[method], lw=2)
            ax.fill_between(
                mean.index,
                mean.values - half.values,
                mean.values + half.values,
                color=COLORS[method],
                alpha=0.16,
            )
            ax.set_xlabel("Environment steps")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    axes[0].set_title("(a) Convergence")
    axes[1].set_title("(b) Dependence on the shield")
    save(fig, directory, "fig1_convergence")


def performance(frame: pd.DataFrame, directory: Path):
    per_run = frame.groupby(["method", "train_seed"], as_index=False).mean(numeric_only=True)
    metrics = [
        ("reward", "Return", True),
        ("service_cost", "Service cost", False),
        ("mean_delay_s", "Delay (s)", False),
        ("mean_energy_j", "Energy (J)", False),
        ("mutual_information", "Mutual information (nat)", False),
        ("shield_intervention", "Shield intervention", False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.0))
    for ax, (metric, title, _) in zip(axes.ravel(), metrics, strict=True):
        means, errors = [], []
        for method in ORDER:
            values = per_run[per_run.method == method][metric]
            mean, half = mean_ci(values)
            means.append(mean)
            errors.append(half)
        ax.bar(
            np.arange(len(ORDER)),
            means,
            yerr=errors,
            color=[COLORS[m] for m in ORDER],
            capsize=3,
            alpha=0.9,
        )
        ax.set_xticks(np.arange(len(ORDER)), ["Dual", "Joint", "Factor", "Fixed"], rotation=18)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    save(fig, directory, "fig2_performance")


def tradeoff(frame: pd.DataFrame, directory: Path):
    per_run = frame.groupby(["method", "train_seed"], as_index=False).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for method in ORDER:
        g = per_run[per_run.method == method]
        axes[0].scatter(
            g.mutual_information,
            g.service_cost,
            label=LABELS[method],
            color=COLORS[method],
            s=34,
            alpha=0.8,
        )
    axes[0].set_xlabel("Mutual information (nat, lower is better)")
    axes[0].set_ylabel("Service cost (lower is better)")
    axes[0].set_title("(a) Privacy-service trade-off")
    axes[0].grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)

    dual = frame[frame.method == "dual"]
    for seed, group in dual.groupby("train_seed"):
        axes[1].scatter(
            group.normalized_workload,
            group.epsilon,
            color=COLORS["dual"],
            s=10,
            alpha=0.18,
        )
    x = dual.normalized_workload.to_numpy()
    y = dual.epsilon.to_numpy()
    if np.std(x) > 0:
        coefficient = np.polyfit(x, y, 1)
        xx = np.linspace(x.min(), x.max(), 100)
        axes[1].plot(xx, np.polyval(coefficient, xx), color="#0B3C75", lw=2)
        corr = stats.pearsonr(x, y)
        axes[1].text(
            0.03,
            0.95,
            f"Pearson r={corr.statistic:.2f}",
            transform=axes[1].transAxes,
            va="top",
        )
    axes[1].set_xlabel("Normalized workload")
    axes[1].set_ylabel("Mean privacy budget")
    axes[1].set_title("(b) Budget-workload diagnostic")
    axes[1].grid(alpha=0.2)
    save(fig, directory, "fig3_tradeoff_dynamic")


def ablation(frame: pd.DataFrame, raw: pd.DataFrame, directory: Path):
    main = frame.groupby(["method", "train_seed"], as_index=False).mean(numeric_only=True)
    no = raw.groupby(["method", "train_seed"], as_index=False).mean(numeric_only=True)
    methods = ORDER[:3]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5))
    width = 0.35
    x = np.arange(len(methods))
    for ax, metric, title in [
        (axes[0], "reward", "Return"),
        (axes[1], "timeout_rate", "Timeout rate"),
    ]:
        for offset, source, label, hatch in [
            (-width / 2, main, "Shield on", ""),
            (width / 2, no, "Shield off", "//"),
        ]:
            means, errors = [], []
            for method in methods:
                mean, half = mean_ci(source[source.method == method][metric])
                means.append(mean)
                errors.append(half)
            ax.bar(
                x + offset,
                means,
                width,
                yerr=errors,
                color=[COLORS[m] for m in methods],
                alpha=0.85,
                capsize=3,
                label=label,
                hatch=hatch,
            )
        ax.set_xticks(x, ["Dual", "Joint", "Factor"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)
    save(fig, directory, "fig4_shield_ablation")


def audit(frame: pd.DataFrame, audit_frame: pd.DataFrame, directory: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))
    axes[0].plot(audit_frame.epsilon, audit_frame.epsilon, "--", color="black", label="Declared bound")
    axes[0].plot(
        audit_frame.epsilon,
        audit_frame.max_log_ratio,
        marker="o",
        color=COLORS["dual"],
        label="Exhaustive maximum",
    )
    axes[0].set_xlabel("Privacy budget epsilon")
    axes[0].set_ylabel("Maximum log-ratio")
    axes[0].set_title("(a) Metric-DP audit")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.2)

    for method in ORDER:
        method_frame = frame[frame.method == method]
        # Fixed-Grid is duplicated across training-seed labels only to support
        # paired comparisons.  Remove those artificial copies, but preserve
        # genuine repeated values (especially windows that exactly hit 9).
        if method == "fixed_grid":
            method_frame = method_frame.drop_duplicates(subset=["seed"])
        values = np.sort(method_frame.max_window_sum.to_numpy())
        y = np.arange(1, len(values) + 1) / len(values)
        axes[1].step(values, y, where="post", label=LABELS[method], color=COLORS[method])
    axes[1].axvline(9.0, color="black", ls="--", label="Window limit")
    axes[1].set_xlabel("Maximum length-10 budget sum")
    axes[1].set_ylabel("Empirical CDF")
    axes[1].set_title("(b) Trajectory-budget audit")
    axes[1].grid(alpha=0.2)
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, directory, "fig5_privacy_audit")


def policy_behavior(trace: pd.DataFrame, directory: Path):
    trace = trace.copy()
    trace["workload_bin"] = pd.qcut(
        trace.workload, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop"
    )
    per_seed = (
        trace.groupby(["train_seed", "workload_bin"], observed=True)
        .agg(epsilon=("epsilon", "mean"))
        .reset_index()
    )
    template = (
        trace.groupby(["workload_bin", "template"], observed=True)
        .size()
        .rename("count")
        .reset_index()
    )
    template["rate"] = template.groupby("workload_bin", observed=True)["count"].transform(
        lambda x: x / x.sum()
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))
    bins = [str(x) for x in per_seed.workload_bin.cat.categories]
    means, errors = [], []
    for b in per_seed.workload_bin.cat.categories:
        mean, half = mean_ci(per_seed[per_seed.workload_bin == b].epsilon)
        means.append(mean)
        errors.append(half)
    axes[0].errorbar(bins, means, yerr=errors, marker="o", color=COLORS["dual"], capsize=3)
    axes[0].set_xlabel("Individual workload quartile")
    axes[0].set_ylabel("Executed privacy budget")
    axes[0].set_title("(a) Budget response")
    axes[0].grid(alpha=0.2)

    bottom = np.zeros(len(bins))
    template_colors = ["#7AA6DC", "#5BB98C", "#E89B63"]
    for k in range(3):
        values = []
        for b in per_seed.workload_bin.cat.categories:
            row = template[(template.workload_bin == b) & (template.template == k)]
            values.append(float(row.rate.iloc[0]) if len(row) else 0.0)
        axes[1].bar(bins, values, bottom=bottom, color=template_colors[k], label=f"Template {k}")
        bottom += np.asarray(values)
    axes[1].set_xlabel("Individual workload quartile")
    axes[1].set_ylabel("Selection rate")
    axes[1].set_title("(b) Template behavior")
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, directory, "fig6_policy_behavior")


def fixed_grid_landscape(validation: pd.DataFrame, selected: dict, directory: Path):
    grouped = validation.groupby("method", as_index=False).mean(numeric_only=True)
    parsed = grouped.method.str.extract(r"fixed_k(?P<template>[0-2])_e(?P<nominal>[0-9.]+)")
    grouped["template"] = parsed.template.astype(int)
    grouped["nominal"] = parsed.nominal.astype(float)
    selected_method = selected["method"]
    template_names = ["Neutral", "Service-balanced", "Service-focused"]
    template_colors = ["#7AA6DC", "#5BB98C", "#E89B63"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))
    for template in range(3):
        group = grouped[grouped.template == template].sort_values("nominal")
        axes[0].plot(
            group.nominal,
            group.reward,
            marker="o",
            color=template_colors[template],
            label=template_names[template],
        )
        axes[1].plot(
            group.mutual_information,
            group.service_cost,
            marker="o",
            color=template_colors[template],
            label=template_names[template],
        )
    chosen = grouped[grouped.method == selected_method].iloc[0]
    axes[0].scatter(
        [chosen.nominal], [chosen.reward], marker="*", s=180, color="#B32222", zorder=5,
        label="Selected on validation",
    )
    axes[1].scatter(
        [chosen.mutual_information], [chosen.service_cost], marker="*", s=180,
        color="#B32222", zorder=5,
    )
    axes[0].set_xlabel("Nominal privacy budget")
    axes[0].set_ylabel("Validation return")
    axes[0].set_title("(a) Complete fixed-grid selection")
    axes[1].set_xlabel("Mutual information (nat)")
    axes[1].set_ylabel("Service cost")
    axes[1].set_title("(b) Privacy-service landscape")
    for ax in axes:
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, directory, "fig7_fixed_grid_validation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/formal")
    args = parser.parse_args()
    root = Path(args.root)
    directory = root / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    training = pd.read_csv(root / "all_training.csv")
    frame = pd.read_csv(root / "confirmation_with_fixed.csv")
    raw = pd.read_csv(root / "confirmation_no_shield_with_fixed.csv")
    audit_frame = pd.read_csv(root / "privacy_audit.csv")
    style()
    convergence(training, directory)
    performance(frame, directory)
    tradeoff(frame, directory)
    ablation(frame, raw, directory)
    audit(frame, audit_frame, directory)
    trace_path = root / "dual_policy_trace.csv"
    if trace_path.exists():
        policy_behavior(pd.read_csv(trace_path), directory)
    validation_path = root / "fixed_grid_validation.csv"
    selection_path = root / "fixed_grid_selection.json"
    if validation_path.exists() and selection_path.exists():
        fixed_grid_landscape(
            pd.read_csv(validation_path),
            json.loads(selection_path.read_text(encoding="utf-8")),
            directory,
        )
    print(f"Figures written to {directory}")


if __name__ == "__main__":
    main()
