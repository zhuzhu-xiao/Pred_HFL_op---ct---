from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ExperimentConfig
from mec_env import MECEnvironment


ORDER = ["dual", "single_joint", "single", "fixed_grid"]
LABEL = {
    "dual": "Dual-Factor",
    "single_joint": "Single-Joint",
    "single": "Single-Factor",
    "fixed_grid": "Fixed-Grid",
}
COLOR = {
    "dual": "#d1495b",
    "single_joint": "#3973ac",
    "single": "#5b9a68",
    "fixed_grid": "#7a6f9b",
}


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def save_figure(fig: plt.Figure, root: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(root / f"{name}.png", bbox_inches="tight")
    fig.savefig(root / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_convergence(root: Path, figures: Path) -> None:
    episodes = pd.read_csv(root / "all_episode_returns.csv")
    checkpoints = pd.read_csv(root / "all_checkpoint_evaluation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    for algorithm in ORDER[:3]:
        subset = episodes[episodes.algorithm == algorithm]
        for index, (seed, group) in enumerate(subset.groupby("train_seed")):
            group = group.sort_values("end_step")
            axes[0].plot(
                group.end_step,
                group.episode_return,
                color=COLOR[algorithm],
                alpha=0.28,
                linewidth=0.42,
                label=LABEL[algorithm] if index == 0 else None,
            )
        checkpoint_subset = checkpoints[checkpoints.algorithm == algorithm]
        evaluated = (
            checkpoint_subset.groupby(["train_seed", "checkpoint_step"], as_index=False)
            .reward.mean()
            .sort_values("checkpoint_step")
        )
        for index, (seed, group) in enumerate(evaluated.groupby("train_seed")):
            axes[1].plot(
                group.checkpoint_step,
                group.reward,
                marker="o",
                markersize=2.6,
                linewidth=1.05,
                alpha=0.75,
                color=COLOR[algorithm],
                label=LABEL[algorithm] if index == 0 else None,
            )
    axes[0].set_title("(a) 原始回合回报（无平滑）")
    axes[0].set_xlabel("环境时隙")
    axes[0].set_ylabel("回合累计回报")
    axes[1].set_title("(b) 原始检查点评估回报（无平滑）")
    axes[1].set_xlabel("环境时隙")
    axes[1].set_ylabel("每时隙平均回报")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    save_figure(fig, figures, "fig1_convergence_raw")


def per_method_values(frame: pd.DataFrame, metric: str) -> dict[str, np.ndarray]:
    values: dict[str, np.ndarray] = {}
    for algorithm in ORDER:
        subset = frame[frame.algorithm == algorithm]
        if subset.empty:
            continue
        if algorithm == "fixed_grid":
            values[algorithm] = np.asarray([subset[metric].mean()])
        else:
            values[algorithm] = (
                subset.groupby("train_seed")[metric].mean().to_numpy(dtype=float)
            )
    return values


def plot_performance(confirmation: Path, figures: Path) -> None:
    frame = pd.read_csv(confirmation)
    metrics = [
        ("reward", "回报", False),
        ("service_cost", "服务成本", True),
        ("mean_delay_s", "时延 / s", True),
        ("mean_energy_j", "能耗 / J", True),
        ("timeout_rate", "超时率", True),
        ("mutual_information", "互信息 / nat", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.2))
    for axis, (metric, title, lower_better) in zip(axes.ravel(), metrics, strict=True):
        method_values = per_method_values(frame, metric)
        methods = [method for method in ORDER if method in method_values]
        means = np.asarray([method_values[method].mean() for method in methods])
        lower = np.asarray(
            [means[i] - method_values[method].min() for i, method in enumerate(methods)]
        )
        upper = np.asarray(
            [method_values[method].max() - means[i] for i, method in enumerate(methods)]
        )
        axis.bar(
            np.arange(len(methods)),
            means,
            yerr=np.vstack([lower, upper]),
            capsize=3,
            color=[COLOR[method] for method in methods],
            alpha=0.9,
        )
        axis.set_xticks(np.arange(len(methods)), [LABEL[method] for method in methods], rotation=18)
        axis.set_title(title + ("（越低越好）" if lower_better else "（越高越好）"))
        axis.grid(axis="y", alpha=0.2)
    save_figure(fig, figures, "fig2_confirmation_performance")


def scenario_level(name: str) -> float:
    if name.endswith("_low"):
        return 0.0
    if name.endswith("_base"):
        return 1.0
    if name.endswith("_high"):
        return 2.0
    return float(name.rsplit("_", 1)[1])


def plot_scenarios(scenarios: Path, figures: Path) -> None:
    frame = pd.read_csv(scenarios)
    panels = [
        ("privacy_total_", "reward", "窗口总预算", "回报"),
        ("privacy_total_", "mutual_information", "窗口总预算", "互信息 / nat"),
        ("load_", "reward", "任务负载", "回报"),
        ("load_", "timeout_rate", "任务负载", "超时率"),
        ("resource_", "reward", "服务器容量倍率", "回报"),
        ("resource_", "mean_delay_s", "服务器容量倍率", "时延 / s"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.2))
    for axis, (prefix, metric, xlabel, ylabel) in zip(axes.ravel(), panels, strict=True):
        subset = frame[frame.scenario.str.startswith(prefix)].copy()
        subset["level_value"] = subset.scenario.map(scenario_level)
        for algorithm in ORDER:
            group = subset[subset.algorithm == algorithm]
            if group.empty:
                continue
            summary = group.groupby("level_value", as_index=False)[metric].mean().sort_values("level_value")
            axis.plot(
                summary.level_value,
                summary[metric],
                marker="o",
                linewidth=1.5,
                color=COLOR[algorithm],
                label=LABEL[algorithm],
            )
        if prefix == "load_":
            axis.set_xticks([0, 1, 2], ["低", "基准", "高"])
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False, ncol=2)
    save_figure(fig, figures, "fig3_scenario_robustness")


def plot_response(response: Path, figures: Path) -> None:
    frame = pd.read_csv(response)
    panels = [
        ("workload_mbit", "template_2_prob", "任务量 / Mbit", "service-focused 概率"),
        ("workload_mbit", "epsilon_proposal", "任务量 / Mbit", "预算提议均值"),
        ("workload_mbit", "alpha_mean", "任务量 / Mbit", "卸载比例均值"),
        ("server_2_temporary_load", "server_2_prob", "服务器 2 临时用户数", "选择服务器 2 的概率"),
        ("remaining_budget_fraction", "epsilon_proposal", "窗口剩余预算比例", "预算提议均值"),
        ("remaining_budget_fraction", "epsilon_executed", "窗口剩余预算比例", "执行预算均值"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.2))
    for axis, (sweep, metric, xlabel, ylabel) in zip(axes.ravel(), panels, strict=True):
        subset = frame[frame.sweep == sweep]
        grouped = subset.groupby("level")[metric]
        mean = grouped.mean().sort_index()
        minimum = grouped.min().reindex(mean.index)
        maximum = grouped.max().reindex(mean.index)
        x = mean.index.to_numpy(dtype=float)
        axis.plot(x, mean.to_numpy(), marker="o", color=COLOR["dual"], linewidth=1.6)
        axis.fill_between(x, minimum.to_numpy(), maximum.to_numpy(), color=COLOR["dual"], alpha=0.18)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.2)
    save_figure(fig, figures, "fig4_counterfactual_response")


def plot_audit(config_path: Path, fixed_grid: Path, confirmation: Path, figures: Path) -> None:
    config = ExperimentConfig.load(config_path)
    env = MECEnvironment(config.env, 1)
    eps_values = np.linspace(0.0, config.env.epsilon_max, 16)
    audit = [env.privacy.audit(float(epsilon)) for epsilon in eps_values]
    fixed = pd.read_csv(fixed_grid)
    means = fixed.groupby("method", as_index=False).mean(numeric_only=True)
    parsed = means.method.str.extract(r"fixed_k(?P<template>[0-2])_e(?P<epsilon>[0-9.]+)")
    means["template"] = parsed.template.astype(int)
    means["epsilon_value"] = parsed.epsilon.astype(float)
    reward_grid = means.pivot(index="template", columns="epsilon_value", values="reward")
    confirmation_frame = pd.read_csv(confirmation)

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0))
    axes[0].plot(eps_values, [value.max_log_ratio for value in audit], marker="o", label="审计最大值")
    axes[0].plot(eps_values, eps_values, linestyle="--", color="black", label="声明上界")
    axes[0].set_xlabel("单时隙预算")
    axes[0].set_ylabel("最大 log-ratio")
    axes[0].legend(frameon=False)
    image = axes[1].imshow(reward_grid.to_numpy(), aspect="auto", cmap="viridis")
    axes[1].set_xticks(np.arange(len(reward_grid.columns)), [f"{x:g}" for x in reward_grid.columns])
    axes[1].set_yticks(np.arange(3), ["neutral", "balanced", "focused"])
    axes[1].set_xlabel("固定名义预算")
    axes[1].set_title("固定网格回报")
    fig.colorbar(image, ax=axes[1], fraction=0.046)
    window = confirmation_frame.groupby("algorithm").max_window_sum.max()
    methods = [method for method in ORDER if method in window.index]
    axes[2].bar(
        np.arange(len(methods)),
        [window[method] for method in methods],
        color=[COLOR[method] for method in methods],
    )
    axes[2].axhline(config.env.privacy_total, linestyle="--", color="black", label="窗口上界")
    axes[2].set_xticks(np.arange(len(methods)), [LABEL[method] for method in methods], rotation=18)
    axes[2].set_ylabel("最大窗口预算和")
    axes[2].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.15)
    save_figure(fig, figures, "fig5_privacy_and_grid_audit")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="paper_config.yaml")
    parser.add_argument("--training-root", required=True)
    parser.add_argument("--confirmation", required=True)
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--response", required=True)
    parser.add_argument("--fixed-grid", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    configure_plotting()
    figures = Path(args.output)
    figures.mkdir(parents=True, exist_ok=True)
    plot_convergence(Path(args.training_root), figures)
    plot_performance(Path(args.confirmation), figures)
    plot_scenarios(Path(args.scenarios), figures)
    plot_response(Path(args.response), figures)
    plot_audit(
        Path(args.config),
        Path(args.fixed_grid),
        Path(args.confirmation),
        figures,
    )


if __name__ == "__main__":
    main()
