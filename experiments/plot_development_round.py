from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ORDER = ["dual", "single_joint", "single"]
LABELS = {
    "dual": "Dual-Factor",
    "single_joint": "Single-Joint",
    "single": "Single-Factor",
}
COLORS = {
    "dual": "#D1495B",
    "single_joint": "#3973AC",
    "single": "#5B9A68",
}


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def save(fig: plt.Figure, output: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(output / f"{stem}.png", bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def require_columns(frame: pd.DataFrame, columns: list[str], source: Path) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source} missing columns: {missing}")


def plot_convergence(root: Path, output: Path) -> None:
    episode_path = root / "all_episode_returns.csv"
    checkpoint_path = root / "all_checkpoint_evaluation.csv"
    episodes = pd.read_csv(episode_path)
    checkpoints = pd.read_csv(checkpoint_path)
    require_columns(
        episodes,
        ["algorithm", "train_seed", "end_step", "episode_return"],
        episode_path,
    )
    require_columns(
        checkpoints,
        ["algorithm", "train_seed", "checkpoint_step", "seed", "reward"],
        checkpoint_path,
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.3))
    for algorithm in ORDER:
        episode_group = episodes[episodes.algorithm == algorithm].sort_values("end_step")
        axes[0].plot(
            episode_group.end_step,
            episode_group.episode_return,
            color=COLORS[algorithm],
            linewidth=0.42,
            alpha=0.58,
            label=LABELS[algorithm],
        )

        checkpoint_group = checkpoints[checkpoints.algorithm == algorithm]
        checkpoint_mean = (
            checkpoint_group.groupby("checkpoint_step", as_index=False).reward.mean()
            .sort_values("checkpoint_step")
        )
        axes[1].plot(
            checkpoint_mean.checkpoint_step,
            checkpoint_mean.reward,
            marker="o",
            markersize=2.8,
            linewidth=1.25,
            color=COLORS[algorithm],
            label=LABELS[algorithm],
        )

    axes[0].set_title("(a) 原始回合累计回报（全部回合，无平滑）")
    axes[0].set_xlabel("环境时隙")
    axes[0].set_ylabel("回合累计回报")
    axes[1].set_title("(b) 固定场景检查点回报（无时间平滑）")
    axes[1].set_xlabel("环境时隙")
    axes[1].set_ylabel("每时隙平均回报")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    save(fig, output, "fig1_convergence_raw")


def plot_performance(root: Path, output: Path) -> None:
    source = root / "all_development.csv"
    frame = pd.read_csv(source)
    metrics = [
        ("reward", "回报（越高越好）", "{:.3f}"),
        ("service_cost", "服务成本（越低越好）", "{:.3f}"),
        ("mean_delay_s", "平均时延 / s", "{:.3f}"),
        ("mean_energy_j", "平均能耗 / J", "{:.3f}"),
        ("mutual_information", "互信息 / nat", "{:.3f}"),
        ("max_window_sum", "最大窗口预算和", "{:.2f}"),
    ]
    require_columns(
        frame,
        ["algorithm", "seed"] + [metric for metric, _, _ in metrics],
        source,
    )

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2))
    for axis, (metric, title, number_format) in zip(axes.ravel(), metrics, strict=True):
        values = [frame.loc[frame.algorithm == algorithm, metric] for algorithm in ORDER]
        means = np.asarray([value.mean() for value in values], dtype=float)
        stds = np.asarray([value.std(ddof=1) for value in values], dtype=float)
        x = np.arange(len(ORDER))
        bars = axis.bar(
            x,
            means,
            yerr=stds,
            capsize=3,
            color=[COLORS[algorithm] for algorithm in ORDER],
            alpha=0.9,
        )
        axis.set_xticks(x, [LABELS[algorithm] for algorithm in ORDER], rotation=14)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
        axis.bar_label(bars, labels=[number_format.format(value) for value in means], padding=3, fontsize=8)
        if metric == "max_window_sum":
            axis.axhline(9.0, color="black", linestyle="--", linewidth=1.0, label="窗口上限 9")
            axis.legend(frameon=False, fontsize=8)
    fig.suptitle("开发场景终点性能（误差线：12 个固定场景的标准差）", y=1.01)
    save(fig, output, "fig2_endpoint_performance")


def plot_tradeoff_and_budget(root: Path, output: Path) -> None:
    source = root / "all_development.csv"
    frame = pd.read_csv(source)
    require_columns(
        frame,
        ["algorithm", "service_cost", "mutual_information", "max_window_sum", "epsilon"],
        source,
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    for algorithm in ORDER:
        group = frame[frame.algorithm == algorithm]
        axes[0].scatter(
            group.mutual_information,
            group.service_cost,
            s=28,
            alpha=0.62,
            color=COLORS[algorithm],
            label=LABELS[algorithm],
        )
        axes[0].scatter(
            [group.mutual_information.mean()],
            [group.service_cost.mean()],
            s=110,
            marker="*",
            edgecolor="black",
            linewidth=0.6,
            color=COLORS[algorithm],
        )
    axes[0].set_xlabel("互信息 / nat（越低越好）")
    axes[0].set_ylabel("服务成本（越低越好）")
    axes[0].set_title("(a) 隐私—服务结果")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.2)

    box_values = [frame.loc[frame.algorithm == algorithm, "max_window_sum"] for algorithm in ORDER]
    box = axes[1].boxplot(box_values, patch_artist=True, tick_labels=[LABELS[x] for x in ORDER])
    for patch, algorithm in zip(box["boxes"], ORDER, strict=True):
        patch.set_facecolor(COLORS[algorithm])
        patch.set_alpha(0.75)
    axes[1].axhline(9.0, color="black", linestyle="--", linewidth=1.0, label="窗口上限 9")
    axes[1].set_ylabel("最大长度 10 窗口预算和")
    axes[1].set_title("(b) 滑动窗口预算审计")
    axes[1].tick_params(axis="x", rotation=14)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.2)

    epsilon_values = [frame.loc[frame.algorithm == algorithm, "epsilon"] for algorithm in ORDER]
    violin = axes[2].violinplot(epsilon_values, showmeans=True, showextrema=True)
    for body, algorithm in zip(violin["bodies"], ORDER, strict=True):
        body.set_facecolor(COLORS[algorithm])
        body.set_edgecolor(COLORS[algorithm])
        body.set_alpha(0.65)
    axes[2].set_xticks(np.arange(1, len(ORDER) + 1), [LABELS[x] for x in ORDER], rotation=14)
    axes[2].set_ylabel("每时隙平均执行预算")
    axes[2].set_title("(c) 隐私预算使用")
    axes[2].grid(axis="y", alpha=0.2)
    save(fig, output, "fig3_privacy_service_budget")


def plot_dynamic_response(root: Path, output: Path) -> None:
    source = root / "counterfactual_response.csv"
    frame = pd.read_csv(source)
    require_columns(
        frame,
        [
            "sweep",
            "level",
            "template_0_prob",
            "template_1_prob",
            "template_2_prob",
            "epsilon_proposal",
            "epsilon_executed",
            "alpha_mean",
            "server_2_prob",
        ],
        source,
    )

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2))
    workload = frame[frame.sweep == "workload_mbit"].sort_values("level")
    template_colors = ["#7AA6DC", "#5BB98C", "#E89B63"]
    template_labels = ["模板 0", "模板 1", "模板 2"]
    for index in range(3):
        axes[0, 0].plot(
            workload.level,
            workload[f"template_{index}_prob"],
            marker="o",
            color=template_colors[index],
            label=template_labels[index],
        )
    axes[0, 0].set_title("(a) 模板概率随任务量变化")
    axes[0, 0].set_xlabel("任务量 / Mbit")
    axes[0, 0].set_ylabel("选择概率")
    axes[0, 0].legend(frameon=False, fontsize=8)

    axes[0, 1].plot(workload.level, workload.epsilon_proposal, marker="o", color=COLORS["dual"])
    axes[0, 1].set_title("(b) 预算提议随任务量变化")
    axes[0, 1].set_xlabel("任务量 / Mbit")
    axes[0, 1].set_ylabel("预算提议")

    axes[0, 2].plot(workload.level, workload.alpha_mean, marker="o", color=COLORS["dual"])
    axes[0, 2].set_title("(c) 卸载比例随任务量变化")
    axes[0, 2].set_xlabel("任务量 / Mbit")
    axes[0, 2].set_ylabel("卸载比例")

    temporary = frame[frame.sweep == "server_2_temporary_load"].sort_values("level")
    axes[1, 0].plot(temporary.level, temporary.server_2_prob, marker="o", color=COLORS["dual"])
    axes[1, 0].set_title("(d) 服务器选择对临时负载的响应")
    axes[1, 0].set_xlabel("服务器 2 临时用户数")
    axes[1, 0].set_ylabel("选择服务器 2 的概率")

    budget = frame[frame.sweep == "remaining_budget_fraction"].sort_values("level")
    axes[1, 1].plot(
        budget.level,
        budget.epsilon_proposal,
        marker="o",
        color=COLORS["dual"],
        label="预算提议",
    )
    axes[1, 1].plot(
        budget.level,
        budget.epsilon_executed,
        marker="s",
        color="#7A6F9B",
        label="实际执行",
    )
    axes[1, 1].set_title("(e) 预算决策对剩余预算的响应")
    axes[1, 1].set_xlabel("窗口剩余预算比例")
    axes[1, 1].set_ylabel("隐私预算")
    axes[1, 1].legend(frameon=False, fontsize=8)

    resource = frame[frame.sweep == "server_2_resource_multiplier"].sort_values("level")
    axes[1, 2].plot(resource.level, resource.server_2_prob, marker="o", color=COLORS["dual"])
    axes[1, 2].set_title("(f) 服务器选择对可用资源的响应")
    axes[1, 2].set_xlabel("服务器 2 资源倍率")
    axes[1, 2].set_ylabel("选择服务器 2 的概率")

    for axis in axes.ravel():
        axis.grid(alpha=0.2)
    fig.suptitle("Dual-Factor 终点策略的反事实动态响应", y=1.01)
    save(fig, output, "fig4_counterfactual_response")


def write_summary(root: Path, output: Path) -> None:
    frame = pd.read_csv(root / "all_development.csv")
    metrics = [
        "reward",
        "service_cost",
        "mean_delay_s",
        "mean_energy_j",
        "timeout_rate",
        "mutual_information",
        "epsilon",
        "max_window_sum",
    ]
    summary = frame.groupby("algorithm")[metrics].agg(["mean", "std"])
    summary.to_csv(output / "development_metric_summary.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()

    root = Path(args.root)
    output = Path(args.output) if args.output else root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    configure_plotting()
    plot_convergence(root, output)
    plot_performance(root, output)
    plot_tradeoff_and_budget(root, output)
    plot_dynamic_response(root, output)
    write_summary(root, output)
    print(f"saved development figures to {output.resolve()}")


if __name__ == "__main__":
    main()
