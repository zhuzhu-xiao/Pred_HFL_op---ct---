from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import ExperimentConfig
from mec_env import MECEnvironment
from models import PPOSystem


def learned_actions(env: MECEnvironment, system: PPOSystem, deterministic: bool):
    active = env.active.copy()
    template_obs = env.stage_observations()
    template, _ = system.act("template", template_obs, deterministic)
    template = np.where(active, template, 0).astype(np.int64)
    epsilon_obs = env.stage_observations(template=template)
    unit_epsilon, _ = system.act("epsilon", epsilon_obs, deterministic)
    epsilon = env.project_epsilon(unit_epsilon)
    _, release = env.release(template, epsilon)
    server = np.zeros(env.cfg.n_users, dtype=np.int64)
    alpha = np.zeros(env.cfg.n_users, dtype=np.float32)
    temporary_load = np.zeros(env.cfg.n_servers, dtype=np.float32)
    urgency = np.divide(
        env.task_bits * env.cycles_per_bit,
        env.deadline * env.cfg.local_cpu_hz,
        out=np.zeros(env.cfg.n_users),
        where=env.deadline > 0,
    )
    for i in np.argsort(-urgency):
        if not active[i]:
            continue
        server_obs = env.stage_observations(
            template=template,
            epsilon=epsilon,
            release_index=release,
            temporary_load=temporary_load,
        )
        choice, _ = system.act("server", server_obs[i : i + 1], deterministic)
        server[i] = int(choice[0])
        if server[i] > 0:
            temporary_load[server[i] - 1] += 1.0
            alpha_obs = env.stage_observations(
                template=template,
                epsilon=epsilon,
                release_index=release,
                server=server,
                temporary_load=temporary_load,
            )
            selected, _ = system.act("alpha", alpha_obs[i : i + 1], deterministic)
            alpha[i] = float(selected[0])
    return template, epsilon, release, server, alpha


def fixed_actions(env: MECEnvironment, template_value: int, epsilon_value: float):
    c = env.cfg
    active = env.active.copy()
    template = np.full(c.n_users, template_value, dtype=np.int64)
    unit = np.full(c.n_users, epsilon_value / c.epsilon_max, dtype=np.float64)
    epsilon = env.project_epsilon(unit)
    _, release = env.release(template, epsilon)
    dist = env.privacy.server_distance[release]
    resource_score = (
        env.server_cpu / np.asarray(c.server_cpu_hz)
        + env.bandwidth / np.asarray(c.server_bandwidth_hz)
    ) / 2.0
    # Public, dimensionless score.  It never combines bit/s and cycle/s directly.
    choice_score = -dist / env.max_distance + 0.35 * resource_score[None, :]
    server = np.argmax(choice_score, axis=1).astype(np.int64) + 1
    server = np.where(active, server, 0)
    alpha = np.where(active, 0.75, 0.0)
    return template, epsilon, release, server, alpha


def evaluate(
    config: ExperimentConfig,
    seeds: list[int],
    model_path: Path | None = None,
    baseline: str | None = None,
    use_shield: bool = True,
    deterministic: bool = True,
) -> pd.DataFrame:
    probe = MECEnvironment(config.env, seeds[0])
    system = None
    method = baseline or "learned"
    if model_path is not None:
        system = PPOSystem.load(model_path, probe.stage_obs_dim, probe.global_obs_dim)
        method = system.algorithm
    rows = []
    for seed in seeds:
        # Common random numbers make stochastic-policy comparisons reproducible
        # and paired across methods.
        torch.manual_seed(seed + 7_919)
        np.random.seed(seed + 7_919)
        env = MECEnvironment(config.env, seed)
        metrics = []
        max_window_sum = 0.0
        for _ in range(config.env.episode_steps):
            if system is not None:
                action = learned_actions(env, system, deterministic)
            elif baseline == "fixed_neutral_09":
                action = fixed_actions(env, 0, 0.9)
            elif baseline == "fixed_balanced_09":
                action = fixed_actions(env, 1, 0.9)
            elif baseline == "fixed_focused_15":
                action = fixed_actions(env, 2, 1.5)
            elif baseline and re.fullmatch(r"fixed_k[0-2]_e[0-9.]+", baseline):
                match = re.fullmatch(r"fixed_k([0-2])_e([0-9.]+)", baseline)
                assert match is not None
                action = fixed_actions(env, int(match.group(1)), float(match.group(2)))
            else:
                raise ValueError(baseline)
            # At decision time privacy_history contains the previous l-1
            # releases.  Add the current action before the environment shifts
            # that history; summing after the shift would audit only l-1 terms.
            current_epsilon = np.asarray(action[1], dtype=np.float64)
            full_window_sum = env.privacy_history.sum(axis=1) + current_epsilon
            result = env.step(*action, use_shield=use_shield)
            metrics.append(result.metrics)
            max_window_sum = max(max_window_sum, float(full_window_sum.max()))
        row = {
            "method": method,
            "seed": seed,
            "use_shield": use_shield,
            "max_window_sum": max_window_sum,
        }
        # These quantities are defined per active task in the paper.  Weighting
        # by the task count makes the episode statistic equal to a ratio over all
        # active tasks, even when the number of arrivals changes across slots.
        task_weighted = {
            "service_cost",
            "mean_delay_s",
            "mean_energy_j",
            "timeout_rate",
            "mutual_information",
            "epsilon",
            "distortion_m",
            "normalized_workload",
            *[f"template_{k}_rate" for k in range(probe.n_templates)],
        }
        weights = np.asarray([m["active_tasks"] for m in metrics], dtype=np.float64)
        weight_sum = float(weights.sum())
        for key in metrics[0]:
            values = np.asarray([m[key] for m in metrics], dtype=np.float64)
            if key in task_weighted:
                row[key] = (
                    float(np.dot(values, weights) / weight_sum) if weight_sum > 0.0 else 0.0
                )
            else:
                row[key] = float(values.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def parse_seed_spec(spec: str) -> list[int]:
    if ":" in spec:
        start, stop = [int(x) for x in spec.split(":", 1)]
        return list(range(start, stop))
    return [int(x) for x in spec.split(",")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="default_config.yaml")
    parser.add_argument("--model")
    parser.add_argument("--baseline")
    parser.add_argument("--seeds", default="1000:1020")
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-shield", action="store_true")
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()
    cfg = ExperimentConfig.load(args.config)
    frame = evaluate(
        cfg,
        parse_seed_spec(args.seeds),
        Path(args.model) if args.model else None,
        args.baseline,
        use_shield=not args.no_shield,
        deterministic=not args.stochastic,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(json.dumps(frame.mean(numeric_only=True).to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
