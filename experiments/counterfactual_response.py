from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import Beta, Categorical

from config import ExperimentConfig
from mec_env import MECEnvironment
from models import PPOSystem


@torch.no_grad()
def distribution_summary(system: PPOSystem, head: str, observation: np.ndarray):
    tensor = torch.as_tensor(observation[None, :], dtype=torch.float32, device=system.device)
    distribution = system.distribution(head, tensor)
    if isinstance(distribution, Categorical):
        return torch.softmax(distribution.logits, dim=-1)[0].cpu().numpy()
    if isinstance(distribution, Beta):
        mean = distribution.concentration1 / (
            distribution.concentration1 + distribution.concentration0
        )
        return float(mean[0].cpu())
    raise TypeError(type(distribution))


def set_remaining_budget(env: MECEnvironment, remaining_fraction: float) -> None:
    remaining = env.cfg.privacy_total * remaining_fraction
    spent = env.cfg.privacy_total - remaining
    if env.privacy_history.shape[1]:
        env.privacy_history[:] = spent / env.privacy_history.shape[1]


def prepare_state(env: MECEnvironment) -> None:
    c = env.cfg
    env.active[:] = True
    env.task_bits[:] = 3.0e6
    env.cycles_per_bit[:] = 1200.0
    env.deadline[:] = c.deadline_s
    env.bandwidth = np.asarray(c.server_bandwidth_hz, dtype=np.float64).copy()
    env.server_cpu = np.asarray(c.server_cpu_hz, dtype=np.float64).copy()
    env.prev_load[:] = 1.0
    env.privacy_history[:] = 0.0


def query_state(
    env: MECEnvironment,
    system: PPOSystem,
    user: int,
    sweep: str,
    level: float,
) -> dict[str, float | int | str]:
    c = env.cfg
    template_observation = env.stage_observations()[user]
    template_probability = distribution_summary(
        system, "template", template_observation
    )
    template = int(np.argmax(template_probability))

    template_vector = np.full(c.n_users, template, dtype=np.int64)
    epsilon_observation = env.stage_observations(template=template_vector)[user]
    epsilon_unit_mean = float(
        distribution_summary(system, "epsilon", epsilon_observation)
    )
    epsilon_proposal = epsilon_unit_mean * c.epsilon_max
    epsilon_executed = min(epsilon_proposal, float(env.remaining_budget[user]))

    epsilon_vector = np.full(c.n_users, epsilon_executed, dtype=np.float64)
    center = np.asarray([[0.5 * c.area_size_m, 0.5 * c.area_size_m]])
    release_index = int(env.privacy.quantize(center)[0])
    release_vector = np.full(c.n_users, release_index, dtype=np.int64)
    temporary_load = np.ones(c.n_servers, dtype=np.float64)
    if sweep == "server_2_temporary_load":
        temporary_load[1] = level
    server_observation = env.stage_observations(
        template=template_vector,
        epsilon=epsilon_vector,
        release_index=release_vector,
        temporary_load=temporary_load,
    )[user]
    server_probability = distribution_summary(system, "server", server_observation)
    server = int(np.argmax(server_probability))

    server_vector = np.full(c.n_users, server, dtype=np.int64)
    alpha_observation = env.stage_observations(
        template=template_vector,
        epsilon=epsilon_vector,
        release_index=release_vector,
        server=server_vector,
        temporary_load=temporary_load,
    )[user]
    alpha_mean = (
        float(distribution_summary(system, "alpha", alpha_observation))
        if server > 0
        else 0.0
    )

    row: dict[str, float | int | str] = {
        "sweep": sweep,
        "level": level,
        "template_choice": template,
        "epsilon_proposal": epsilon_proposal,
        "epsilon_executed": epsilon_executed,
        "remaining_budget": float(env.remaining_budget[user]),
        "server_choice": server,
        "alpha_mean": alpha_mean,
    }
    for index, probability in enumerate(template_probability):
        row[f"template_{index}_prob"] = float(probability)
    for index, probability in enumerate(server_probability):
        row[f"server_{index}_prob"] = float(probability)
    return row


def evaluate_response(
    model_path: Path,
    config: ExperimentConfig,
    train_seed: int,
) -> pd.DataFrame:
    env = MECEnvironment(config.env, 73_001)
    system = PPOSystem.load(model_path, env.stage_obs_dim, env.global_obs_dim)
    rows = []
    user = 0

    for workload_mbit in (0.8, 2.0, 3.5, 5.0, 7.0):
        prepare_state(env)
        env.task_bits[user] = workload_mbit * 1.0e6
        row = query_state(env, system, user, "workload_mbit", workload_mbit)
        rows.append(row)

    for resource_multiplier in (0.5, 0.75, 1.0, 1.25, 1.5):
        prepare_state(env)
        env.bandwidth[1] *= resource_multiplier
        env.server_cpu[1] *= resource_multiplier
        row = query_state(
            env, system, user, "server_2_resource_multiplier", resource_multiplier
        )
        rows.append(row)

    for temporary_users in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        prepare_state(env)
        row = query_state(
            env, system, user, "server_2_temporary_load", temporary_users
        )
        rows.append(row)

    for remaining_fraction in (0.02, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
        prepare_state(env)
        set_remaining_budget(env, remaining_fraction)
        row = query_state(
            env, system, user, "remaining_budget_fraction", remaining_fraction
        )
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame.insert(0, "train_seed", train_seed)
    frame.insert(0, "algorithm", system.algorithm)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="paper_config.yaml")
    parser.add_argument("--models-root", required=True)
    parser.add_argument("--algorithm", default="dual")
    parser.add_argument("--train-seeds", default="201,202,203")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = ExperimentConfig.load(args.config)
    seeds = [int(value) for value in args.train_seeds.split(",") if value]
    frames = []
    for train_seed in seeds:
        model = (
            Path(args.models_root)
            / args.algorithm
            / f"seed_{train_seed}"
            / "model.pt"
        )
        frames.append(evaluate_response(model, config, train_seed))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(output, index=False)


if __name__ == "__main__":
    main()
