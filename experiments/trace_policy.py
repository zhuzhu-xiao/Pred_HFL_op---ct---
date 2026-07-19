from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import ExperimentConfig
from evaluate import learned_actions, parse_seed_spec
from mec_env import MECEnvironment
from models import PPOSystem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/formal")
    parser.add_argument("--config", default="study_config.yaml")
    parser.add_argument("--algorithm", default="dual")
    parser.add_argument("--seeds", default="10000:10010")
    args = parser.parse_args()
    cfg = ExperimentConfig.load(args.config)
    scenario_seeds = parse_seed_spec(args.seeds)
    rows = []
    for model_path in sorted((Path(args.root) / args.algorithm).glob("seed_*/model.pt")):
        train_seed = int(model_path.parent.name.split("_")[-1])
        probe = MECEnvironment(cfg.env, 0)
        system = PPOSystem.load(model_path, probe.stage_obs_dim, probe.global_obs_dim)
        for scenario_seed in scenario_seeds:
            torch.manual_seed(scenario_seed + 7_919)
            np.random.seed(scenario_seed + 7_919)
            env = MECEnvironment(cfg.env, scenario_seed)
            for time in range(cfg.env.episode_steps):
                active = env.active.copy()
                workload = (
                    env.task_bits
                    * env.cycles_per_bit
                    / (cfg.env.d_max_bits * cfg.env.c_ref_cycles_bit)
                )
                remaining = env.remaining_budget / cfg.env.privacy_total
                resource_index = float(
                    np.mean(
                        np.concatenate(
                            [
                                env.server_cpu / np.asarray(cfg.env.server_cpu_hz),
                                env.bandwidth / np.asarray(cfg.env.server_bandwidth_hz),
                            ]
                        )
                    )
                )
                template, epsilon, release, server, alpha = learned_actions(
                    env, system, deterministic=False
                )
                for i in np.flatnonzero(active):
                    rows.append(
                        {
                            "algorithm": args.algorithm,
                            "train_seed": train_seed,
                            "scenario_seed": scenario_seed,
                            "time": time,
                            "user": int(i),
                            "workload": float(workload[i]),
                            "remaining_budget": float(remaining[i]),
                            "resource_index": resource_index,
                            "epsilon": float(epsilon[i]),
                            "template": int(template[i]),
                            "server": int(server[i]),
                            "alpha": float(alpha[i]),
                        }
                    )
                env.step(template, epsilon, release, server, alpha, use_shield=True)
    output = Path(args.root) / f"{args.algorithm}_policy_trace.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(output, len(rows))


if __name__ == "__main__":
    main()
