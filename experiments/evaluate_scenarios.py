from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from config import ExperimentConfig
from evaluate import evaluate, parse_seed_spec


def build_scenarios(base: ExperimentConfig) -> dict[str, ExperimentConfig]:
    scenarios: dict[str, ExperimentConfig] = {}
    for total in (4.5, 6.0, 9.0, 12.0):
        config = copy.deepcopy(base)
        config.env.privacy_total = total
        scenarios[f"privacy_total_{total:g}"] = config
    for label, low, high in (
        ("low", 0.20, 0.55),
        ("base", 0.35, 0.85),
        ("high", 0.55, 0.95),
    ):
        config = copy.deepcopy(base)
        config.env.low_arrival_probability = low
        config.env.high_arrival_probability = high
        scenarios[f"load_{label}"] = config
    for multiplier in (0.6, 0.8, 1.0, 1.2, 1.4):
        config = copy.deepcopy(base)
        config.env.server_capacity_multiplier = multiplier
        scenarios[f"resource_{multiplier:g}"] = config
    return scenarios


def evaluate_job(
    config: ExperimentConfig,
    scenario: str,
    seeds: list[int],
    algorithm: str,
    train_seed: int,
    model_path: str | None,
    baseline: str | None,
) -> pd.DataFrame:
    frame = evaluate(
        config,
        seeds,
        model_path=Path(model_path) if model_path else None,
        baseline=baseline,
        use_shield=False,
        deterministic=True,
    )
    frame.insert(0, "scenario", scenario)
    frame.insert(1, "algorithm", algorithm)
    frame.insert(2, "train_seed", train_seed)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="paper_config.yaml")
    parser.add_argument("--models-root", required=True)
    parser.add_argument("--algorithms", default="dual,single_joint,single")
    parser.add_argument("--train-seeds", default="201,202,203")
    parser.add_argument("--scenario-seeds", default="50000:50020")
    parser.add_argument("--fixed-method")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    base = ExperimentConfig.load(args.config)
    scenarios = build_scenarios(base)
    algorithms = [value for value in args.algorithms.split(",") if value]
    train_seeds = [int(value) for value in args.train_seeds.split(",") if value]
    scenario_seeds = parse_seed_spec(args.scenario_seeds)
    root = Path(args.models_root)

    jobs = []
    frames = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for scenario, config in scenarios.items():
            for algorithm in algorithms:
                for train_seed in train_seeds:
                    model = root / algorithm / f"seed_{train_seed}" / "model.pt"
                    jobs.append(
                        pool.submit(
                            evaluate_job,
                            config,
                            scenario,
                            scenario_seeds,
                            algorithm,
                            train_seed,
                            str(model),
                            None,
                        )
                    )
            if args.fixed_method:
                jobs.append(
                    pool.submit(
                        evaluate_job,
                        config,
                        scenario,
                        scenario_seeds,
                        "fixed_grid",
                        -1,
                        None,
                        args.fixed_method,
                    )
                )
        for future in as_completed(jobs):
            frame = future.result()
            frames.append(frame)
            first = frame.iloc[0]
            print(
                "completed",
                first["scenario"],
                first["algorithm"],
                int(first["train_seed"]),
                flush=True,
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(output, index=False)


if __name__ == "__main__":
    main()
