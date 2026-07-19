from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from config import ExperimentConfig
from evaluate import evaluate, parse_seed_spec


def learned_job(
    config_path: str,
    model_path: str,
    algorithm: str,
    train_seed: int,
    scenario_seeds: list[int],
) -> pd.DataFrame:
    config = ExperimentConfig.load(config_path)
    frame = evaluate(
        config,
        scenario_seeds,
        model_path=Path(model_path),
        use_shield=False,
        deterministic=True,
    )
    frame.insert(0, "algorithm", algorithm)
    frame.insert(1, "train_seed", train_seed)
    return frame


def fixed_job(
    config_path: str,
    method: str,
    scenario_seeds: list[int],
) -> pd.DataFrame:
    config = ExperimentConfig.load(config_path)
    frame = evaluate(
        config,
        scenario_seeds,
        baseline=method,
        use_shield=False,
        deterministic=True,
    )
    frame.insert(0, "algorithm", "fixed_grid")
    frame.insert(1, "train_seed", -1)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="paper_config.yaml")
    parser.add_argument("--models-root", required=True)
    parser.add_argument("--algorithms", default="dual,single_joint,single")
    parser.add_argument("--train-seeds", default="401,402,403")
    parser.add_argument("--confirmation-seeds", default="40000:40030")
    parser.add_argument("--fixed-method", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    algorithms = [value for value in args.algorithms.split(",") if value]
    train_seeds = [int(value) for value in args.train_seeds.split(",") if value]
    confirmation_seeds = parse_seed_spec(args.confirmation_seeds)
    root = Path(args.models_root)
    config_path = str(Path(args.config).resolve())
    jobs = []
    frames = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for algorithm in algorithms:
            for train_seed in train_seeds:
                model = root / algorithm / f"seed_{train_seed}" / "model.pt"
                jobs.append(
                    pool.submit(
                        learned_job,
                        config_path,
                        str(model),
                        algorithm,
                        train_seed,
                        confirmation_seeds,
                    )
                )
        jobs.append(
            pool.submit(
                fixed_job,
                config_path,
                args.fixed_method,
                confirmation_seeds,
            )
        )
        for future in as_completed(jobs):
            frame = future.result()
            frames.append(frame)
            first = frame.iloc[0]
            print(
                "completed",
                first["algorithm"],
                int(first["train_seed"]),
                flush=True,
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(output, index=False)


if __name__ == "__main__":
    main()
