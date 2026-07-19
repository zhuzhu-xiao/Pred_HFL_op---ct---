from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from config import ExperimentConfig
from train import train


def resume_job(
    algorithm: str,
    seed: int,
    config_path: str,
    output_root: str,
    checkpoint_step: int,
) -> str:
    config = ExperimentConfig.load(config_path)
    output = Path(output_root) / algorithm / f"seed_{seed}"
    checkpoint = output / f"checkpoint_{checkpoint_step}.pt"
    train(
        algorithm,
        seed,
        config,
        output,
        use_shield=False,
        resume_path=checkpoint,
    )
    return str(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="paper_config.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--algorithms", default="dual,single_joint,single")
    parser.add_argument("--train-seeds", default="301")
    parser.add_argument("--checkpoint-step", type=int, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    algorithms = [value for value in args.algorithms.split(",") if value]
    seeds = [int(value) for value in args.train_seeds.split(",") if value]
    jobs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for algorithm in algorithms:
            for seed in seeds:
                jobs.append(
                    pool.submit(
                        resume_job,
                        algorithm,
                        seed,
                        str(Path(args.config).resolve()),
                        str(Path(args.output).resolve()),
                        args.checkpoint_step,
                    )
                )
        for future in as_completed(jobs):
            print("completed", future.result(), flush=True)


if __name__ == "__main__":
    main()
