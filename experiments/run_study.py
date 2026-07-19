from __future__ import annotations

import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from config import ExperimentConfig
from evaluate import evaluate
from train import train


def worker(
    algorithm: str,
    seed: int,
    config_path: str,
    root: str,
    confirmation_seeds: list[int],
) -> str:
    cfg = ExperimentConfig.load(config_path)
    output = Path(root) / algorithm / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "worker.log"
    with log_path.open("a", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        model = output / "model.pt"
        if not model.exists():
            model = train(algorithm, seed, cfg, output, use_shield=True)
        shield = evaluate(
            cfg,
            confirmation_seeds,
            model_path=model,
            use_shield=True,
            deterministic=False,
        )
        shield.insert(1, "train_seed", seed)
        shield.to_csv(output / "confirmation.csv", index=False)
        raw = evaluate(
            cfg,
            confirmation_seeds,
            model_path=model,
            use_shield=False,
            deterministic=False,
        )
        raw.insert(1, "train_seed", seed)
        raw.to_csv(output / "confirmation_no_shield.csv", index=False)
    return str(output)


def parse_ints(spec: str) -> list[int]:
    if ":" in spec:
        start, stop = map(int, spec.split(":", 1))
        return list(range(start, stop))
    return [int(x) for x in spec.split(",") if x]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="default_config.yaml")
    parser.add_argument("--output", default="results/formal")
    parser.add_argument("--algorithms", default="dual,single_joint,single")
    parser.add_argument("--train-seeds", default="101:109")
    parser.add_argument("--confirmation-seeds", default="10000:10030")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    algorithms = [x for x in args.algorithms.split(",") if x]
    train_seeds = parse_ints(args.train_seeds)
    confirmation = parse_ints(args.confirmation_seeds)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    jobs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for algorithm in algorithms:
            for seed in train_seeds:
                jobs.append(
                    pool.submit(
                        worker,
                        algorithm,
                        seed,
                        str(Path(args.config).resolve()),
                        str(root.resolve()),
                        confirmation,
                    )
                )
        for future in as_completed(jobs):
            print("completed", future.result(), flush=True)

    evaluation = []
    raw_evaluation = []
    training = []
    for algorithm in algorithms:
        for seed in train_seeds:
            directory = root / algorithm / f"seed_{seed}"
            evaluation.append(pd.read_csv(directory / "confirmation.csv"))
            raw_evaluation.append(pd.read_csv(directory / "confirmation_no_shield.csv"))
            history = pd.read_csv(directory / "training_history.csv")
            history.insert(0, "algorithm", algorithm)
            history.insert(1, "train_seed", seed)
            training.append(history)
    pd.concat(evaluation, ignore_index=True).to_csv(root / "all_confirmation.csv", index=False)
    pd.concat(raw_evaluation, ignore_index=True).to_csv(
        root / "all_confirmation_no_shield.csv", index=False
    )
    pd.concat(training, ignore_index=True).to_csv(root / "all_training.csv", index=False)


if __name__ == "__main__":
    main()

