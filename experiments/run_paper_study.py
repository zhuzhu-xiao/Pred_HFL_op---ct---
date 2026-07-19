from __future__ import annotations

import argparse
import contextlib
import json
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from config import ExperimentConfig
from evaluate import evaluate
from train import train


def parse_ints(spec: str) -> list[int]:
    if ":" in spec:
        start, stop = map(int, spec.split(":", 1))
        return list(range(start, stop))
    return [int(value) for value in spec.split(",") if value]


def checkpoint_step(path: Path) -> int:
    match = re.fullmatch(r"checkpoint_(\d+)\.pt", path.name)
    if match is None:
        raise ValueError(path)
    return int(match.group(1))


def worker(
    algorithm: str,
    train_seed: int,
    config_path: str,
    output_root: str,
    evaluation_seeds: list[int],
    evaluation_label: str,
) -> str:
    config = ExperimentConfig.load(config_path)
    output = Path(output_root) / algorithm / f"seed_{train_seed}"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "worker.log").open("a", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            model_path = output / "model.pt"
            if not model_path.exists():
                model_path = train(
                    algorithm,
                    train_seed,
                    config,
                    output,
                    use_shield=False,
                )
            else:
                metadata_path = output / "metadata.json"
                metadata = (
                    json.loads(metadata_path.read_text(encoding="utf-8"))
                    if metadata_path.exists()
                    else {}
                )
                completed_steps = int(metadata.get("steps", 0))
                if completed_steps and completed_steps < config.train.total_steps:
                    model_path = train(
                        algorithm,
                        train_seed,
                        config,
                        output,
                        use_shield=False,
                        resume_path=model_path,
                    )

            final_frame = evaluate(
                config,
                evaluation_seeds,
                model_path=model_path,
                use_shield=False,
                deterministic=True,
            )
            final_frame.insert(1, "train_seed", train_seed)
            final_frame.to_csv(output / f"{evaluation_label}.csv", index=False)

            checkpoint_path = output / "checkpoint_evaluation.csv"
            checkpoint_frames = []
            existing_steps: set[int] = set()
            if checkpoint_path.exists():
                existing = pd.read_csv(checkpoint_path)
                checkpoint_frames.append(existing)
                existing_steps = set(existing["checkpoint_step"].astype(int).unique())
            for checkpoint in sorted(output.glob("checkpoint_*.pt"), key=checkpoint_step):
                if checkpoint_step(checkpoint) in existing_steps:
                    continue
                frame = evaluate(
                    config,
                    evaluation_seeds,
                    model_path=checkpoint,
                    use_shield=False,
                    deterministic=True,
                )
                frame.insert(1, "train_seed", train_seed)
                frame.insert(2, "checkpoint_step", checkpoint_step(checkpoint))
                checkpoint_frames.append(frame)
                # Persist every completed checkpoint evaluation so a long
                # study is resumable and its progress can be audited without
                # waiting for the full checkpoint sweep to finish.
                partial = pd.concat(checkpoint_frames, ignore_index=True)
                partial = partial.sort_values(["checkpoint_step", "seed"])
                partial.to_csv(checkpoint_path, index=False)
            combined = pd.concat(checkpoint_frames, ignore_index=True)
            combined = combined.sort_values(["checkpoint_step", "seed"])
            combined.to_csv(checkpoint_path, index=False)
    return str(output)


def collect_outputs(
    root: Path,
    algorithms: list[str],
    train_seeds: list[int],
    evaluation_label: str,
) -> None:
    training_frames = []
    episode_frames = []
    checkpoint_frames = []
    evaluation_frames = []
    for algorithm in algorithms:
        for train_seed in train_seeds:
            directory = root / algorithm / f"seed_{train_seed}"
            training = pd.read_csv(directory / "training_history.csv")
            training.insert(0, "algorithm", algorithm)
            training.insert(1, "train_seed", train_seed)
            training_frames.append(training)

            episodes = pd.read_csv(directory / "episode_returns.csv")
            episodes.insert(0, "algorithm", algorithm)
            episodes.insert(1, "train_seed", train_seed)
            episode_frames.append(episodes)

            checkpoints = pd.read_csv(directory / "checkpoint_evaluation.csv")
            checkpoints["algorithm"] = algorithm
            checkpoint_frames.append(checkpoints)

            evaluation = pd.read_csv(directory / f"{evaluation_label}.csv")
            evaluation["algorithm"] = algorithm
            evaluation_frames.append(evaluation)

    pd.concat(training_frames, ignore_index=True).to_csv(
        root / "all_training_updates.csv", index=False
    )
    pd.concat(episode_frames, ignore_index=True).to_csv(
        root / "all_episode_returns.csv", index=False
    )
    pd.concat(checkpoint_frames, ignore_index=True).to_csv(
        root / "all_checkpoint_evaluation.csv", index=False
    )
    pd.concat(evaluation_frames, ignore_index=True).to_csv(
        root / f"all_{evaluation_label}.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="paper_config.yaml")
    parser.add_argument("--output", default="results/paper_v2/development")
    parser.add_argument("--algorithms", default="dual,single_joint,single")
    parser.add_argument("--train-seeds", default="201,202,203")
    parser.add_argument("--evaluation-seeds", default="20000:20012")
    parser.add_argument("--evaluation-label", default="development")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    algorithms = [value for value in args.algorithms.split(",") if value]
    train_seeds = parse_ints(args.train_seeds)
    evaluation_seeds = parse_ints(args.evaluation_seeds)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    config_path = str(Path(args.config).resolve())
    output_root = str(root.resolve())

    jobs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for train_seed in train_seeds:
            for algorithm in algorithms:
                jobs.append(
                    pool.submit(
                        worker,
                        algorithm,
                        train_seed,
                        config_path,
                        output_root,
                        evaluation_seeds,
                        args.evaluation_label,
                    )
                )
        for future in as_completed(jobs):
            print("completed", future.result(), flush=True)

    collect_outputs(root, algorithms, train_seeds, args.evaluation_label)


if __name__ == "__main__":
    main()
