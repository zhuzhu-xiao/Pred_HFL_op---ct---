from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from config import ExperimentConfig
from counterfactual_response import evaluate_response
from evaluate import evaluate, parse_seed_spec
from train import train


def label(value: float, discrete_multiplier: float) -> str:
    base = f"entropy_{value:g}".replace(".", "p")
    if discrete_multiplier == 1.0:
        return base
    multiplier = f"disc_{discrete_multiplier:g}".replace(".", "p")
    return f"{base}_{multiplier}"


def worker(
    config_path: str,
    output_root: str,
    seed: int,
    steps: int,
    entropy_coef: float,
    discrete_multiplier: float,
    evaluation_seeds: list[int],
) -> dict[str, float | int | str]:
    config = ExperimentConfig.load(config_path)
    config.train.total_steps = steps
    config.train.lr_anneal = False
    config.train.entropy_coef = entropy_coef
    config.train.discrete_entropy_multiplier = discrete_multiplier
    output = (
        Path(output_root)
        / label(entropy_coef, discrete_multiplier)
        / f"seed_{seed}"
    )
    model = train("dual", seed, config, output, use_shield=False)

    performance = evaluate(
        config,
        evaluation_seeds,
        model_path=model,
        use_shield=False,
        deterministic=True,
    )
    performance.to_csv(output / "development.csv", index=False)
    response = evaluate_response(model, config, seed)
    response.to_csv(output / "counterfactual_response.csv", index=False)
    workload = response[response.sweep == "workload_mbit"]
    temporary_load = response[response.sweep == "server_2_temporary_load"]
    return {
        "entropy_coef": entropy_coef,
        "discrete_entropy_multiplier": discrete_multiplier,
        "seed": seed,
        "steps": steps,
        "reward": float(performance.reward.mean()),
        "service_cost": float(performance.service_cost.mean()),
        "mutual_information": float(performance.mutual_information.mean()),
        "epsilon": float(performance.epsilon.mean()),
        "template_2_workload_range": float(
            workload.template_2_prob.max() - workload.template_2_prob.min()
        ),
        "epsilon_workload_range": float(
            workload.epsilon_proposal.max() - workload.epsilon_proposal.min()
        ),
        "alpha_workload_range": float(
            workload.alpha_mean.max() - workload.alpha_mean.min()
        ),
        "server_2_load_probability_range": float(
            temporary_load.server_2_prob.max() - temporary_load.server_2_prob.min()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="paper_config.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=302)
    parser.add_argument("--steps", type=int, default=131_072)
    parser.add_argument("--entropy", default="0.006,0.012,0.02")
    parser.add_argument("--discrete-multiplier", type=float, default=1.0)
    parser.add_argument("--evaluation-seeds", default="20000:20012")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    values = [float(value) for value in args.entropy.split(",") if value]
    evaluation_seeds = parse_seed_spec(args.evaluation_seeds)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    jobs = []
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for value in values:
            jobs.append(
                pool.submit(
                    worker,
                    str(Path(args.config).resolve()),
                    str(root.resolve()),
                    args.seed,
                    args.steps,
                    value,
                    args.discrete_multiplier,
                    evaluation_seeds,
                )
            )
        for future in as_completed(jobs):
            row = future.result()
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = pd.DataFrame(rows).sort_values("entropy_coef")
    summary.to_csv(root / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
