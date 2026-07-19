from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from config import ExperimentConfig
from evaluate import evaluate, parse_seed_spec


def evaluate_cell(config_path: str, method: str, seeds: list[int]) -> pd.DataFrame:
    cfg = ExperimentConfig.load(config_path)
    return evaluate(cfg, seeds, baseline=method, use_shield=False, deterministic=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="paper_config.yaml")
    parser.add_argument("--seeds", default="21000:21020")
    parser.add_argument("--output", default="results/paper_v2/fixed_grid_validation.csv")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    seeds = parse_seed_spec(args.seeds)
    methods = [f"fixed_k{k}_e{eps:.1f}" for k in range(3) for eps in (0.3, 0.6, 0.9, 1.2, 1.5)]
    frames = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(
                evaluate_cell, str(Path(args.config).resolve()), method, seeds
            ): method
            for method in methods
        }
        for future in as_completed(jobs):
            frame = future.result()
            frames.append(frame)
            print("completed", jobs[future], flush=True)
    all_rows = pd.concat(frames, ignore_index=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    all_rows.to_csv(output, index=False)
    means = all_rows.groupby("method", as_index=False).mean(numeric_only=True)
    feasible = means[(means.timeout_rate <= 0.05) & (means.max_window_sum <= 9.0 + 1e-9)]
    selected = feasible.sort_values("reward", ascending=False).iloc[0].to_dict()
    (output.parent / "fixed_grid_selection.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
