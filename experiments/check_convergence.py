from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def assess_group(frame: pd.DataFrame, tail: int = 8) -> dict[str, float | bool | int]:
    series = (
        frame.groupby("checkpoint_step", as_index=False)["reward"]
        .mean()
        .sort_values("checkpoint_step")
    )
    if len(series) < tail:
        return {
            "converged": False,
            "checkpoints": int(len(series)),
            "reason": "insufficient_checkpoints",
        }
    recent = series.tail(tail)
    x = recent["checkpoint_step"].to_numpy(dtype=np.float64)
    y = recent["reward"].to_numpy(dtype=np.float64)
    if float(np.ptp(y)) <= 1e-12:
        slope = 0.0
        low = 0.0
        high = 0.0
    else:
        fit = stats.linregress(x, y)
        critical = stats.t.ppf(0.975, df=tail - 2)
        slope = float(fit.slope)
        low = slope - critical * fit.stderr
        high = slope + critical * fit.stderr
    early = float(y[: tail // 2].mean())
    late = float(y[tail // 2 :].mean())
    relative_change = abs(late - early) / max(abs(early), 1e-12)
    slope_contains_zero = bool(low <= 0.0 <= high)
    stable_level = bool(relative_change <= 0.01)
    return {
        "converged": slope_contains_zero and stable_level,
        "checkpoints": int(len(series)),
        "last_step": int(series["checkpoint_step"].iloc[-1]),
        "tail_mean": float(y.mean()),
        "slope_per_100k": float(slope * 100_000.0),
        "slope_ci_low_per_100k": float(low * 100_000.0),
        "slope_ci_high_per_100k": float(high * 100_000.0),
        "relative_half_change": float(relative_change),
        "slope_contains_zero": slope_contains_zero,
        "stable_level": stable_level,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    parser.add_argument("--tail", type=int, default=8)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    input_path = Path(args.input)
    if "algorithm" not in frame.columns:
        frame["algorithm"] = input_path.parent.parent.name
    if "train_seed" not in frame.columns:
        seed_token = input_path.parent.name.removeprefix("seed_")
        frame["train_seed"] = int(seed_token)
    report = []
    for (algorithm, train_seed), group in frame.groupby(["algorithm", "train_seed"]):
        row = {"algorithm": algorithm, "train_seed": int(train_seed)}
        row.update(assess_group(group, args.tail))
        report.append(row)
    output = pd.DataFrame(report).sort_values(["algorithm", "train_seed"])
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(path, index=False)
    print(json.dumps(output.to_dict(orient="records"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
