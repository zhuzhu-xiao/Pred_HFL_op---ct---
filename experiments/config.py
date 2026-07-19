from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EnvConfig:
    n_users: int = 6
    n_servers: int = 3
    episode_steps: int = 64
    area_size_m: float = 500.0
    grid_side: int = 9
    server_xy_m: list[list[float]] = field(
        default_factory=lambda: [[90.0, 90.0], [410.0, 90.0], [250.0, 410.0]]
    )
    server_bandwidth_hz: list[float] = field(
        default_factory=lambda: [10.0e6, 12.0e6, 14.0e6]
    )
    server_cpu_hz: list[float] = field(
        default_factory=lambda: [6.0e9, 7.5e9, 9.0e9]
    )
    local_cpu_hz: float = 0.8e9
    tx_power_w: float = 0.5
    noise_psd_w_hz: float = 4.0e-21
    channel_gain_1m: float = 1.0e-3
    pathloss_exponent: float = 3.2
    min_distance_m: float = 5.0
    energy_coefficient: float = 1.0e-28
    privacy_window: int = 10
    privacy_total: float = 9.0
    epsilon_max: float = 1.5
    template_beta: list[float] = field(default_factory=lambda: [0.0, 0.8, 2.0])
    service_scale_m: float = 180.0
    adjacency_radius_m: float = 25.0
    deadline_s: float = 6.0
    d_max_bits: float = 7.0e6
    c_ref_cycles_bit: float = 1200.0
    t_ref_s: float = 6.0
    e_ref_j: float = 1.0
    delay_weight: float = 0.65
    privacy_weight: float = 0.18
    shield_correction_weight: float = 0.0
    shield_action_grid: list[float] = field(default_factory=lambda: [0.25, 0.5, 0.75, 1.0])
    shield_passes: int = 1
    low_arrival_probability: float = 0.35
    high_arrival_probability: float = 0.85
    regime_switch_probability: float = 0.08
    mobility_std_m: float = 22.0
    resource_log_std: float = 0.12
    server_capacity_multiplier: float = 1.0


@dataclass
class TrainConfig:
    total_steps: int = 40_960
    rollout_steps: int = 1024
    update_epochs: int = 8
    minibatch_size: int = 256
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    actor_lr: float = 3.0e-4
    critic_lr: float = 8.0e-4
    entropy_coef: float = 0.008
    entropy_final_coef: float = 0.0002
    discrete_entropy_multiplier: float = 1.0
    lr_anneal: bool = False
    anneal_start_fraction: float = 0.65
    anneal_end_fraction: float = 1.0
    final_lr_fraction: float = 0.0
    shield_bc_coef: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.7
    dual_hidden: int = 96
    single_hidden: int = 144
    critic_hidden: int = 96
    eval_episodes: int = 16
    checkpoint_interval: int = 4096
    device: str = "cpu"


@dataclass
class ExperimentConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(env=EnvConfig(**raw["env"]), train=TrainConfig(**raw["train"]))
