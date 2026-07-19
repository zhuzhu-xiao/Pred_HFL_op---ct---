from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Literal

import torch
from torch import nn
from torch.distributions import Beta, Categorical

from config import ExperimentConfig


Stage = Literal["template", "epsilon", "server", "alpha"]


def mlp(input_dim: int, hidden: int, output_dim: int | None = None) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Linear(input_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
    ]
    if output_dim is not None:
        layers.append(nn.Linear(hidden, output_dim))
    return nn.Sequential(*layers)


class DualActor(nn.Module):
    def __init__(self, obs_dim: int, hidden: int, n_templates: int, n_servers: int):
        super().__init__()
        self.discrete_encoder = mlp(obs_dim, hidden)
        self.continuous_encoder = mlp(obs_dim, hidden)
        self.template_head = nn.Linear(hidden, n_templates)
        self.server_head = nn.Linear(hidden, n_servers + 1)
        self.epsilon_head = nn.Linear(hidden, 2)
        self.alpha_head = nn.Linear(hidden, 2)

    def distribution(self, stage: Stage, obs: torch.Tensor):
        if stage in ("template", "server"):
            feature = self.discrete_encoder(obs)
            logits = self.template_head(feature) if stage == "template" else self.server_head(feature)
            return Categorical(logits=logits)
        feature = self.continuous_encoder(obs)
        raw = self.epsilon_head(feature) if stage == "epsilon" else self.alpha_head(feature)
        concentration = torch.nn.functional.softplus(raw) + 1.05
        return Beta(concentration[..., 0], concentration[..., 1])

    def discrete_parameters(self):
        return list(self.discrete_encoder.parameters()) + list(self.template_head.parameters()) + list(
            self.server_head.parameters()
        )

    def continuous_parameters(self):
        return list(self.continuous_encoder.parameters()) + list(self.epsilon_head.parameters()) + list(
            self.alpha_head.parameters()
        )


class SingleHybridActor(nn.Module):
    def __init__(self, obs_dim: int, hidden: int, n_templates: int, n_servers: int):
        super().__init__()
        self.encoder = mlp(obs_dim, hidden)
        self.template_head = nn.Linear(hidden, n_templates)
        self.server_head = nn.Linear(hidden, n_servers + 1)
        self.epsilon_head = nn.Linear(hidden, 2)
        self.alpha_head = nn.Linear(hidden, 2)

    def distribution(self, stage: Stage, obs: torch.Tensor):
        feature = self.encoder(obs)
        if stage == "template":
            return Categorical(logits=self.template_head(feature))
        if stage == "server":
            return Categorical(logits=self.server_head(feature))
        raw = self.epsilon_head(feature) if stage == "epsilon" else self.alpha_head(feature)
        concentration = torch.nn.functional.softplus(raw) + 1.05
        return Beta(concentration[..., 0], concentration[..., 1])


class Critic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int):
        super().__init__()
        self.network = mlp(obs_dim, hidden, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.network(obs).squeeze(-1)


class PPOSystem:
    def __init__(
        self,
        algorithm: Literal["dual", "single", "single_joint"],
        config: ExperimentConfig,
        stage_obs_dim: int,
        global_obs_dim: int,
    ):
        self.algorithm = algorithm
        self.config = config
        self.device = torch.device(config.train.device)
        if algorithm == "dual":
            self.actor: nn.Module = DualActor(
                stage_obs_dim,
                config.train.dual_hidden,
                len(config.env.template_beta),
                config.env.n_servers,
            )
            # Both actors optimize the same unified return from the same
            # privacy-safe joint state, so CTDE uses one shared value model.
            self.critics = nn.ModuleList(
                [Critic(global_obs_dim, config.train.critic_hidden)]
            )
            self.actor_optimizers = [
                torch.optim.Adam(self.actor.discrete_parameters(), lr=config.train.actor_lr),
                torch.optim.Adam(self.actor.continuous_parameters(), lr=config.train.actor_lr),
            ]
        elif algorithm in ("single", "single_joint"):
            self.actor = SingleHybridActor(
                stage_obs_dim,
                config.train.single_hidden,
                len(config.env.template_beta),
                config.env.n_servers,
            )
            self.critics = nn.ModuleList(
                [Critic(global_obs_dim, config.train.critic_hidden)]
            )
            self.actor_optimizers = [
                torch.optim.Adam(self.actor.parameters(), lr=config.train.actor_lr)
            ]
        else:
            raise ValueError(algorithm)
        self.critic_optimizers = [
            torch.optim.Adam(critic.parameters(), lr=config.train.critic_lr)
            for critic in self.critics
        ]
        self.actor.to(self.device)
        self.critics.to(self.device)

    @property
    def actor_parameter_count(self) -> int:
        return sum(p.numel() for p in self.actor.parameters())

    @property
    def total_parameter_count(self) -> int:
        return self.actor_parameter_count + sum(p.numel() for p in self.critics.parameters())

    def distribution(self, stage: Stage, obs: torch.Tensor):
        return self.actor.distribution(stage, obs.to(self.device))

    @torch.no_grad()
    def act(self, stage: Stage, obs, deterministic: bool = False):
        tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        dist = self.distribution(stage, tensor)
        if deterministic:
            if isinstance(dist, Categorical):
                action = torch.argmax(dist.logits, dim=-1)
            else:
                action = dist.concentration1 / (dist.concentration1 + dist.concentration0)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.cpu().numpy(), log_prob.cpu().numpy()

    @torch.no_grad()
    def values(self, global_obs) -> list[float]:
        tensor = torch.as_tensor(global_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return [float(c(tensor).item()) for c in self.critics]

    def save(self, path: str | Path, extra: dict | None = None) -> None:
        payload = {
            "algorithm": self.algorithm,
            "config": asdict(self.config),
            "actor": self.actor.state_dict(),
            "critics": self.critics.state_dict(),
            "actor_optimizers": [optimizer.state_dict() for optimizer in self.actor_optimizers],
            "critic_optimizers": [optimizer.state_dict() for optimizer in self.critic_optimizers],
            "extra": extra or {},
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, stage_obs_dim: int, global_obs_dim: int) -> "PPOSystem":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        raw = payload["config"]
        from config import EnvConfig, TrainConfig

        config = ExperimentConfig(env=EnvConfig(**raw["env"]), train=TrainConfig(**raw["train"]))
        # A continued development run may change only the requested total
        # steps in an external config.  Reconstruct architectural sizes from
        # the saved tensors so stale metadata cannot make a valid checkpoint
        # unloadable.
        if payload["algorithm"] == "dual":
            config.train.dual_hidden = int(
                payload["actor"]["discrete_encoder.0.weight"].shape[0]
            )
        else:
            config.train.single_hidden = int(
                payload["actor"]["encoder.0.weight"].shape[0]
            )
        config.train.critic_hidden = int(
            payload["critics"]["0.network.0.weight"].shape[0]
        )
        system = cls(payload["algorithm"], config, stage_obs_dim, global_obs_dim)
        system.actor.load_state_dict(payload["actor"])
        # Historical development checkpoints may contain a redundant second
        # critic.  Loading with strict=False preserves their actor for
        # evaluation while the current architecture retains only critic 0.
        system.critics.load_state_dict(payload["critics"], strict=False)
        for optimizer, state in zip(
            system.actor_optimizers, payload.get("actor_optimizers", []), strict=False
        ):
            optimizer.load_state_dict(state)
        for optimizer, state in zip(
            system.critic_optimizers, payload.get("critic_optimizers", []), strict=False
        ):
            optimizer.load_state_dict(state)
        return system
