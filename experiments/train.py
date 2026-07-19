from __future__ import annotations

import argparse
import copy
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import ExperimentConfig
from mec_env import MECEnvironment
from models import PPOSystem


HEADS = ("template", "epsilon", "server", "alpha")


def entropy_multiplier(config: ExperimentConfig, head: str) -> float:
    if head in ("template", "server"):
        return config.train.discrete_entropy_multiplier
    return 1.0


def shuffled_minibatches(valid: np.ndarray, batch_size: int) -> list[np.ndarray]:
    """Partition valid indices once, without replacement, for one PPO epoch."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    shuffled = np.random.permutation(np.asarray(valid, dtype=np.int64))
    return [
        shuffled[start : start + batch_size]
        for start in range(0, len(shuffled), batch_size)
    ]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def compute_gae(rewards, dones, values, bootstrap, gamma, lam):
    rewards = np.asarray(rewards, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    advantages = np.zeros_like(rewards)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        next_value = bootstrap if t == len(rewards) - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


class Rollout:
    def __init__(self):
        self.global_obs = []
        self.rewards = []
        self.dones = []
        self.values: list[list[float]] = []
        self.obs = {h: [] for h in HEADS}
        self.actions = {h: [] for h in HEADS}
        self.log_probs = {h: [] for h in HEADS}
        self.masks = {h: [] for h in HEADS}
        self.bc_obs = {h: [] for h in HEADS}
        self.bc_targets = {h: [] for h in HEADS}
        self.bc_masks = {h: [] for h in HEADS}
        self.metrics = []
        self.episodes: list[dict[str, float | int]] = []


def collect_rollout(
    env: MECEnvironment,
    system: PPOSystem,
    steps: int,
    episode_seed_rng: np.random.Generator,
    use_shield: bool,
    episode_state: dict[str, float | int] | None = None,
    step_offset: int = 0,
) -> Rollout:
    data = Rollout()
    if episode_state is None:
        episode_state = {"index": 0, "return": 0.0, "length": 0}
    for local_step in range(steps):
        global_obs = env.global_observation()
        active = env.active.copy()
        template_obs = env.stage_observations()
        template, lp_k = system.act("template", template_obs)
        template = np.where(active, template, 0).astype(np.int64)

        epsilon_obs = env.stage_observations(template=template)
        unit_epsilon, lp_eps = system.act("epsilon", epsilon_obs)
        epsilon = env.project_epsilon(unit_epsilon)
        _, release_index = env.release(template, epsilon)

        server_obs = np.zeros((env.cfg.n_users, env.stage_obs_dim), dtype=np.float32)
        alpha_obs = np.zeros_like(server_obs)
        server = np.zeros(env.cfg.n_users, dtype=np.int64)
        unit_alpha = np.zeros(env.cfg.n_users, dtype=np.float32)
        lp_server = np.zeros(env.cfg.n_users, dtype=np.float32)
        lp_alpha = np.zeros(env.cfg.n_users, dtype=np.float32)
        temporary_load = np.zeros(env.cfg.n_servers, dtype=np.float32)
        urgency = np.divide(
            env.task_bits * env.cycles_per_bit,
            env.deadline * env.cfg.local_cpu_hz,
            out=np.zeros(env.cfg.n_users),
            where=env.deadline > 0,
        )
        for i in np.argsort(-urgency):
            if not active[i]:
                continue
            current_server_obs = env.stage_observations(
                template=template,
                epsilon=epsilon,
                release_index=release_index,
                temporary_load=temporary_load,
            )
            server_obs[i] = current_server_obs[i]
            chosen, chosen_lp = system.act("server", current_server_obs[i : i + 1])
            server[i], lp_server[i] = int(chosen[0]), float(chosen_lp[0])
            if server[i] > 0:
                temporary_load[server[i] - 1] += 1.0
                current_alpha_obs = env.stage_observations(
                    template=template,
                    epsilon=epsilon,
                    release_index=release_index,
                    server=server,
                    temporary_load=temporary_load,
                )
                alpha_obs[i] = current_alpha_obs[i]
                chosen_alpha, chosen_alpha_lp = system.act(
                    "alpha", current_alpha_obs[i : i + 1]
                )
                unit_alpha[i], lp_alpha[i] = float(chosen_alpha[0]), float(chosen_alpha_lp[0])
        proposed_alpha = np.where(active & (server > 0), unit_alpha, 0.0)

        result = env.step(
            template,
            epsilon,
            release_index,
            server,
            proposed_alpha,
            use_shield=use_shield,
        )
        data.global_obs.append(global_obs)
        data.rewards.append(result.reward)
        data.dones.append(float(result.done))
        data.values.append(system.values(global_obs))
        stage_items = {
            "template": (template_obs, template, lp_k, active),
            "epsilon": (epsilon_obs, unit_epsilon, lp_eps, active),
            "server": (server_obs, server, lp_server, active),
            "alpha": (alpha_obs, unit_alpha, lp_alpha, active & (server > 0)),
        }
        for head, (obs, action, lp, mask) in stage_items.items():
            data.obs[head].append(obs)
            data.actions[head].append(action)
            data.log_probs[head].append(lp)
            data.masks[head].append(mask)
        executed_alpha_obs = alpha_obs.copy()
        executed_alpha_obs[:, -env.n_server_actions :] = 0.0
        executed_alpha_obs[
            np.arange(env.cfg.n_users),
            -env.n_server_actions + result.executed_server.astype(int),
        ] = 1.0
        # Only corrected execution heads receive auxiliary expert labels.  The
        # upper privacy decisions remain optimized solely by PPO.
        for head in HEADS:
            if head == "server":
                data.bc_obs[head].append(server_obs)
                data.bc_targets[head].append(result.executed_server)
                data.bc_masks[head].append(active & (result.executed_server != server))
            elif head == "alpha":
                data.bc_obs[head].append(executed_alpha_obs)
                data.bc_targets[head].append(result.executed_alpha)
                changed = (result.executed_server != server) | (
                    np.abs(result.executed_alpha - proposed_alpha) > 1e-6
                )
                data.bc_masks[head].append(active & (result.executed_server > 0) & changed)
            else:
                data.bc_obs[head].append(stage_items[head][0])
                data.bc_targets[head].append(stage_items[head][1])
                data.bc_masks[head].append(np.zeros_like(active, dtype=bool))
        data.metrics.append(result.metrics)
        episode_state["return"] = float(episode_state["return"]) + float(result.reward)
        episode_state["length"] = int(episode_state["length"]) + 1
        if result.done:
            data.episodes.append(
                {
                    "episode": int(episode_state["index"]),
                    "end_step": step_offset + local_step + 1,
                    "episode_return": float(episode_state["return"]),
                    "episode_length": int(episode_state["length"]),
                }
            )
            episode_state["index"] = int(episode_state["index"]) + 1
            episode_state["return"] = 0.0
            episode_state["length"] = 0
            env.reset(int(episode_seed_rng.integers(0, 2**31 - 1)))
    return data


def _actor_update(
    system: PPOSystem,
    data: Rollout,
    advantages_by_actor: list[np.ndarray],
) -> dict[str, float]:
    cfg = system.config.train
    stats = defaultdict(list)
    if system.algorithm == "single_joint":
        return _joint_actor_update(system, data, advantages_by_actor[0])
    if system.algorithm == "dual":
        groups = [(["template", "server"], system.actor_optimizers[0], advantages_by_actor[0]),
                  (["epsilon", "alpha"], system.actor_optimizers[1], advantages_by_actor[0])]
    else:
        groups = [(list(HEADS), system.actor_optimizers[0], advantages_by_actor[0])]

    t_steps = len(data.rewards)
    n_users = system.config.env.n_users
    time_index = np.repeat(np.arange(t_steps), n_users)
    arrays = {}
    for head in HEADS:
        obs_array = np.asarray(data.obs[head], dtype=np.float32)
        mask = np.asarray(data.masks[head], dtype=bool).reshape(-1)
        arrays[head] = {
            "obs": obs_array.reshape(-1, obs_array.shape[-1]),
            "action": np.asarray(data.actions[head]).reshape(-1),
            "old_lp": np.asarray(data.log_probs[head], dtype=np.float32).reshape(-1),
            "valid": np.flatnonzero(mask),
        }
    for heads, optimizer, advantages in groups:
        adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        valid_counts = [int(arrays[head]["valid"].size) for head in heads]
        updates = max(1, int(np.ceil(max(valid_counts) / cfg.minibatch_size)))
        for _ in range(cfg.update_epochs):
            # Visit every valid action once per epoch.  The previous repeated
            # random draws could omit some transitions while duplicating
            # others, even though the nominal epoch count was fixed.
            batches = {
                head: shuffled_minibatches(
                    arrays[head]["valid"], cfg.minibatch_size
                )
                for head in heads
            }
            for update_index in range(updates):
                head_losses = []
                for head in heads:
                    if update_index >= len(batches[head]):
                        continue
                    batch = batches[head][update_index]
                    array = arrays[head]
                    obs_t = torch.as_tensor(
                        array["obs"][batch], dtype=torch.float32, device=system.device
                    )
                    if head in ("template", "server"):
                        action_t = torch.as_tensor(
                            array["action"][batch], dtype=torch.long, device=system.device
                        )
                    else:
                        action_t = torch.as_tensor(
                            array["action"][batch], dtype=torch.float32, device=system.device
                        )
                        action_t = action_t.clamp(1e-6, 1.0 - 1e-6)
                    old_lp_t = torch.as_tensor(
                        array["old_lp"][batch], dtype=torch.float32, device=system.device
                    )
                    adv_t = torch.as_tensor(adv[time_index[batch]], dtype=torch.float32, device=system.device)
                    dist = system.distribution(head, obs_t)
                    new_lp = dist.log_prob(action_t)
                    ratio = torch.exp(new_lp - old_lp_t)
                    unclipped = ratio * adv_t
                    clipped = torch.clamp(ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio) * adv_t
                    policy_loss = -torch.minimum(unclipped, clipped).mean()
                    entropy = dist.entropy().mean()
                    head_loss = (
                        policy_loss
                        - cfg.entropy_coef
                        * entropy_multiplier(system.config, head)
                        * entropy
                    )
                    if head in ("server", "alpha"):
                        bc_mask = np.asarray(data.bc_masks[head], dtype=bool).reshape(-1)
                        bc_valid = np.flatnonzero(bc_mask)
                        if bc_valid.size:
                            bc_batch = np.random.choice(
                                bc_valid,
                                size=min(cfg.minibatch_size, bc_valid.size),
                                replace=False,
                            )
                            bc_obs_array = np.asarray(data.bc_obs[head], dtype=np.float32)
                            bc_obs = torch.as_tensor(
                                bc_obs_array.reshape(-1, bc_obs_array.shape[-1])[bc_batch],
                                dtype=torch.float32,
                                device=system.device,
                            )
                            bc_target_array = np.asarray(data.bc_targets[head]).reshape(-1)
                            if head == "server":
                                bc_target = torch.as_tensor(
                                    bc_target_array[bc_batch], dtype=torch.long, device=system.device
                                )
                            else:
                                bc_target = torch.as_tensor(
                                    bc_target_array[bc_batch], dtype=torch.float32, device=system.device
                                ).clamp(1e-6, 1.0 - 1e-6)
                            bc_dist = system.distribution(head, bc_obs)
                            bc_loss = -bc_dist.log_prob(bc_target).mean()
                            head_loss = head_loss + cfg.shield_bc_coef * bc_loss
                            stats[f"{head}_bc_loss"].append(float(bc_loss.detach().cpu()))
                    head_losses.append(head_loss)
                    stats[f"{head}_kl"].append(float((old_lp_t - new_lp).mean().detach().cpu()))
                    stats[f"{head}_clip"].append(
                        float(((ratio - 1.0).abs() > cfg.clip_ratio).float().mean().detach().cpu())
                    )
                if head_losses:
                    # Average only the heads used by this minibatch.  The old
                    # cumulative `used` counter was not reset here, so the
                    # gradient was incorrectly divided by an ever-growing
                    # value across the whole PPO update.
                    total_loss = torch.stack(head_losses).mean()
                    optimizer.zero_grad()
                    total_loss.backward()
                    params = [p for group in optimizer.param_groups for p in group["params"]]
                    torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                    optimizer.step()
    return {k: float(np.mean(v)) for k, v in stats.items()}


def _joint_actor_update(
    system: PPOSystem,
    data: Rollout,
    advantages: np.ndarray,
) -> dict[str, float]:
    """Standard single-policy PPO with one joint macro-action ratio per user."""
    cfg = system.config.train
    optimizer = system.actor_optimizers[0]
    stats = defaultdict(list)
    t_steps = len(data.rewards)
    n_users = system.config.env.n_users
    time_index = np.repeat(np.arange(t_steps), n_users)
    normalized_adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    active = np.asarray(data.masks["template"], dtype=bool).reshape(-1)
    valid = np.flatnonzero(active)
    arrays = {}
    for head in HEADS:
        obs_array = np.asarray(data.obs[head], dtype=np.float32)
        arrays[head] = {
            "obs": obs_array.reshape(-1, obs_array.shape[-1]),
            "action": np.asarray(data.actions[head]).reshape(-1),
            "old_lp": np.asarray(data.log_probs[head], dtype=np.float32).reshape(-1),
            "mask": np.asarray(data.masks[head], dtype=bool).reshape(-1),
        }
    updates = max(1, int(np.ceil(valid.size / cfg.minibatch_size)))
    for _ in range(cfg.update_epochs):
        batches = shuffled_minibatches(valid, cfg.minibatch_size)
        for batch in batches:
            new_joint = torch.zeros(len(batch), dtype=torch.float32, device=system.device)
            old_joint = torch.zeros_like(new_joint)
            entropy_sum = torch.zeros_like(new_joint)
            for head in HEADS:
                a = arrays[head]
                obs_t = torch.as_tensor(a["obs"][batch], dtype=torch.float32, device=system.device)
                if head in ("template", "server"):
                    action_t = torch.as_tensor(a["action"][batch], dtype=torch.long, device=system.device)
                else:
                    action_t = torch.as_tensor(
                        a["action"][batch], dtype=torch.float32, device=system.device
                    ).clamp(1e-6, 1.0 - 1e-6)
                mask_t = torch.as_tensor(a["mask"][batch], dtype=torch.float32, device=system.device)
                dist = system.distribution(head, obs_t)
                new_joint = new_joint + dist.log_prob(action_t) * mask_t
                old_joint = old_joint + torch.as_tensor(
                    a["old_lp"][batch], dtype=torch.float32, device=system.device
                ) * mask_t
                entropy_sum = (
                    entropy_sum
                    + dist.entropy()
                    * mask_t
                    * entropy_multiplier(system.config, head)
                )
            ratio = torch.exp(new_joint - old_joint)
            adv_t = torch.as_tensor(
                normalized_adv[time_index[batch]], dtype=torch.float32, device=system.device
            )
            unclipped = ratio * adv_t
            clipped = torch.clamp(ratio, 1.0 - cfg.clip_ratio, 1.0 + cfg.clip_ratio) * adv_t
            loss = -torch.minimum(unclipped, clipped).mean() - cfg.entropy_coef * entropy_sum.mean()

            for head in ("server", "alpha"):
                bc_mask = np.asarray(data.bc_masks[head], dtype=bool).reshape(-1)
                bc_valid = np.flatnonzero(bc_mask)
                if not bc_valid.size:
                    continue
                bc_batch = np.random.choice(
                    bc_valid, size=min(cfg.minibatch_size, bc_valid.size), replace=False
                )
                bc_obs_array = np.asarray(data.bc_obs[head], dtype=np.float32)
                bc_obs = torch.as_tensor(
                    bc_obs_array.reshape(-1, bc_obs_array.shape[-1])[bc_batch],
                    dtype=torch.float32,
                    device=system.device,
                )
                target_array = np.asarray(data.bc_targets[head]).reshape(-1)
                dtype = torch.long if head == "server" else torch.float32
                target = torch.as_tensor(target_array[bc_batch], dtype=dtype, device=system.device)
                if head == "alpha":
                    target = target.clamp(1e-6, 1.0 - 1e-6)
                bc_loss = -system.distribution(head, bc_obs).log_prob(target).mean()
                loss = loss + cfg.shield_bc_coef * bc_loss
                stats[f"{head}_bc_loss"].append(float(bc_loss.detach().cpu()))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(system.actor.parameters(), cfg.max_grad_norm)
            optimizer.step()
            stats["joint_kl"].append(float((old_joint - new_joint).mean().detach().cpu()))
            stats["joint_clip"].append(
                float(((ratio - 1.0).abs() > cfg.clip_ratio).float().mean().detach().cpu())
            )
    return {k: float(np.mean(v)) for k, v in stats.items()}


def _critic_update(
    system: PPOSystem,
    data: Rollout,
    returns_by_critic: list[np.ndarray],
) -> float:
    cfg = system.config.train
    obs = torch.as_tensor(np.asarray(data.global_obs), dtype=torch.float32, device=system.device)
    n = len(data.rewards)
    losses = []
    for _ in range(cfg.update_epochs):
        order = np.random.permutation(n)
        for start in range(0, n, cfg.minibatch_size):
            idx = order[start : start + cfg.minibatch_size]
            for critic_index, critic in enumerate(system.critics):
                target = torch.as_tensor(
                    returns_by_critic[critic_index][idx], dtype=torch.float32, device=system.device
                )
                prediction = critic(obs[idx])
                loss = torch.nn.functional.mse_loss(prediction, target)
                optimizer = system.critic_optimizers[critic_index]
                optimizer.zero_grad()
                (cfg.value_coef * loss).backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def update(system: PPOSystem, env: MECEnvironment, data: Rollout) -> dict[str, float]:
    cfg = system.config.train
    bootstrap_values = system.values(env.global_observation())
    values = np.asarray(data.values, dtype=np.float32)
    advantages = []
    returns = []
    for critic_index in range(values.shape[1]):
        adv, ret = compute_gae(
            data.rewards,
            data.dones,
            values[:, critic_index],
            bootstrap_values[critic_index],
            cfg.gamma,
            cfg.gae_lambda,
        )
        advantages.append(adv)
        returns.append(ret)
    actor_stats = _actor_update(system, data, advantages)
    actor_stats["value_loss"] = _critic_update(system, data, returns)
    return actor_stats


def summarize_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(np.mean([row[key] for row in metrics])) for key in metrics[0]}


def apply_training_schedule(
    system: PPOSystem,
    config: ExperimentConfig,
    steps_done: int,
    initial_entropy_coef: float,
) -> tuple[float, float, float]:
    progress = min(1.0, steps_done / max(1, config.train.total_steps))
    if config.train.lr_anneal:
        start = config.train.anneal_start_fraction
        end = config.train.anneal_end_fraction
        if not 0.0 <= start < end <= 1.0:
            raise ValueError(
                "annealing fractions must satisfy "
                "0 <= anneal_start_fraction < anneal_end_fraction <= 1"
            )
        schedule_progress = np.clip((progress - start) / (end - start), 0.0, 1.0)
        lr_fraction = 1.0 - (1.0 - config.train.final_lr_fraction) * schedule_progress
    else:
        schedule_progress = 0.0
        lr_fraction = 1.0
    actor_lr = config.train.actor_lr * lr_fraction
    critic_lr = config.train.critic_lr * lr_fraction
    for optimizer in system.actor_optimizers:
        for group in optimizer.param_groups:
            group["lr"] = actor_lr
    for optimizer in system.critic_optimizers:
        for group in optimizer.param_groups:
            group["lr"] = critic_lr
    entropy_coef = (
        initial_entropy_coef * (1.0 - schedule_progress)
        + config.train.entropy_final_coef * schedule_progress
    )
    system.config.train.entropy_coef = entropy_coef
    return actor_lr, critic_lr, entropy_coef


def train(
    algorithm: str,
    seed: int,
    config: ExperimentConfig,
    output_dir: Path,
    use_shield: bool = True,
    resume_path: Path | None = None,
) -> Path:
    # Scheduling updates the active entropy coefficient stored in the system.
    # Keep the caller-owned configuration immutable so sequential runs in one
    # process start from exactly the same declared hyperparameters.
    config = copy.deepcopy(config)
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = MECEnvironment(config.env, seed)
    if resume_path is None:
        system = PPOSystem(algorithm, config, env.stage_obs_dim, env.global_obs_dim)
        steps_done = 0
    else:
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        if payload["algorithm"] != algorithm:
            raise ValueError((payload["algorithm"], algorithm))
        system = PPOSystem.load(resume_path, env.stage_obs_dim, env.global_obs_dim)
        system.config.train.total_steps = config.train.total_steps
        steps_done = int(payload.get("extra", {}).get("step", 0))
    episode_rng = np.random.default_rng(seed + 91_337)
    episode_path = output_dir / "episode_returns.csv"
    history_path = output_dir / "training_history.csv"
    if resume_path is not None and episode_path.exists():
        episode_history = pd.read_csv(episode_path).to_dict(orient="records")
    else:
        episode_history = []
    episode_state: dict[str, float | int] = {
        "index": len(episode_history),
        "return": 0.0,
        "length": 0,
    }
    if resume_path is not None and history_path.exists():
        history = pd.read_csv(history_path).to_dict(orient="records")
    else:
        history = []
    if resume_path is not None:
        if steps_done % config.env.episode_steps != 0:
            raise ValueError(
                "exact resume requires a checkpoint at an episode boundary"
            )
        # A fresh run consumes one seed at the end of every completed episode
        # and has already reset to the last consumed seed at a checkpoint.
        # Recreate that boundary state without advancing one episode too far.
        boundary_seed = None
        for _ in range(len(episode_history)):
            boundary_seed = int(episode_rng.integers(0, 2**31 - 1))
        if boundary_seed is not None:
            env.reset(boundary_seed)
    training_started = time.perf_counter()
    initial_entropy_coef = config.train.entropy_coef
    while steps_done < config.train.total_steps:
        actor_lr, critic_lr, entropy_coef = apply_training_schedule(
            system, config, steps_done, initial_entropy_coef
        )
        n = min(config.train.rollout_steps, config.train.total_steps - steps_done)
        rollout = collect_rollout(
            env,
            system,
            n,
            episode_rng,
            use_shield,
            episode_state=episode_state,
            step_offset=steps_done,
        )
        update_stats = update(system, env, rollout)
        steps_done += n
        episode_history.extend(rollout.episodes)
        row = {
            "step": steps_done,
            "elapsed_seconds": time.perf_counter() - training_started,
            "actor_lr": actor_lr,
            "critic_lr": critic_lr,
            "entropy_coef": entropy_coef,
            **summarize_metrics(rollout.metrics),
            **update_stats,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
        pd.DataFrame(episode_history).to_csv(output_dir / "episode_returns.csv", index=False)
        if steps_done % config.train.checkpoint_interval == 0 or steps_done == config.train.total_steps:
            system.save(
                output_dir / f"checkpoint_{steps_done}.pt",
                extra={"seed": seed, "use_shield": use_shield, "step": steps_done},
            )
        print(json.dumps({"algorithm": algorithm, "seed": seed, **row}, ensure_ascii=False))
    final_path = output_dir / "model.pt"
    system.save(
        final_path,
        extra={
            "seed": seed,
            "use_shield": use_shield,
            "step": steps_done,
            "actor_parameters": system.actor_parameter_count,
            "total_parameters": system.total_parameter_count,
        },
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "algorithm": algorithm,
                "seed": seed,
                "use_shield": use_shield,
                "steps": steps_done,
                "training_seconds": time.perf_counter() - training_started,
                "actor_parameters": system.actor_parameter_count,
                "total_parameters": system.total_parameter_count,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return final_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=["dual", "single", "single_joint"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", default="default_config.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-shield", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--resume")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = ExperimentConfig.load(args.config)
    if args.steps is not None:
        cfg.train.total_steps = args.steps
    train(
        args.algorithm,
        args.seed,
        cfg,
        Path(args.output),
        use_shield=not args.no_shield,
        resume_path=Path(args.resume) if args.resume else None,
    )
