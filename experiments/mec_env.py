from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from config import EnvConfig
from privacy import PublicGridMechanism


@dataclass
class StepResult:
    reward: float
    done: bool
    metrics: dict[str, float]
    executed_server: np.ndarray
    executed_alpha: np.ndarray


class MECEnvironment:
    """Synchronous multi-user MEC simulator with a private physical settlement layer."""

    def __init__(self, cfg: EnvConfig, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.privacy = PublicGridMechanism(cfg)
        self.n_templates = len(cfg.template_beta)
        self.n_server_actions = cfg.n_servers + 1
        self.servers = np.asarray(cfg.server_xy_m, dtype=np.float64)
        self.base_bandwidth = (
            np.asarray(cfg.server_bandwidth_hz, dtype=np.float64)
            * cfg.server_capacity_multiplier
        )
        self.base_cpu = (
            np.asarray(cfg.server_cpu_hz, dtype=np.float64)
            * cfg.server_capacity_multiplier
        )
        self.max_distance = np.sqrt(2.0) * cfg.area_size_m
        self.base_obs_dim = 5 + (cfg.privacy_window - 1) + 3 * cfg.n_servers + 3
        self.stage_obs_dim = (
            self.base_obs_dim
            + self.n_templates
            + 1
            + 2
            + cfg.n_servers
            + cfg.n_servers
            + self.n_server_actions
        )
        # The centralized critic receives the complete privacy-safe joint state,
        # not only a population average.  This preserves per-user workloads and
        # budget histories while still excluding true positions and true CSI.
        self.global_obs_dim = cfg.n_users * self.base_obs_dim
        self.reset(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.time = 0
        self.positions = self.rng.uniform(0.0, c.area_size_m, size=(c.n_users, 2))
        self.regime = int(self.rng.integers(0, 2))
        self.user_regime = self.rng.integers(0, 2, size=c.n_users).astype(np.int64)
        self.privacy_history = np.zeros((c.n_users, c.privacy_window - 1), dtype=np.float64)
        self.prev_load = np.zeros(c.n_servers, dtype=np.float64)
        self._sample_resources()
        self._sample_tasks()
        return self.global_observation()

    @property
    def remaining_budget(self) -> np.ndarray:
        return np.maximum(0.0, self.cfg.privacy_total - self.privacy_history.sum(axis=1))

    def _sample_resources(self) -> None:
        shock_b = self.rng.lognormal(0.0, self.cfg.resource_log_std, self.cfg.n_servers)
        shock_f = self.rng.lognormal(0.0, self.cfg.resource_log_std, self.cfg.n_servers)
        common = 0.82 if self.regime else 1.08
        self.bandwidth = self.base_bandwidth * common * shock_b
        self.server_cpu = self.base_cpu * common * shock_f

    def _sample_tasks(self) -> None:
        c = self.cfg
        switch = self.rng.random(c.n_users) < c.regime_switch_probability
        self.user_regime[switch] = 1 - self.user_regime[switch]
        p = np.where(
            self.user_regime == 1, c.high_arrival_probability, c.low_arrival_probability
        )
        self.active = self.rng.random(c.n_users) < p
        low_d = self.rng.uniform(0.8e6, 3.0e6, c.n_users)
        high_d = self.rng.uniform(3.0e6, c.d_max_bits, c.n_users)
        self.task_bits = np.where(self.user_regime == 1, high_d, low_d)
        self.task_bits *= self.active
        self.cycles_per_bit = self.rng.uniform(800.0, 1500.0, c.n_users)
        # The current study fixes the task deadline at 6 s; keeping an array avoids
        # the model/shield inconsistency that existed in the original draft.
        self.deadline = np.full(c.n_users, c.deadline_s, dtype=np.float64)

    def base_observations(self) -> np.ndarray:
        c = self.cfg
        active_count = max(1, int(self.active.sum()))
        mean_d = self.task_bits[self.active].mean() / c.d_max_bits if self.active.any() else 0.0
        work = self.task_bits * self.cycles_per_bit
        work_ref = c.d_max_bits * c.c_ref_cycles_bit
        mean_work = work[self.active].mean() / work_ref if self.active.any() else 0.0
        common = np.concatenate(
            [
                self.server_cpu / np.asarray(c.server_cpu_hz),
                self.bandwidth / np.asarray(c.server_bandwidth_hz),
                self.prev_load / c.n_users,
                np.asarray(
                    [
                        self.active.mean(),
                        mean_d,
                        mean_work,
                    ]
                ),
            ]
        )
        rows = []
        for i in range(c.n_users):
            local = np.concatenate(
                [
                    np.asarray(
                        [
                            float(self.active[i]),
                            self.task_bits[i] / c.d_max_bits,
                            self.cycles_per_bit[i] / c.c_ref_cycles_bit,
                            self.deadline[i] / c.t_ref_s,
                            self.remaining_budget[i] / c.privacy_total,
                        ]
                    ),
                    self.privacy_history[i] / c.epsilon_max,
                    common,
                ]
            )
            rows.append(local)
        obs = np.stack(rows).astype(np.float32)
        if obs.shape[1] != self.base_obs_dim:
            raise RuntimeError((obs.shape, self.base_obs_dim, active_count))
        return obs

    def stage_observations(
        self,
        template: np.ndarray | None = None,
        epsilon: np.ndarray | None = None,
        release_index: np.ndarray | None = None,
        server: np.ndarray | None = None,
        temporary_load: np.ndarray | None = None,
    ) -> np.ndarray:
        c = self.cfg
        obs = np.zeros((c.n_users, self.stage_obs_dim), dtype=np.float32)
        cursor = 0
        base = self.base_observations()
        obs[:, cursor : cursor + self.base_obs_dim] = base
        cursor += self.base_obs_dim
        if template is not None:
            obs[np.arange(c.n_users), cursor + template.astype(int)] = 1.0
        cursor += self.n_templates
        if epsilon is not None:
            obs[:, cursor] = epsilon / c.epsilon_max
        cursor += 1
        if release_index is not None:
            xy = self.privacy.grid[release_index]
            obs[:, cursor : cursor + 2] = xy / c.area_size_m
        cursor += 2
        if release_index is not None:
            dist = self.privacy.server_distance[release_index]
            obs[:, cursor : cursor + c.n_servers] = dist / self.max_distance
        cursor += c.n_servers
        if temporary_load is not None:
            obs[:, cursor : cursor + c.n_servers] = np.asarray(temporary_load) / c.n_users
        cursor += c.n_servers
        if server is not None:
            obs[np.arange(c.n_users), cursor + server.astype(int)] = 1.0
        return obs

    def global_observation(self) -> np.ndarray:
        return self.base_observations().reshape(-1).astype(np.float32)

    def project_epsilon(self, unit_action: np.ndarray) -> np.ndarray:
        proposal = np.clip(unit_action, 0.0, 1.0) * self.cfg.epsilon_max
        executed = np.minimum(proposal, self.remaining_budget)
        return executed * self.active

    def release(
        self, template: np.ndarray, epsilon: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        true_index = self.privacy.quantize(self.positions)
        released = self.privacy.sample(true_index, template, epsilon, self.rng)
        return true_index, released

    def _channel_rate(
        self, xy: np.ndarray, server: np.ndarray, alpha: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = self.cfg
        counts = np.asarray([(server == m).sum() for m in range(1, c.n_servers + 1)])
        rates = np.zeros(c.n_users, dtype=np.float64)
        cpu_share = np.zeros(c.n_users, dtype=np.float64)
        bw_share = np.zeros(c.n_users, dtype=np.float64)
        for i in range(c.n_users):
            if server[i] == 0 or alpha[i] <= 0.0:
                continue
            m = int(server[i] - 1)
            n = max(1, int(counts[m]))
            bw = self.bandwidth[m] / n
            cpu = self.server_cpu[m] / n
            distance = max(c.min_distance_m, float(np.linalg.norm(xy[i] - self.servers[m])))
            gain = c.channel_gain_1m * distance ** (-c.pathloss_exponent)
            snr = c.tx_power_w * gain / (c.noise_psd_w_hz * bw)
            rates[i] = bw * np.log2(1.0 + snr)
            cpu_share[i] = cpu
            bw_share[i] = bw
        return rates, cpu_share, bw_share

    def _settlement(
        self, server: np.ndarray, alpha: np.ndarray, xy: np.ndarray
    ) -> dict[str, np.ndarray]:
        c = self.cfg
        alpha = np.where(server > 0, np.clip(alpha, 0.0, 1.0), 0.0) * self.active
        rates, cpu_share, _ = self._channel_rate(xy, server, alpha)
        cycles = self.task_bits * self.cycles_per_bit
        local_time = (1.0 - alpha) * cycles / c.local_cpu_hz
        up_time = np.divide(
            alpha * self.task_bits,
            rates,
            out=np.zeros_like(alpha, dtype=np.float64),
            where=rates > 0.0,
        )
        edge_time = np.divide(
            alpha * cycles,
            cpu_share,
            out=np.zeros_like(alpha, dtype=np.float64),
            where=cpu_share > 0.0,
        )
        remote_time = up_time + edge_time
        completion = np.where(server > 0, np.maximum(local_time, remote_time), local_time)
        local_energy = c.energy_coefficient * c.local_cpu_hz**2 * (1.0 - alpha) * cycles
        tx_energy = c.tx_power_w * up_time
        energy = local_energy + tx_energy
        overtime = np.maximum(completion - self.deadline, 0.0)
        service = (
            c.delay_weight * completion / c.t_ref_s
            + (1.0 - c.delay_weight) * energy / c.e_ref_j
            + c.delay_weight * overtime / c.t_ref_s
        )
        service *= self.active
        return {
            "time": completion,
            "energy": energy,
            "overtime": overtime,
            "service": service,
            "rate": rates,
        }

    def _risk_key(
        self, server: np.ndarray, alpha: np.ndarray, released_xy: np.ndarray
    ) -> tuple[int, float, float]:
        proxy = self._settlement(server, alpha, released_xy)
        late = int(np.sum(self.active & (proxy["time"] > self.deadline)))
        excess = float(np.sum(proxy["overtime"] * self.active))
        service = float(np.mean(proxy["service"]))
        return late, excess, service

    def _shield(
        self, proposed_server: np.ndarray, proposed_alpha: np.ndarray, release_index: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool, tuple[int, float, float], tuple[int, float, float]]:
        c = self.cfg
        released_xy = self.privacy.grid[release_index]
        server = proposed_server.copy().astype(np.int64)
        alpha = np.where(server > 0, proposed_alpha, 0.0).copy()
        original = self._risk_key(server, alpha, released_xy)
        urgency = np.divide(
            self.task_bits * self.cycles_per_bit,
            self.deadline * c.local_cpu_hz,
            out=np.zeros(c.n_users),
            where=self.deadline > 0,
        )
        order = np.argsort(-urgency)
        for _ in range(c.shield_passes):
            for i in order:
                if not self.active[i]:
                    server[i] = 0
                    alpha[i] = 0.0
                    continue
                best_key = self._risk_key(server, alpha, released_xy)
                best = (int(server[i]), float(alpha[i]))
                candidates = [(0, 0.0)] + [
                    (m, a)
                    for m in range(1, c.n_servers + 1)
                    for a in c.shield_action_grid
                ]
                for m, a in candidates:
                    old_m, old_a = int(server[i]), float(alpha[i])
                    server[i], alpha[i] = m, a
                    key = self._risk_key(server, alpha, released_xy)
                    if key < best_key:
                        best_key = key
                        best = (m, a)
                    server[i], alpha[i] = old_m, old_a
                server[i], alpha[i] = best
        safe_key = self._risk_key(server, alpha, released_xy)
        # The shield is a deadline-risk safeguard, not a second optimizer that
        # silently replaces every feasible PPO action.  It intervenes only when
        # the first two risk components (late-task count and excess delay) improve.
        changed = bool(safe_key[:2] < original[:2])
        if not changed:
            return proposed_server.copy(), np.where(proposed_server > 0, proposed_alpha, 0.0), False, original, original
        return server, alpha, True, original, safe_key

    def step(
        self,
        template: np.ndarray,
        epsilon: np.ndarray,
        release_index: np.ndarray,
        proposed_server: np.ndarray,
        proposed_alpha: np.ndarray,
        use_shield: bool = True,
    ) -> StepResult:
        c = self.cfg
        proposed_server = np.where(self.active, proposed_server, 0).astype(np.int64)
        proposed_alpha = np.where(proposed_server > 0, proposed_alpha, 0.0)
        if use_shield:
            server, alpha, intervened, proxy_before, proxy_after = self._shield(
                proposed_server, proposed_alpha, release_index
            )
        else:
            server, alpha, intervened = proposed_server, proposed_alpha, False
            released_xy = self.privacy.grid[release_index]
            proxy_before = proxy_after = self._risk_key(server, alpha, released_xy)

        outcome = self._settlement(server, alpha, self.positions)
        mi = self.privacy.mutual_information(template, epsilon) * self.active
        mi_norm = mi / np.log(self.privacy.n_locations)
        active_scale = max(1, int(self.active.sum()))
        server_gap = np.sum(self.active & (server != proposed_server)) / active_scale
        alpha_gap = np.sum(np.abs(alpha - proposed_alpha) * self.active) / active_scale
        correction_gap = float(0.5 * server_gap + 0.5 * alpha_gap)
        reward = -float(
            np.mean(outcome["service"] + c.privacy_weight * mi_norm)
            + c.shield_correction_weight * correction_gap
        )
        active_count = int(self.active.sum())
        active_n = max(1, active_count)
        timeout_rate = float(np.sum(self.active & (outcome["time"] > self.deadline)) / active_n)
        release_xy = self.privacy.grid[release_index]
        distortion = np.linalg.norm(release_xy - self.positions, axis=1) * self.active
        metrics = {
            "reward": reward,
            "service_cost": float(np.sum(outcome["service"]) / active_n),
            "mean_delay_s": float(np.sum(outcome["time"] * self.active) / active_n),
            "mean_energy_j": float(np.sum(outcome["energy"] * self.active) / active_n),
            "timeout_rate": timeout_rate,
            "mutual_information": float(np.sum(mi) / active_n),
            "epsilon": float(np.sum(epsilon) / active_n),
            "distortion_m": float(np.sum(distortion) / active_n),
            "shield_intervention": float(intervened),
            "shield_action_gap": correction_gap,
            "proxy_late_before": float(proxy_before[0]),
            "proxy_late_after": float(proxy_after[0]),
            # Keep the true count (including zero) so episode-level QoS metrics
            # can be aggregated over tasks rather than averaged over time slots.
            "active_tasks": float(active_count),
            "normalized_workload": float(
                np.sum(self.task_bits * self.cycles_per_bit * self.active)
                / active_n
                / (c.d_max_bits * c.c_ref_cycles_bit)
            ),
        }
        for k in range(self.n_templates):
            metrics[f"template_{k}_rate"] = float(
                np.sum(self.active & (template == k)) / active_n
            )

        if self.privacy_history.shape[1] > 0:
            self.privacy_history = np.concatenate(
                [self.privacy_history[:, 1:], epsilon[:, None]], axis=1
            )
        self.prev_load = np.asarray(
            [(server == m).sum() for m in range(1, c.n_servers + 1)], dtype=np.float64
        )
        self.positions = np.clip(
            self.positions + self.rng.normal(0.0, c.mobility_std_m, self.positions.shape),
            0.0,
            c.area_size_m,
        )
        if self.rng.random() < c.regime_switch_probability:
            self.regime = 1 - self.regime
        self._sample_resources()
        self._sample_tasks()
        self.time += 1
        done = self.time >= c.episode_steps
        return StepResult(reward, done, metrics, server, alpha)
