from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import EnvConfig


@dataclass(frozen=True)
class PrivacyAudit:
    epsilon: float
    max_log_ratio: float
    bound: float
    passed: bool


class PublicGridMechanism:
    """Common-support, service-biased metric-DP location release mechanism."""

    _mi_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        axis = np.linspace(0.0, cfg.area_size_m, cfg.grid_side, dtype=np.float64)
        gx, gy = np.meshgrid(axis, axis, indexing="xy")
        self.grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
        self.n_locations = self.grid.shape[0]
        self.grid_step_m = float(axis[1] - axis[0])
        self.delta_eff_m = cfg.adjacency_radius_m + np.sqrt(2.0) * self.grid_step_m
        self.servers = np.asarray(cfg.server_xy_m, dtype=np.float64)
        self.grid_distance = np.linalg.norm(
            self.grid[:, None, :] - self.grid[None, :, :], axis=2
        )
        self.server_distance = np.linalg.norm(
            self.grid[:, None, :] - self.servers[None, :, :], axis=2
        )
        d_nearest = self.server_distance.min(axis=1)
        priors = []
        for beta in cfg.template_beta:
            logits = -float(beta) * d_nearest / cfg.service_scale_m
            logits -= logits.max()
            q = np.exp(logits)
            q /= q.sum()
            priors.append(q)
        self.priors = np.stack(priors, axis=0)
        if not np.all(self.priors > 0.0):
            raise ValueError("All public template probabilities must be strictly positive.")

        cache_key = (
            cfg.area_size_m,
            cfg.grid_side,
            tuple(tuple(xy) for xy in cfg.server_xy_m),
            tuple(cfg.template_beta),
            cfg.service_scale_m,
            cfg.adjacency_radius_m,
            cfg.epsilon_max,
        )
        cached = self._mi_cache.get(cache_key)
        if cached is None:
            mi_eps = np.linspace(0.0, cfg.epsilon_max, 301)
            mi_table = np.stack(
                [
                    np.asarray([self._mutual_information_exact(k, eps) for eps in mi_eps])
                    for k in range(len(cfg.template_beta))
                ],
                axis=0,
            )
            self._mi_cache[cache_key] = (mi_eps, mi_table)
            cached = self._mi_cache[cache_key]
        self._mi_eps, self._mi_table = cached

    def quantize(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64)
        distances = np.linalg.norm(xy[:, None, :] - self.grid[None, :, :], axis=2)
        return distances.argmin(axis=1).astype(np.int64)

    def matrix(self, template: int, epsilon: float) -> np.ndarray:
        q = self.priors[int(template)]
        exponent = -float(epsilon) * self.grid_distance / (2.0 * self.delta_eff_m)
        weights = q[None, :] * np.exp(exponent)
        return weights / weights.sum(axis=1, keepdims=True)

    def sample(
        self,
        input_index: np.ndarray,
        template: np.ndarray,
        epsilon: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        output = np.zeros_like(input_index, dtype=np.int64)
        for i in range(len(input_index)):
            row = self.matrix(int(template[i]), float(epsilon[i]))[int(input_index[i])]
            output[i] = rng.choice(self.n_locations, p=row)
        return output

    def mutual_information(self, template: np.ndarray, epsilon: np.ndarray) -> np.ndarray:
        result = np.zeros_like(epsilon, dtype=np.float64)
        for i, (k, eps) in enumerate(zip(template, epsilon, strict=True)):
            result[i] = np.interp(float(eps), self._mi_eps, self._mi_table[int(k)])
        return result

    def _mutual_information_exact(self, template: int, epsilon: float) -> float:
        matrix = self.matrix(template, epsilon)
        p_x = np.full(self.n_locations, 1.0 / self.n_locations)
        p_z = p_x @ matrix
        ratio = matrix / p_z[None, :]
        return float(np.sum(p_x[:, None] * matrix * np.log(np.maximum(ratio, 1e-300))))

    def audit(self, epsilon: float) -> PrivacyAudit:
        worst = 0.0
        for k in range(len(self.cfg.template_beta)):
            matrix = self.matrix(k, epsilon)
            log_m = np.log(matrix)
            adjacent = self.grid_distance <= self.delta_eff_m + 1e-9
            pairs = np.argwhere(adjacent)
            for x, xp in pairs:
                worst = max(worst, float(np.max(log_m[x] - log_m[xp])))
        return PrivacyAudit(
            epsilon=float(epsilon),
            max_log_ratio=worst,
            bound=float(epsilon),
            passed=bool(worst <= float(epsilon) + 1e-10),
        )
