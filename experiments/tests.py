from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from check_convergence import assess_group
from config import ExperimentConfig
from mec_env import MECEnvironment
from models import PPOSystem
from train import apply_training_schedule, entropy_multiplier, shuffled_minibatches


class EnvironmentInvariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = ExperimentConfig.load("default_config.yaml")

    def test_privacy_log_ratio(self):
        env = MECEnvironment(self.config.env, 1)
        for epsilon in (0.0, 0.3, 0.9, 1.5):
            audit = env.privacy.audit(epsilon)
            self.assertTrue(audit.passed, audit)

    def test_no_shield_window_budget_and_resource_accounting(self):
        env = MECEnvironment(self.config.env, 2)
        rng = np.random.default_rng(3)
        for _ in range(256):
            if env.time >= env.cfg.episode_steps:
                env.reset(int(rng.integers(0, 100000)))
            template = rng.integers(0, env.n_templates, env.cfg.n_users)
            epsilon = env.project_epsilon(rng.random(env.cfg.n_users))
            _, release = env.release(template, epsilon)
            server = rng.integers(0, env.cfg.n_servers + 1, env.cfg.n_users)
            alpha = rng.random(env.cfg.n_users)
            full_window_sum = env.privacy_history.sum(axis=1) + epsilon
            masked_server = np.where(env.active, server, 0)
            masked_alpha = np.where(masked_server > 0, alpha, 0.0)
            _, cpu_share, bandwidth_share = env._channel_rate(
                env.positions, masked_server, masked_alpha
            )
            for m in range(1, env.cfg.n_servers + 1):
                selected = masked_server == m
                self.assertLessEqual(
                    float(bandwidth_share[selected].sum()),
                    float(env.bandwidth[m - 1]) + 1e-6,
                )
                self.assertLessEqual(
                    float(cpu_share[selected].sum()),
                    float(env.server_cpu[m - 1]) + 1e-6,
                )
            result = env.step(template, epsilon, release, server, alpha, False)
            np.testing.assert_array_equal(result.executed_server, masked_server)
            np.testing.assert_allclose(result.executed_alpha, masked_alpha)
            self.assertLessEqual(
                float(full_window_sum.max()),
                env.cfg.privacy_total + 1e-9,
            )
            for m in range(1, env.cfg.n_servers + 1):
                count = int((result.executed_server == m).sum())
                self.assertGreaterEqual(count, 0)

    def test_policy_observation_excludes_true_position(self):
        env = MECEnvironment(self.config.env, 4)
        before_stage = env.stage_observations().copy()
        before_global = env.global_observation().copy()
        env.positions = np.flip(env.positions, axis=0).copy()
        np.testing.assert_allclose(env.stage_observations(), before_stage)
        np.testing.assert_allclose(env.global_observation(), before_global)

    def test_dual_actors_share_one_centralized_critic(self):
        env = MECEnvironment(self.config.env, 5)
        system = PPOSystem(
            "dual", self.config, env.stage_obs_dim, env.global_obs_dim
        )
        self.assertEqual(len(system.actor_optimizers), 2)
        self.assertEqual(len(system.critics), 1)
        self.assertEqual(len(system.critic_optimizers), 1)
        self.assertEqual(len(system.values(env.global_observation())), 1)

        discrete = {
            id(parameter)
            for group in system.actor_optimizers[0].param_groups
            for parameter in group["params"]
        }
        continuous = {
            id(parameter)
            for group in system.actor_optimizers[1].param_groups
            for parameter in group["params"]
        }
        self.assertTrue(discrete)
        self.assertTrue(continuous)
        self.assertTrue(discrete.isdisjoint(continuous))

    def test_common_annealing_schedule_has_frozen_tail(self):
        config = ExperimentConfig.load("default_config.yaml")
        config.train.lr_anneal = True
        config.train.anneal_start_fraction = 0.65
        config.train.anneal_end_fraction = 0.90
        config.train.final_lr_fraction = 0.0
        env = MECEnvironment(config.env, 6)
        system = PPOSystem("dual", config, env.stage_obs_dim, env.global_obs_dim)

        initial = apply_training_schedule(
            system, config, int(config.train.total_steps * 0.65), 0.002
        )
        frozen = apply_training_schedule(
            system, config, int(config.train.total_steps * 0.95), 0.002
        )
        self.assertAlmostEqual(initial[0], config.train.actor_lr)
        self.assertAlmostEqual(initial[1], config.train.critic_lr)
        self.assertEqual(frozen[0], 0.0)
        self.assertEqual(frozen[1], 0.0)
        self.assertAlmostEqual(frozen[2], config.train.entropy_final_coef)

    def test_constant_checkpoint_tail_is_a_valid_plateau(self):
        frame = pd.DataFrame(
            {
                "checkpoint_step": np.arange(1, 9) * 4096,
                "reward": np.full(8, -0.125),
            }
        )
        report = assess_group(frame)
        self.assertTrue(report["converged"])
        self.assertEqual(report["slope_per_100k"], 0.0)
        self.assertEqual(report["relative_half_change"], 0.0)

    def test_discrete_and_continuous_entropy_scaling(self):
        config = ExperimentConfig.load("default_config.yaml")
        config.train.discrete_entropy_multiplier = 0.5
        self.assertEqual(entropy_multiplier(config, "template"), 0.5)
        self.assertEqual(entropy_multiplier(config, "server"), 0.5)
        self.assertEqual(entropy_multiplier(config, "epsilon"), 1.0)
        self.assertEqual(entropy_multiplier(config, "alpha"), 1.0)

    def test_corrected_ppo_epoch_visits_each_sample_once(self):
        valid = np.arange(103, dtype=np.int64)
        batches = shuffled_minibatches(valid, 16)
        combined = np.concatenate(batches)
        self.assertEqual(len(batches), 7)
        self.assertEqual(len(combined), len(valid))
        self.assertEqual(len(np.unique(combined)), len(valid))
        np.testing.assert_array_equal(np.sort(combined), valid)

    def test_round11_schedule_retains_small_learning_rate(self):
        config = ExperimentConfig.load("development_config_round11.yaml")
        env = MECEnvironment(config.env, 8)
        system = PPOSystem("dual", config, env.stage_obs_dim, env.global_obs_dim)
        actor_lr, critic_lr, entropy = apply_training_schedule(
            system, config, int(config.train.total_steps * 0.95), config.train.entropy_coef
        )
        self.assertAlmostEqual(actor_lr, config.train.actor_lr * 0.05)
        self.assertAlmostEqual(critic_lr, config.train.critic_lr * 0.05)
        self.assertAlmostEqual(entropy, config.train.entropy_final_coef)


if __name__ == "__main__":
    unittest.main()
