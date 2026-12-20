import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from turbine_rl.agent import DoubleDQNAgent, Experience, ReplayBuffer
from turbine_rl.config import CONFIG, HYPERPARAMETER_SETS
from turbine_rl.ddqn_workflow import _parse_args, _resolve_hyperparameters
from turbine_rl.training import train


class PrioritizedReplayTests(unittest.TestCase):
    def test_sampling_tracks_priority_and_returns_importance_weights(self) -> None:
        # A high-priority transition should be sampled more often with valid IS weights.
        random.seed(11)
        buffer = ReplayBuffer(capacity=2, priority_alpha=1.0)
        buffer.add(Experience([0.0], 0, 0.0, [1.0], False))
        buffer.add(Experience([1.0], 1, 0.0, [2.0], False))
        buffer.update_priorities([0, 1], [0.01, 100.0])

        batch, indices, weights = buffer.sample(1000, beta=0.7)

        self.assertEqual(len(batch), 1000)
        self.assertGreater(indices.count(1), 990)
        self.assertTrue(all(0.0 < weight <= 1.0 for weight in weights))

    def test_training_updates_priorities_and_checkpoint_round_trips(self) -> None:
        # Exercise weighted DDQN learning and retain model/optimizer checkpoint state.
        agent = DoubleDQNAgent(
            observation_size=2,
            action_size=3,
            batch_size=2,
            replay_capacity=4,
            target_update_interval=1,
        )
        agent.remember([0.0, 0.0], 0, 1.0, [0.1, 0.0], False)
        agent.remember([0.2, 0.0], 1, -0.5, [0.3, 0.0], True)
        agent.remember([0.4, 0.0], 2, 0.25, [0.5, 0.0], False)

        loss = agent.train_step(beta=1.0)

        self.assertIsNotNone(loss)
        self.assertGreater(loss, 0.0)
        self.assertEqual(agent._updates, 1)
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "agent.pt"
            agent.save(checkpoint)
            restored = DoubleDQNAgent(
                observation_size=2,
                action_size=3,
                batch_size=2,
                replay_capacity=4,
                target_update_interval=1,
            )
            restored.load(checkpoint)

        self.assertEqual(restored._updates, agent._updates)
        self.assertEqual(
            restored.select_action([0.2, 0.1]),
            agent.select_action([0.2, 0.1]),
        )

    def test_checkpoint_dimensions_are_validated(self) -> None:
        # Prevent loading a checkpoint whose network shape belongs to another task.
        agent = DoubleDQNAgent(observation_size=2, action_size=3)
        incompatible = DoubleDQNAgent(observation_size=2, action_size=4)
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "agent.pt"
            agent.save(checkpoint)
            with self.assertRaisesRegex(ValueError, "sizes do not match"):
                incompatible.load(checkpoint)


class HyperparameterSetTests(unittest.TestCase):
    """The paper's optimized set (Table 1) and the retained legacy set."""

    @staticmethod
    def filled_agent(**overrides) -> DoubleDQNAgent:
        # Build a small-batch paper agent holding enough transitions to train.
        torch.manual_seed(5)
        random.seed(5)
        settings = replace(HYPERPARAMETER_SETS["paper"], batch_size=4, **overrides)
        agent = DoubleDQNAgent.from_hyperparameters(2, 3, settings)
        for index in range(8):
            agent.remember(
                [index / 8.0, 0.5], index % 3, 1.0, [index / 8.0, 0.4], index == 7
            )
        return agent

    @staticmethod
    def parameters(network: nn.Module) -> list[torch.Tensor]:
        # Copy weights so later updates do not change them.
        return [parameter.detach().clone() for parameter in network.parameters()]

    def test_adjusted_set_is_the_default_and_differs_from_the_paper_only_in_l2(self) -> None:
        # Fix 5: the default is Table 1 with L2 0.0001 instead of 0.00859.
        settings = _resolve_hyperparameters(_parse_args([]))
        self.assertEqual(CONFIG.hyperparameter_set, "adjusted")
        self.assertEqual(settings, HYPERPARAMETER_SETS["adjusted"])
        self.assertEqual(settings.l2_strength, 0.0001)
        self.assertEqual(
            replace(settings, l2_strength=0.00859), HYPERPARAMETER_SETS["paper"]
        )

    def test_paper_set_matches_table_1(self) -> None:
        # Pin every value taken from the paper; still available with --hyperparameters paper.
        settings = _resolve_hyperparameters(_parse_args(["--hyperparameters", "paper"]))
        self.assertEqual(settings, HYPERPARAMETER_SETS["paper"])
        self.assertEqual(settings.hidden_sizes, (256, 128, 64))
        self.assertEqual((settings.loss, settings.l2_strength), ("mse", 0.00859))
        self.assertEqual(settings.learning_rate, 0.00033)
        self.assertEqual((settings.batch_size, settings.episodes), (16, 149))
        self.assertEqual((settings.discount_factor, settings.soft_update_tau), (0.95, 0.1))
        self.assertEqual((settings.per_alpha, settings.per_epsilon), (0.6711, 0.01))
        self.assertEqual(settings.gradient_passes, 3)

    def test_legacy_flag_restores_the_old_agent(self) -> None:
        # The legacy set equals the agent's original constructor defaults.
        settings = _resolve_hyperparameters(_parse_args(["--hyperparameters", "legacy"]))
        self.assertEqual((settings.episodes, settings.batch_size), (300, 64))
        self.assertEqual(
            (settings.epsilon_start, settings.epsilon_end, settings.epsilon_decay),
            (1.0, 0.05, 0.995),
        )
        legacy = DoubleDQNAgent.from_hyperparameters(9, 27, settings)
        original = DoubleDQNAgent(9, 27)
        for name in (
            "hidden_sizes", "loss", "l2_strength", "discount_factor", "batch_size",
            "soft_update_tau", "target_update_interval", "gradient_passes",
        ):
            self.assertEqual(getattr(legacy, name), getattr(original, name), name)
        self.assertEqual(legacy.optimizer.param_groups[0]["lr"], 1e-3)
        self.assertEqual(legacy.replay_buffer.priority_alpha, 0.6)
        self.assertEqual(legacy.replay_buffer.priority_epsilon, 1e-5)

    def test_overrides_apply_and_useless_interval_is_rejected(self) -> None:
        # Command-line values win, but a hard-copy interval means nothing with soft updates.
        settings = _resolve_hyperparameters(
            _parse_args(["--episodes", "20", "--batch-size", "8"])
        )
        self.assertEqual((settings.episodes, settings.batch_size), (20, 8))
        with self.assertRaisesRegex(ValueError, "soft target updates"):
            _resolve_hyperparameters(_parse_args(["--target-update-interval", "5"]))
        with self.assertRaisesRegex(ValueError, "positive"):
            _resolve_hyperparameters(_parse_args(["--episodes", "0"]))

    def test_paper_network_has_three_hidden_layers_and_one_output_per_action(self) -> None:
        # 9 inputs -> 256 -> 128 -> 64 -> 27 Q-values.
        agent = DoubleDQNAgent.from_hyperparameters(9, 27, HYPERPARAMETER_SETS["paper"])
        shapes = [
            (layer.in_features, layer.out_features)
            for layer in agent.online_network.layers
            if isinstance(layer, nn.Linear)
        ]
        self.assertEqual(shapes, [(9, 256), (256, 128), (128, 64), (64, 27)])

    def test_soft_update_blends_ten_percent_of_the_online_weights(self) -> None:
        # target <- 0.1 * online + 0.9 * target after each training iteration.
        agent = self.filled_agent()
        before = self.parameters(agent.target_network)
        agent.train_step()
        online = self.parameters(agent.online_network)
        for old, new, target in zip(before, online, agent.target_network.parameters()):
            torch.testing.assert_close(target.detach(), 0.1 * new + 0.9 * old)

    def test_each_batch_gets_three_optimizer_steps(self) -> None:
        # Three gradient passes still count as one training iteration.
        agent = self.filled_agent()
        agent.train_step()
        steps = {int(state["step"]) for state in agent.optimizer.state.values()}
        self.assertEqual(steps, {3})
        self.assertEqual(agent._updates, 1)

    def test_l2_penalty_gradient_is_two_lambda_w(self) -> None:
        # With zero TD error, the only gradient left is that of lambda * ||W||^2.
        agent = self.filled_agent(gradient_passes=1, discount_factor=0.0)
        agent.replay_buffer = ReplayBuffer(8)
        with torch.no_grad():
            for parameter in agent.online_network.parameters():
                parameter.mul_(0.1)
        state = [0.3, 0.5]
        value = float(agent.online_network(torch.tensor([state]))[0, 1].item())
        for _ in range(4):
            agent.remember(state, 1, value, state, False)
        before = self.parameters(agent.online_network)
        agent.train_step()
        for old, parameter in zip(before, agent.online_network.parameters()):
            torch.testing.assert_close(
                parameter.grad, 2 * 0.00859 * old, atol=1e-5, rtol=1e-3
            )

    def test_paper_epsilon_stays_fixed_during_training(self) -> None:
        # The default schedule reports epsilon 0.3 for every episode.
        class OneStepEnvironment:
            observation_size = 2
            action_size = 3

            def reset(self) -> list[float]:
                return [0.0, 0.0]

            def step(self, action: int) -> tuple[list[float], float, bool]:
                return [0.0, 0.0], 0.0, True

        history = train(OneStepEnvironment(), self.filled_agent(), episodes=4)
        self.assertEqual([metric.epsilon for metric in history], [0.3] * 4)

    def test_checkpoint_from_another_set_is_rejected(self) -> None:
        # Loading legacy weights into the paper network fails with a clear message.
        legacy = DoubleDQNAgent.from_hyperparameters(2, 3, HYPERPARAMETER_SETS["legacy"])
        paper = DoubleDQNAgent.from_hyperparameters(2, 3, HYPERPARAMETER_SETS["paper"])
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "agent.pt"
            legacy.save(checkpoint)
            with self.assertRaisesRegex(ValueError, "hidden layers"):
                paper.load(checkpoint)


if __name__ == "__main__":
    # Allow running these tests directly as well as through discovery.
    unittest.main()
