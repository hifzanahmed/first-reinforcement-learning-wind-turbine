"""Double Deep Q-Network agent and experience replay."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Sequence

import torch
from torch import nn
from torch.optim import Adam

from turbine_rl.config import Hyperparameters

# Network shape of checkpoints saved before the shape was recorded.
LEGACY_HIDDEN_SIZES = (128, 128)


@dataclass
class Experience:
    state: list[float]
    action: int
    reward: float
    next_state: list[float]
    done: bool


class ReplayBuffer:
    """Proportional prioritized replay with importance-sampling correction."""

    def __init__(
        self, capacity: int, priority_alpha: float = 0.6, priority_epsilon: float = 1e-5
    ) -> None:
        # Validate replay settings before allocating the bounded storage.
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        if priority_alpha < 0.0 or priority_epsilon <= 0.0:
            raise ValueError("Priority alpha must be non-negative and epsilon positive")
        self.capacity = capacity
        self.priority_alpha = priority_alpha
        self.priority_epsilon = priority_epsilon
        self._items: Deque[Experience] = deque(maxlen=capacity)
        self._priorities: Deque[float] = deque(maxlen=capacity)

    def add(self, experience: Experience) -> None:
        # New transitions start at the current maximum so they are sampled promptly.
        self._items.append(experience)
        self._priorities.append(max(self._priorities, default=1.0))

    def sample(
        self, batch_size: int, beta: float = 0.4
    ) -> tuple[list[Experience], list[int], list[float]]:
        # Sample by scaled TD-error priorities and return normalized IS weights.
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        if not 0.0 <= beta <= 1.0:
            raise ValueError("Importance-sampling beta must be between zero and one")
        scaled_priorities = [
            priority**self.priority_alpha for priority in self._priorities
        ]
        total_priority = sum(scaled_priorities)
        probabilities = [priority / total_priority for priority in scaled_priorities]
        indices = random.choices(
            range(len(self._items)), weights=probabilities, k=batch_size
        )
        minimum_probability = min(probabilities)
        maximum_weight = (len(self._items) * minimum_probability) ** (-beta)
        weights = [
            (len(self._items) * probabilities[index]) ** (-beta) / maximum_weight
            for index in indices
        ]
        items = tuple(self._items)
        return [items[index] for index in indices], indices, weights

    def update_priorities(
        self, indices: Sequence[int], priorities: Sequence[float]
    ) -> None:
        # Update sampled transitions using absolute TD errors plus a small floor.
        if len(indices) != len(priorities):
            raise ValueError("Indices and priorities must have matching lengths")
        priority_list = list(self._priorities)
        for index, priority in zip(indices, priorities):
            if not 0 <= index < len(priority_list):
                raise IndexError(f"Replay index out of range: {index}")
            if not math.isfinite(priority) or priority < 0.0:
                raise ValueError("Priorities must be finite and non-negative")
            priority_list[index] = priority + self.priority_epsilon
        self._priorities = deque(priority_list, maxlen=self.capacity)

    def __len__(self) -> int:
        # Report the number of stored transitions.
        return len(self._items)


class QNetwork(nn.Module):
    def __init__(
        self,
        observation_size: int,
        action_size: int,
        hidden_sizes: Sequence[int] = LEGACY_HIDDEN_SIZES,
    ) -> None:
        # Build a ReLU MLP mapping observations to one Q-value per action.
        super().__init__()
        layers: list[nn.Module] = []
        input_size = observation_size
        for hidden_size in hidden_sizes:
            layers += [nn.Linear(input_size, hidden_size), nn.ReLU()]
            input_size = hidden_size
        layers.append(nn.Linear(input_size, action_size))
        self.layers = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Return action values for each observation in the batch.
        return self.layers(observations)


class DoubleDQNAgent:
    def __init__(
        self,
        observation_size: int,
        action_size: int,
        learning_rate: float = 1e-3,
        discount_factor: float = 0.99,
        replay_capacity: int = 10_000,
        batch_size: int = 64,
        target_update_interval: int = 100,
        device: torch.device | None = None,
        hidden_sizes: Sequence[int] = LEGACY_HIDDEN_SIZES,
        loss: str = "huber",
        l2_strength: float = 0.0,
        soft_update_tau: float | None = None,
        gradient_passes: int = 1,
        per_alpha: float = 0.6,
        per_epsilon: float = 1e-5,
    ) -> None:
        # Validate dimensions and establish the online/target learner pair.
        if observation_size < 1 or action_size < 1:
            raise ValueError("Observation and action sizes must be positive")
        if batch_size < 1 or target_update_interval < 1:
            raise ValueError("Batch size and target update interval must be positive")
        if not hidden_sizes or any(size < 1 for size in hidden_sizes):
            raise ValueError("Hidden layer sizes must be positive")
        if loss not in ("mse", "huber"):
            raise ValueError("Loss must be 'mse' or 'huber'")
        if l2_strength < 0.0 or gradient_passes < 1:
            raise ValueError("L2 strength must be non-negative and gradient passes positive")
        if soft_update_tau is not None and not 0.0 < soft_update_tau <= 1.0:
            raise ValueError("Soft update tau must be in (0, 1]")

        self.action_size = action_size
        self.observation_size = observation_size
        self.discount_factor = discount_factor
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.hidden_sizes = tuple(hidden_sizes)
        self.loss = loss
        self.l2_strength = l2_strength
        self.soft_update_tau = soft_update_tau
        self.gradient_passes = gradient_passes
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.online_network = QNetwork(
            observation_size, action_size, self.hidden_sizes
        ).to(self.device)
        self.target_network = QNetwork(
            observation_size, action_size, self.hidden_sizes
        ).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        self.optimizer = Adam(self.online_network.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(replay_capacity, per_alpha, per_epsilon)
        self._updates = 0

    @classmethod
    def from_hyperparameters(
        cls, observation_size: int, action_size: int, settings: Hyperparameters
    ) -> DoubleDQNAgent:
        # Build an agent from one of the named sets in config.py.
        return cls(
            observation_size=observation_size,
            action_size=action_size,
            learning_rate=settings.learning_rate,
            discount_factor=settings.discount_factor,
            batch_size=settings.batch_size,
            target_update_interval=settings.target_update_interval,
            hidden_sizes=settings.hidden_sizes,
            loss=settings.loss,
            l2_strength=settings.l2_strength,
            soft_update_tau=settings.soft_update_tau,
            gradient_passes=settings.gradient_passes,
            per_alpha=settings.per_alpha,
            per_epsilon=settings.per_epsilon,
        )

    def select_action(
        self, observation: Sequence[float], epsilon: float = 0.0
    ) -> int:
        # Explore randomly or choose the highest-valued action greedily.
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between zero and one")
        if random.random() < epsilon:
            return random.randrange(self.action_size)

        state = torch.tensor(
            observation, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            return int(self.online_network(state).argmax(dim=1).item())

    def remember(
        self,
        state: list[float],
        action: int,
        reward: float,
        next_state: list[float],
        done: bool,
    ) -> None:
        # Store a transition for later prioritized replay.
        self.replay_buffer.add(Experience(state, action, reward, next_state, done))

    def train_step(self, beta: float = 0.4) -> float | None:
        # Fit one prioritized batch, refresh its priorities, and update the target network.
        # Returns the weighted TD loss of the first pass, without the L2 penalty.
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch, indices, importance_weights = self.replay_buffer.sample(
            self.batch_size, beta
        )
        states = torch.tensor(
            [item.state for item in batch], dtype=torch.float32, device=self.device
        )
        actions = torch.tensor(
            [item.action for item in batch], dtype=torch.int64, device=self.device
        ).unsqueeze(1)
        rewards = torch.tensor(
            [item.reward for item in batch], dtype=torch.float32, device=self.device
        )
        next_states = torch.tensor(
            [item.next_state for item in batch],
            dtype=torch.float32,
            device=self.device,
        )
        dones = torch.tensor(
            [item.done for item in batch], dtype=torch.float32, device=self.device
        )
        weights = torch.tensor(
            importance_weights, dtype=torch.float32, device=self.device
        )
        with torch.no_grad():
            # Double DQN separates action selection from action evaluation:
            # a* = argmax_a Q_online(s', a), then evaluate Q_target(s', a*).
            next_actions = self.online_network(next_states).argmax(
                dim=1, keepdim=True
            )
            next_q_values = self.target_network(next_states).gather(
                1, next_actions
            ).squeeze(1)
            # Terminal transitions have no future return to bootstrap from.
            targets = rewards + self.discount_factor * next_q_values * (1.0 - dones)

        loss_function = (
            nn.functional.mse_loss if self.loss == "mse" else nn.functional.smooth_l1_loss
        )
        first_loss = 0.0
        for gradient_pass in range(self.gradient_passes):
            # Every pass fits the same batch to the same fixed targets.
            q_values = self.online_network(states).gather(1, actions).squeeze(1)
            td_loss = (loss_function(q_values, targets, reduction="none") * weights).mean()
            if gradient_pass == 0:
                first_loss = float(td_loss.item())
                self.replay_buffer.update_priorities(
                    indices, (targets - q_values).detach().abs().cpu().tolist()
                )
            total_loss = td_loss
            if self.l2_strength > 0.0:
                # lambda * ||W||^2 over all weights and biases (Sec. 2.2.2).
                total_loss = td_loss + self.l2_strength * sum(
                    parameter.square().sum()
                    for parameter in self.online_network.parameters()
                )
            self.optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.online_network.parameters(), max_norm=10.0)
            self.optimizer.step()

        self._updates += 1
        self._update_target_network()
        return first_loss

    def _update_target_network(self) -> None:
        # Blend in the online weights every iteration, or copy them at an interval.
        if self.soft_update_tau is None:
            if self._updates % self.target_update_interval == 0:
                self.target_network.load_state_dict(self.online_network.state_dict())
            return
        with torch.no_grad():
            for target, online in zip(
                self.target_network.parameters(), self.online_network.parameters()
            ):
                target.lerp_(online, self.soft_update_tau)

    def save(self, path: Path) -> None:
        # Persist model dimensions and optimizer state for safe run continuation.
        torch.save(
            {
                "format_version": 1,
                "observation_size": self.observation_size,
                "action_size": self.action_size,
                "hidden_sizes": list(self.hidden_sizes),
                "model_state_dict": self.online_network.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "updates": self._updates,
            },
            path,
        )

    def load(self, path: Path) -> None:
        # Load versioned checkpoints and continue accepting legacy state dictionaries.
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        if "model_state_dict" in state_dict:
            if (
                state_dict.get("observation_size") != self.observation_size
                or state_dict.get("action_size") != self.action_size
            ):
                raise ValueError(
                    "Checkpoint observation/action sizes do not match this environment"
                )
            saved_sizes = tuple(state_dict.get("hidden_sizes", LEGACY_HIDDEN_SIZES))
            if saved_sizes != self.hidden_sizes:
                raise ValueError(
                    f"Checkpoint hidden layers {saved_sizes} do not match this agent's "
                    f"{self.hidden_sizes}; load it with the hyperparameter set it was "
                    "trained with"
                )
            model_state = state_dict["model_state_dict"]
            self.online_network.load_state_dict(model_state)
            self.target_network.load_state_dict(model_state)
            if "optimizer_state_dict" in state_dict:
                self.optimizer.load_state_dict(state_dict["optimizer_state_dict"])
            self._updates = int(state_dict.get("updates", 0))
        else:
            self.online_network.load_state_dict(state_dict)
            self.target_network.load_state_dict(state_dict)
