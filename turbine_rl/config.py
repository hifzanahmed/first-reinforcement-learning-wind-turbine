"""Default paths and run settings for the DDQN application."""

from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Hyperparameters:
    """Learning settings for the DDQN agent and its training loop."""

    hidden_sizes: tuple[int, ...]
    loss: str  # "mse" or "huber"
    l2_strength: float  # lambda in: loss + lambda * ||W||^2
    learning_rate: float
    batch_size: int
    discount_factor: float
    # Soft target update rate per training iteration; None means a hard copy
    # every target_update_interval iterations instead.
    soft_update_tau: float | None
    target_update_interval: int
    gradient_passes: int  # Optimizer steps per sampled batch
    per_alpha: float
    per_epsilon: float
    epsilon_start: float
    epsilon_end: float
    epsilon_decay: float  # Multiplier per episode; 1.0 keeps epsilon fixed
    episodes: int


HYPERPARAMETER_SETS = {
    # Optimized set of Soler et al. (2024), Table 1 and Sec. 2.2.2.
    "paper": Hyperparameters(
        hidden_sizes=(256, 128, 64),
        loss="mse",
        l2_strength=0.00859,
        learning_rate=0.00033,
        batch_size=16,
        discount_factor=0.95,
        soft_update_tau=0.1,
        target_update_interval=1,
        gradient_passes=3,
        per_alpha=0.6711,
        per_epsilon=0.01,
        epsilon_start=0.3,
        epsilon_end=0.3,
        epsilon_decay=1.0,
        episodes=149,
    ),
    # This project's settings before the paper's set was adopted.
    "legacy": Hyperparameters(
        hidden_sizes=(128, 128),
        loss="huber",
        l2_strength=0.0,
        learning_rate=1e-3,
        batch_size=64,
        discount_factor=0.99,
        soft_update_tau=None,
        target_update_interval=100,
        gradient_passes=1,
        per_alpha=0.6,
        per_epsilon=1e-5,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        episodes=300,
    ),
}

# The paper's optimized set with a weaker L2 penalty, 0.0001 instead of 0.00859. The
# paper tuned 0.00859 for its own network (action as input, one output); on this repo's
# network (one output per action) it shrinks the weights until every action looks the
# same, and the agent always picks one action. With 0.0001 the agent uses all its
# actions and beats PID (see the fix-5 comparison). Every other value is Table 1's.
HYPERPARAMETER_SETS["adjusted"] = replace(HYPERPARAMETER_SETS["paper"], l2_strength=0.0001)


@dataclass(frozen=True)
class TrainingConfig:
    """Default paths and the choice of hyperparameter set."""

    csv_path: Path = Path(__file__).resolve().parent.parent / "data" / "Input.csv"
    hyperparameter_set: str = "adjusted"  # A key of HYPERPARAMETER_SETS
    action_set: str = "paper7"  # "paper7" (Soler et al., 7 actions) or "joint27"
    seed: int = 7
    # Set a path to save the trained agent; use that same path as load_path later.
    checkpoint_path: Path | None = None
    # Set to a previously saved checkpoint to restore the agent; None starts fresh.
    load_path: Path | None = None
    metrics_path: Path | None = None
    eval_only: bool = False


CONFIG = TrainingConfig()
