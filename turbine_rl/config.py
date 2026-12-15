"""Default paths and run settings for the DDQN application."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    """Defaults for offline CSV training and held-out evaluation."""

    csv_path: Path = Path(__file__).resolve().parent.parent / "data" / "Input.csv"
    episodes: int = 300
    batch_size: int = 64
    target_update_interval: int = 100
    seed: int = 7
    # Set a path to save the trained agent; use that same path as load_path later.
    checkpoint_path: Path | None = None
    # Set to a previously saved checkpoint to restore the agent; None starts fresh.
    load_path: Path | None = None
    metrics_path: Path | None = None
    eval_only: bool = False


CONFIG = TrainingConfig()
