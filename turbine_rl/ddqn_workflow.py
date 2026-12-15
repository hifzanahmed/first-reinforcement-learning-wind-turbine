"""DDQN training and evaluation workflow."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Sequence

import torch

from turbine_rl.agent import DoubleDQNAgent
from turbine_rl.bem import annual_energy_mwh
from turbine_rl.benchmarks import (
    DiscretePolicy,
    PIDController,
    UncontrolledPolicy,
    ValueIterationController,
)
from turbine_rl.config import CONFIG
from turbine_rl.environment import CsvWindEnvironment
from turbine_rl.scenarios import (
    REAL_WIND_CSV,
    REAL_WIND_DAYS,
    REAL_WIND_START_DATE,
    SteadyWindEnvironment,
    ccf,
    format_ccf_table,
    make_evaluation_environments,
)
from turbine_rl.training import EpisodeMetrics, evaluate, train


def _parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    """Get the settings for running the DDQN workflow.

    When you start the program from a terminal, this reads the options you
    entered there. Code or tests can also pass in their own list of options.
    The returned settings tell ``main`` which environment and files to use,
    how to train or evaluate, and where to save the results.
    """
    parser = argparse.ArgumentParser(description="Train/evaluate the offline DDQN workflow.")
    parser.add_argument(
        "--environment",
        choices=("bem", "csv-mock"),
        default="bem",
        help=(
            "Select the BEM simulator (trained on random steady winds, evaluated "
            "on narrow, wide, and real winds) or the legacy CSV-backed mock"
        ),
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=CONFIG.csv_path,
        help="Legacy CSV mock input with pre-recorded turbine-state columns",
    )
    parser.add_argument(
        "--wind-csv",
        type=Path,
        default=REAL_WIND_CSV,
        help=(
            "Measured wind for the real-wind evaluation only (columns containing "
            "'speed' and 'direction', optional DATE column)"
        ),
    )
    parser.add_argument(
        "--real-start-date",
        type=_parse_start_date,
        default=REAL_WIND_START_DATE,
        help="First day (YYYY-MM-DD) of the real-wind window, or 'all' for every row",
    )
    parser.add_argument("--real-days", type=int, default=REAL_WIND_DAYS)
    parser.add_argument(
        "--compare-baselines",
        action="store_true",
        help="Add PID and value-iteration rows to the CCF table",
    )
    parser.add_argument("--vi-sample-steps", type=int, default=2000)
    parser.add_argument("--episodes", type=int, default=CONFIG.episodes)
    parser.add_argument("--batch-size", type=int, default=CONFIG.batch_size)
    parser.add_argument(
        "--target-update-interval", type=int, default=CONFIG.target_update_interval
    )
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    parser.add_argument("--checkpoint", type=Path, default=CONFIG.checkpoint_path)
    parser.add_argument("--load", type=Path, default=CONFIG.load_path)
    parser.add_argument("--metrics", type=Path, default=CONFIG.metrics_path)
    parser.add_argument("--eval-only", action="store_true", default=CONFIG.eval_only)
    return parser.parse_args(arguments)


def _parse_start_date(value: str) -> date | None:
    # Read the real-wind window start; "all" selects every row of the file.
    if value.strip().lower() == "all":
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected YYYY-MM-DD or 'all', got '{value}'"
        ) from exc


def _seed_everything(seed: int) -> None:
    # Seed Python and PyTorch generators for repeatable offline experiments.
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_metrics(path: Path, metrics: list[EpisodeMetrics]) -> None:
    # Export the structured episode history as a portable JSON artifact.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([asdict(metric) for metric in metrics], indent=2),
        encoding="utf-8",
    )


def main(arguments: Sequence[str] | None = None) -> None:
    # Train DDQN on random steady winds, then report CCF on narrow, wide, and real winds.
    args = _parse_args(arguments) # cli run time arguments or test-supplied arguments by user
    if (
        args.episodes < 1
        or args.batch_size < 1
        or args.target_update_interval < 1
    ):
        raise ValueError(
            "episodes, batch size, and target update interval must be positive"
        )
    if args.vi_sample_steps < 1:
        raise ValueError("value-iteration sample steps must be positive")
    if args.real_days < 1:
        raise ValueError("real-wind days must be positive")
    if args.eval_only and args.load is None:
        raise ValueError("--eval-only requires --load CHECKPOINT")
    if args.compare_baselines and args.environment != "bem":
        raise ValueError("--compare-baselines requires --environment bem")

    _seed_everything(args.seed)

    # Training: random steady winds for BEM (Sec. 2.2.5), or the whole legacy CSV.
    training_environment = (
        SteadyWindEnvironment(seed=args.seed)
        if args.environment == "bem"
        else CsvWindEnvironment(args.csv)
    )
    agent = DoubleDQNAgent(
        observation_size=training_environment.observation_size,
        action_size=training_environment.action_size,
        batch_size=args.batch_size,
        target_update_interval=args.target_update_interval,
    )
    # Optional resume logic: CONFIG.load_path defaults to None, so this is skipped
    # unless a checkpoint path is explicitly supplied with --load. this is junk code and no use until checkpoint is saved and provided.
    if args.load is not None:
        agent.load(args.load)

    if not args.eval_only:
        history = train(training_environment, agent, episodes=args.episodes)
        if args.checkpoint is not None:
            # Save a versioned checkpoint after the final training episode.
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            agent.save(args.checkpoint)
        if args.metrics is not None:
            _write_metrics(args.metrics, history)

    if args.environment != "bem":
        print(
            "Greedy training-data reward: "
            f"{evaluate(training_environment, agent):.3f}"
        )
        return

    # Evaluation (Sec. 2.2.6 and 3): CCF of each policy on the three validation winds.
    environments = make_evaluation_environments(
        seed=args.seed,
        real_wind_csv=args.wind_csv,
        real_start_date=args.real_start_date,
        real_days=args.real_days,
    )
    # All environments share one turbine spec, so each policy is built once.
    reference = environments["narrow"]
    policies: dict[str, DiscretePolicy] = {"DDQN": agent}
    if args.compare_baselines:
        value_iteration = ValueIterationController(SteadyWindEnvironment(seed=args.seed))
        value_iteration.fit(sample_steps=args.vi_sample_steps, seed=args.seed)
        policies["Value iteration"] = value_iteration
        policies["PID"] = PIDController(reference)
    policies["Uncontrolled"] = UncontrolledPolicy(reference)
    results: dict[str, dict[str, float]] = {}
    real_energy_mwh: dict[str, float] = {}
    for name, policy in policies.items():
        results[name] = {
            environment_name: ccf(environment, policy)
            for environment_name, environment in environments.items()
        }
        # The real-wind environment still holds this policy's episode energy.
        real = environments["real"]
        real_energy_mwh[name] = annual_energy_mwh(
            real.episode_energy_j, real.duration_seconds
        )
    print(format_ccf_table(results))
    print("Real wind, annualized mean-power estimate (MWh):")
    for name, energy in real_energy_mwh.items():
        print(f"  {name}: {energy:.3f}")

