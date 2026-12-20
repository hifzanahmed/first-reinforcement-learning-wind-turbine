"""Training and evaluation winds of Soler et al. (2024), Sec. 2.2.5-2.2.6 and Sec. 3."""

from __future__ import annotations

import csv
import math
import random
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Sequence

from turbine_rl.bem import (
    ACTION_SETS,
    DEFAULT_ACTION_SET,
    BEMWindEnvironment,
    TurbineSpec,
    WindCondition,
)
from turbine_rl.benchmarks import DiscretePolicy

DATA_DIRECTORY = Path(__file__).resolve().parent.parent / "data"
# NREL M2 tower, 1-minute averages at 80 m, April 2025.
REAL_WIND_CSV = DATA_DIRECTORY / "m2_apr2025.csv"
# Five days, like the paper's 10-14 July 2023 window.
REAL_WIND_START_DATE = date(2025, 4, 10)
REAL_WIND_DAYS = 5
# Most the real wind may change per time step, so one agent action can keep up: speed
# by 1 m/s, and direction by one yaw step of the action set in use (1 deg for the
# paper's 7 actions, 5 deg for the 27 joint actions), as in the paper, Sec. 2.2.6.
REAL_WIND_MAX_SPEED_STEP_M_S = 1.0
REAL_WIND_MAX_DIRECTION_STEP_DEG = ACTION_SETS[DEFAULT_ACTION_SET].yaw_step_deg
# Narrow and wide winds complete one sinusoidal period over this many steps (Fig. 5).
SINUSOIDAL_WIND_STEPS = 5000


class SteadyWindEnvironment(BEMWindEnvironment):
    """Training episodes: one random steady wind each, ended early once the agent wins."""

    MAX_STEPS = 150
    SPEED_RANGE_M_S = (4.0, 13.0)
    DIRECTION_RANGE_DEG = (-30.0, 30.0)

    def __init__(
        self,
        spec: TurbineSpec = TurbineSpec(),
        seed: int = 7,
        max_steps: int = MAX_STEPS,
        action_set: str = DEFAULT_ACTION_SET,
    ) -> None:
        # Draw a fresh wind per reset from a seeded generator for repeatable training.
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self._wind_rng = random.Random(seed)
        self.max_steps = max_steps
        super().__init__(
            wind_profile=self._steady_profile(), spec=spec, action_set=action_set
        )

    def reset(self) -> list[float]:
        # Start a new episode under a newly drawn steady wind.
        self.wind_profile = self._steady_profile()
        return super().reset()

    def step(self, action: int) -> tuple[list[float], float, bool]:
        # The +5 reward means the agent has won: Cp >= 97.5 % of Cp_nom for 20 steps.
        # A win ends the episode only to save training time: the turbine would keep
        # running at its optimum, so, like the 150-step limit, it is not terminal
        # (last_step_terminal stays False) and learners still count the future reward
        # after it. Otherwise winning (+5, then nothing) would be worth less than
        # staying just below 97.5 % (about 19 with discount 0.95).
        observation, reward, done = super().step(action)
        return observation, reward, done or reward == self.SUSTAINED_EFFICIENCY_REWARD

    def _steady_profile(self) -> tuple[WindCondition, ...]:
        # Speed ~ U(4, 13) m/s and direction ~ U(-30, 30) deg, constant for the episode.
        wind = WindCondition(
            self._wind_rng.uniform(*self.SPEED_RANGE_M_S),
            self._wind_rng.uniform(*self.DIRECTION_RANGE_DEG),
        )
        return (wind,) * self.max_steps


def sinusoidal_wind(
    steps: int,
    speed_range_m_s: tuple[float, float],
    direction_range_deg: tuple[float, float],
    seed: int = 7,
) -> tuple[WindCondition, ...]:
    # One sinusoidal period of speed and direction, each starting at a random phase.
    if steps < 2:
        raise ValueError("A sinusoidal wind needs at least two steps")
    rng = random.Random(seed)
    speed_phase = rng.uniform(0.0, 2.0 * math.pi)
    direction_phase = rng.uniform(0.0, 2.0 * math.pi)

    def wave(bounds: tuple[float, float], phase: float, index: int) -> float:
        middle = (bounds[0] + bounds[1]) / 2.0
        amplitude = (bounds[1] - bounds[0]) / 2.0
        return middle + amplitude * math.sin(2.0 * math.pi * index / steps + phase)

    return tuple(
        WindCondition(
            wave(speed_range_m_s, speed_phase, index),
            wave(direction_range_deg, direction_phase, index),
        )
        for index in range(steps)
    )


def narrow_wind(
    steps: int = SINUSOIDAL_WIND_STEPS, seed: int = 7
) -> tuple[WindCondition, ...]:
    # Narrow validation wind: 7-13 m/s and +/-10 deg.
    return sinusoidal_wind(steps, (7.0, 13.0), (-10.0, 10.0), seed)


def wide_wind(
    steps: int = SINUSOIDAL_WIND_STEPS, seed: int = 7
) -> tuple[WindCondition, ...]:
    # Wide validation wind: 1-13 m/s and +/-30 deg.
    return sinusoidal_wind(steps, (1.0, 13.0), (-30.0, 30.0), seed)


def load_real_wind(
    csv_path: Path = REAL_WIND_CSV,
    start_date: date | None = REAL_WIND_START_DATE,
    days: int = REAL_WIND_DAYS,
    max_speed_step_m_s: float = REAL_WIND_MAX_SPEED_STEP_M_S,
    max_direction_step_deg: float = REAL_WIND_MAX_DIRECTION_STEP_DEG,
) -> tuple[WindCondition, ...]:
    """Load measured wind, made continuous and rate-limited to one change per time step.

    The speed and direction columns are the first whose header contains "speed" and
    "direction". If the file has a DATE column and start_date is given, only rows from
    start_date through the following days - 1 days are used; otherwise every row is.
    Direction is unwrapped (no 360 -> 0 jumps), measured from the first reading, and
    may exceed +/-180 deg. Each step, speed and direction move toward the measurement
    by at most max_speed_step_m_s and max_direction_step_deg.
    """
    if days < 1 or max_speed_step_m_s <= 0 or max_direction_step_deg <= 0:
        raise ValueError("Days and per-step limits must be positive")
    speeds: list[float] = []
    directions: list[float] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"Wind CSV has no header: {csv_path}")
        speed_column = _find_column(reader.fieldnames, "speed", csv_path)
        direction_column = _find_column(reader.fieldnames, "direction", csv_path)
        date_column = next(
            (name for name in reader.fieldnames if name.strip().lower().startswith("date")),
            None,
        )
        end_date = None if start_date is None else start_date + timedelta(days=days)
        for line_number, row in enumerate(reader, start=2):
            if date_column is not None and start_date is not None:
                row_date = _parse_date(row[date_column], line_number)
                if not start_date <= row_date < end_date:
                    continue
            try:
                speed = float(row[speed_column])
                direction = float(row[direction_column])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid wind reading on CSV line {line_number}: {exc}"
                ) from exc
            if not math.isfinite(speed) or not math.isfinite(direction) or speed < 0:
                raise ValueError(
                    f"Wind reading on CSV line {line_number} must be finite "
                    "with non-negative speed"
                )
            speeds.append(speed)
            directions.append(direction)
    if not speeds:
        raise ValueError(f"No wind readings in the selected window of {csv_path}")
    unwrapped = _unwrap_degrees(directions)
    relative = [direction - unwrapped[0] for direction in unwrapped]
    return tuple(
        WindCondition(speed, direction)
        for speed, direction in zip(
            _rate_limit(speeds, max_speed_step_m_s),
            _rate_limit(relative, max_direction_step_deg),
        )
    )


def make_evaluation_environments(
    spec: TurbineSpec = TurbineSpec(),
    seed: int = 7,
    sinusoidal_steps: int = SINUSOIDAL_WIND_STEPS,
    real_wind_csv: Path = REAL_WIND_CSV,
    real_start_date: date | None = REAL_WIND_START_DATE,
    real_days: int = REAL_WIND_DAYS,
    action_set: str = DEFAULT_ACTION_SET,
) -> dict[str, BEMWindEnvironment]:
    # Build the narrow, wide, and real validation environments of Sec. 2.2.6. The real
    # wind's direction may change by at most one yaw step of the chosen action set.
    if action_set not in ACTION_SETS:
        raise ValueError(f"Unknown action set '{action_set}'")
    real_wind = load_real_wind(
        real_wind_csv,
        real_start_date,
        real_days,
        max_direction_step_deg=ACTION_SETS[action_set].yaw_step_deg,
    )
    return {
        "narrow": BEMWindEnvironment(
            wind_profile=narrow_wind(sinusoidal_steps, seed), spec=spec, action_set=action_set
        ),
        "wide": BEMWindEnvironment(
            wind_profile=wide_wind(sinusoidal_steps, seed + 1), spec=spec, action_set=action_set
        ),
        "real": BEMWindEnvironment(wind_profile=real_wind, spec=spec, action_set=action_set),
    }


def ccf(environment: BEMWindEnvironment, policy: DiscretePolicy) -> float:
    # Control capacity factor (Sec. 3): 100 * mean(Cp) / Cp_nom over one full episode.
    reset = getattr(policy, "reset", None)
    if reset is not None:
        reset()
    state = environment.reset()
    coefficients: list[float] = []
    done = False
    while not done:
        state, _, done = environment.step(policy.select_action(state))
        coefficients.append(environment.last_power_coefficient)
    mean_coefficient = sum(coefficients) / len(coefficients)
    return 100.0 * mean_coefficient / environment.nominal_power_coefficient


def format_ccf_table(results: dict[str, dict[str, float]]) -> str:
    # Render CCF (%) with one row per policy and one column per environment.
    environments = list(next(iter(results.values())))
    name_width = max(len("Policy"), *(len(name) for name in results))
    header = "Policy".ljust(name_width) + "".join(
        f"  {name:>8}" for name in environments
    )
    lines = ["Control capacity factor, CCF (%)", header, "-" * len(header)]
    for name, row in results.items():
        lines.append(
            name.ljust(name_width)
            + "".join(f"  {row[environment]:8.1f}" for environment in environments)
        )
    return "\n".join(lines)


def _find_column(fieldnames: Sequence[str], keyword: str, csv_path: Path) -> str:
    # Pick the first header containing a keyword, case-insensitively.
    for name in fieldnames:
        if keyword in name.lower():
            return name
    raise ValueError(f"Wind CSV has no column containing '{keyword}': {csv_path}")


def _parse_date(value: str, line_number: int) -> date:
    # Accept the M2 tower's M/D/YYYY dates and ISO YYYY-MM-DD dates.
    for date_format in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value.strip(), date_format).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date '{value}' on CSV line {line_number}")


def _unwrap_degrees(directions: Sequence[float]) -> list[float]:
    # Remove 360-degree jumps so each step takes the shorter way round.
    unwrapped = [directions[0]]
    for direction in directions[1:]:
        change = (direction - unwrapped[-1] + 180.0) % 360.0 - 180.0
        unwrapped.append(unwrapped[-1] + change)
    return unwrapped


def _rate_limit(values: Sequence[float], max_step: float) -> list[float]:
    # Follow a series while moving at most max_step per time step.
    limited = [values[0]]
    for value in values[1:]:
        change = max(-max_step, min(max_step, value - limited[-1]))
        limited.append(limited[-1] + change)
    return limited
