"""Illustrative blade-element/momentum turbine environment and wind generator."""

from __future__ import annotations

import csv
import functools
import itertools
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class TurbineSpec:
    """Generic turbine inputs; replace every default with the studied turbine data."""

    rotor_radius_m: float = 30.0
    hub_radius_m: float = 2.4
    blade_count: int = 3
    radial_fractions: tuple[float, ...] = (0.2, 0.35, 0.5, 0.65, 0.8, 0.95)
    chord_m: tuple[float, ...] = (3.2, 3.0, 2.6, 2.1, 1.6, 1.0)
    twist_deg: tuple[float, ...] = (14.0, 9.0, 5.5, 3.0, 1.2, 0.0)
    air_density_kg_m3: float = 1.225
    rated_wind_speed_m_s: float = 12.0
    rated_power_w: float = 2_000_000.0
    # Allowed rotor speed of Soler et al. (2024), Sec. 2.2: 6-25 rpm.
    min_rotor_speed_rad_s: float = 6.0 * 2.0 * math.pi / 60.0
    max_rotor_speed_rad_s: float = 25.0 * 2.0 * math.pi / 60.0
    time_step_s: float = 1.0
    max_pitch_deg: float = 25.0
    max_yaw_error_deg: float = 30.0
    tip_speed_ratio: float = 7.0

    def __post_init__(self) -> None:
        # Reject geometry or operating data that would make the BEM calculation invalid.
        if len(self.radial_fractions) != len(self.chord_m) or len(self.chord_m) != len(self.twist_deg):
            raise ValueError("Radial fractions, chord, and twist arrays must match")
        if not 2 <= self.blade_count or not 0 < self.hub_radius_m < self.rotor_radius_m:
            raise ValueError("Blade count and hub/rotor radii are invalid")
        if any(
            not self.hub_radius_m / self.rotor_radius_m < radius < 1
            for radius in self.radial_fractions
        ):
            raise ValueError("Radial fractions must fall outside the hub and inside the tip")
        if tuple(sorted(self.radial_fractions)) != self.radial_fractions:
            raise ValueError("Radial fractions must be in increasing order")
        if any(chord <= 0 for chord in self.chord_m):
            raise ValueError("Blade chord lengths must be positive")
        if (
            self.rated_power_w <= 0
            or self.rated_wind_speed_m_s <= 0
            or self.air_density_kg_m3 <= 0
            or self.time_step_s <= 0
            or self.max_rotor_speed_rad_s <= self.min_rotor_speed_rad_s
            or self.min_rotor_speed_rad_s <= 0
            or self.max_pitch_deg <= 0
            or self.tip_speed_ratio <= 0
        ):
            raise ValueError("Turbine operating parameters are outside valid ranges")


@dataclass(frozen=True)
class WindCondition:
    """One time-aligned ambient wind-speed and direction observation."""

    speed_m_s: float
    direction_error_deg: float


@dataclass(frozen=True)
class BEMResult:
    """Integrated aerodynamic loads computed over all blade elements."""

    power_w: float
    torque_nm: float
    thrust_n: float
    # Extreme blade-element angles of attack at the converged solution (NaN if no inflow).
    min_angle_of_attack_deg: float = math.nan
    max_angle_of_attack_deg: float = math.nan


def generate_turbulent_wind(
    steps: int,
    mean_speed_m_s: float = 8.0,
    turbulence_intensity: float = 0.12,
    seed: int = 7,
    time_step_s: float = 1.0,
) -> tuple[WindCondition, ...]:
    # Generate reproducible correlated speed/direction fluctuations as a synthetic profile.
    if steps < 1 or mean_speed_m_s <= 0 or time_step_s <= 0:
        raise ValueError("Steps, mean wind speed, and time step must be positive")
    if not 0.0 <= turbulence_intensity <= 0.5:
        raise ValueError("Turbulence intensity must be between zero and 0.5")
    rng = random.Random(seed)
    speed_noise = 0.0
    direction_noise = 0.0
    profile: list[WindCondition] = []
    correlation = math.exp(-time_step_s / 10.0)
    for _ in range(steps):
        # Use a correlated Gaussian process rather than independent random gusts.
        speed_noise = (
            correlation * speed_noise
            + math.sqrt(1.0 - correlation**2)
            * rng.gauss(0.0, mean_speed_m_s * turbulence_intensity)
        )
        direction_noise = (
            correlation * direction_noise
            + math.sqrt(1.0 - correlation**2) * rng.gauss(0.0, 5.0)
        )
        profile.append(
            WindCondition(max(0.1, mean_speed_m_s + speed_noise), direction_noise)
        )
    return tuple(profile)


class BladeElementMomentumModel:
    """Steady BEM solver using an explicitly approximate generic airfoil polar."""

    def __init__(self, spec: TurbineSpec = TurbineSpec()) -> None:
        # Keep geometry and solver settings together for repeatable simulations.
        self.spec = spec

    def calculate(
        self,
        wind_speed_m_s: float,
        rotor_speed_rad_s: float,
        pitch_deg: float,
        yaw_error_deg: float,
        max_iterations: int = 100,
        tolerance: float = 1e-5,
    ) -> BEMResult:
        # Iterate axial/tangential induction at each blade station and integrate loads.
        if wind_speed_m_s < 0 or rotor_speed_rad_s <= 0 or pitch_deg < 0:
            raise ValueError("Wind must be non-negative; rotor speed positive; pitch non-negative")
        spec = self.spec
        axial_wind = wind_speed_m_s * max(
            math.cos(math.radians(yaw_error_deg)), 0.0
        )
        if axial_wind <= 1e-6:
            return BEMResult(0.0, 0.0, 0.0)
        radii = [fraction * spec.rotor_radius_m for fraction in spec.radial_fractions]
        edges = [spec.hub_radius_m]
        edges.extend((left + right) / 2.0 for left, right in zip(radii, radii[1:]))
        edges.append(spec.rotor_radius_m)
        total_torque = 0.0
        total_thrust = 0.0
        angles_of_attack_deg: list[float] = []
        for index, radius in enumerate(radii):
            # Solve one annular blade element with Prandtl hub and tip-loss factors.
            annulus_width = edges[index + 1] - edges[index]
            axial_induction = 0.25
            tangential_induction = 0.0
            for _ in range(max_iterations):
                axial_velocity = axial_wind * (1.0 - axial_induction)
                tangential_velocity = rotor_speed_rad_s * radius * (
                    1.0 + tangential_induction
                )
                inflow_angle = math.atan2(axial_velocity, tangential_velocity)
                sin_phi = max(abs(math.sin(inflow_angle)), 1e-4)
                angle_of_attack = inflow_angle - math.radians(
                    spec.twist_deg[index] + pitch_deg
                )
                lift_coefficient = max(
                    -1.5, min(1.5, 2.0 * math.pi * angle_of_attack)
                )
                drag_coefficient = 0.008 + 0.01 * lift_coefficient**2
                normal_coefficient = (
                    lift_coefficient * math.cos(inflow_angle)
                    + drag_coefficient * math.sin(inflow_angle)
                )
                tangential_coefficient = (
                    lift_coefficient * math.sin(inflow_angle)
                    - drag_coefficient * math.cos(inflow_angle)
                )
                solidity = (
                    spec.blade_count * spec.chord_m[index] / (2.0 * math.pi * radius)
                )
                tip_loss = self._loss_factor(
                    spec.blade_count,
                    (spec.rotor_radius_m - radius) / (radius * sin_phi),
                )
                hub_loss = self._loss_factor(
                    spec.blade_count,
                    (radius - spec.hub_radius_m) / (spec.hub_radius_m * sin_phi),
                )
                loss = max(tip_loss * hub_loss, 0.05)
                # Clamp unstable/high-induction solutions in this simplified solver.
                cn = max(normal_coefficient, 0.05)
                axial_denominator = (
                    4.0 * loss * math.sin(inflow_angle) ** 2 / (solidity * cn) + 1.0
                )
                next_axial = max(0.0, min(0.45, 1.0 / axial_denominator))
                ct = tangential_coefficient
                tangential_denominator = (
                    4.0
                    * loss
                    * math.sin(inflow_angle)
                    * math.cos(inflow_angle)
                    / (solidity * ct)
                    - 1.0
                    if abs(ct) > 1e-6
                    else math.inf
                )
                next_tangential = (
                    max(-0.5, min(1.5, 1.0 / tangential_denominator))
                    if math.isfinite(tangential_denominator)
                    and abs(tangential_denominator) > 1e-6
                    else tangential_induction
                )
                if max(
                    abs(next_axial - axial_induction),
                    abs(next_tangential - tangential_induction),
                ) < tolerance:
                    axial_induction = next_axial
                    tangential_induction = next_tangential
                    break
                axial_induction = 0.75 * axial_induction + 0.25 * next_axial
                tangential_induction = (
                    0.75 * tangential_induction + 0.25 * next_tangential
                )

            # Integrate final normal/tangential blade loads over this annulus.
            axial_velocity = axial_wind * (1.0 - axial_induction)
            tangential_velocity = rotor_speed_rad_s * radius * (
                1.0 + tangential_induction
            )
            relative_speed_squared = axial_velocity**2 + tangential_velocity**2
            dynamic_pressure_area = (
                0.5
                * spec.air_density_kg_m3
                * relative_speed_squared
                * spec.chord_m[index]
                * spec.blade_count
                * annulus_width
            )
            inflow_angle = math.atan2(axial_velocity, tangential_velocity)
            angle_of_attack = inflow_angle - math.radians(
                spec.twist_deg[index] + pitch_deg
            )
            angles_of_attack_deg.append(math.degrees(angle_of_attack))
            lift_coefficient = max(
                -1.5, min(1.5, 2.0 * math.pi * angle_of_attack)
            )
            drag_coefficient = 0.008 + 0.01 * lift_coefficient**2
            normal = lift_coefficient * math.cos(inflow_angle) + drag_coefficient * math.sin(inflow_angle)
            tangential = lift_coefficient * math.sin(inflow_angle) - drag_coefficient * math.cos(inflow_angle)
            total_thrust += dynamic_pressure_area * normal
            total_torque += dynamic_pressure_area * tangential * radius

        # Convert integrated aerodynamic torque to non-negative shaft power.
        torque = max(total_torque, 0.0)
        return BEMResult(
            max(torque * rotor_speed_rad_s, 0.0),
            torque,
            max(total_thrust, 0.0),
            min(angles_of_attack_deg),
            max(angles_of_attack_deg),
        )

    @staticmethod
    def _loss_factor(blade_count: int, exponent_argument: float) -> float:
        # Calculate a bounded Prandtl loss factor near blade tips or the hub.
        exponent = math.exp(-max(blade_count * exponent_argument / 2.0, 0.0))
        return 2.0 / math.pi * math.acos(max(-1.0, min(1.0, exponent)))


def power_coefficient(spec: TurbineSpec, power_w: float, wind_speed_m_s: float) -> float:
    # Normalize aerodynamic rotor power by the power in the free-stream wind.
    if wind_speed_m_s <= 1e-6:
        return 0.0
    available_w = (
        0.5
        * spec.air_density_kg_m3
        * math.pi
        * spec.rotor_radius_m**2
        * wind_speed_m_s**3
    )
    return power_w / available_w


@dataclass(frozen=True)
class NominalOperatingPoint:
    """Peak zero-yaw power coefficient and the TSR and pitch that reach it."""

    power_coefficient: float
    tip_speed_ratio: float
    pitch_deg: float


def nominal_power_coefficient(spec: TurbineSpec) -> float:
    # Peak zero-yaw Cp of a turbine (Cp_nom), the reward and CCF normalizer.
    return nominal_operating_point(spec).power_coefficient


@functools.lru_cache(maxsize=None)
def nominal_operating_point(spec: TurbineSpec) -> NominalOperatingPoint:
    # Find the peak zero-yaw Cp by a coarse TSR/pitch sweep refined around the best point.
    # Cp depends only on TSR and pitch in this solver, so one reference wind speed suffices.
    model = BladeElementMomentumModel(spec)
    wind_speed = spec.rated_wind_speed_m_s

    def cp_at(tsr: float, pitch: float) -> float:
        rotor_speed = tsr * wind_speed / spec.rotor_radius_m
        result = model.calculate(wind_speed, rotor_speed, pitch, 0.0)
        return power_coefficient(spec, result.power_w, wind_speed)

    def sweep(tsr_values, pitch_values) -> tuple[float, float, float]:
        return max(
            (cp_at(tsr, pitch), tsr, pitch)
            for tsr in tsr_values
            for pitch in pitch_values
        )

    def grid(lower: float, upper: float, step: float) -> list[float]:
        count = int(round((upper - lower) / step))
        return [lower + index * step for index in range(count + 1)]

    best_cp, best_tsr, best_pitch = sweep(
        grid(0.5, 20.0, 0.5), grid(0.0, spec.max_pitch_deg, 1.0)
    )
    for tsr_step, pitch_step in ((0.05, 0.1), (0.005, 0.01)):
        tsr_values = grid(
            max(0.1, best_tsr - 10 * tsr_step), best_tsr + 10 * tsr_step, tsr_step
        )
        pitch_values = [
            pitch
            for pitch in grid(best_pitch - 10 * pitch_step, best_pitch + 10 * pitch_step, pitch_step)
            if 0.0 <= pitch <= spec.max_pitch_deg
        ]
        best_cp, best_tsr, best_pitch = max(
            (best_cp, best_tsr, best_pitch), sweep(tsr_values, pitch_values)
        )
    if best_cp <= 0:
        raise ValueError("Turbine spec produces no positive power coefficient")
    return NominalOperatingPoint(best_cp, best_tsr, best_pitch)


@dataclass(frozen=True)
class BEMControlAction:
    """Discrete commanded changes for rotor speed, yaw, and pitch."""

    rotor_speed_delta_rad_s: float
    yaw_delta_deg: float
    pitch_delta_deg: float


HOLD = BEMControlAction(0.0, 0.0, 0.0)


@dataclass(frozen=True)
class ActionSet:
    """The discrete actions an agent may choose from, and their step sizes."""

    name: str
    rotor_step_rad_s: float
    yaw_step_deg: float
    pitch_step_deg: float
    # True: every combination of -1/0/+1 steps on all three controls (27 actions).
    # False: one control changes by one step, or none changes (7 actions).
    joint: bool

    @property
    def actions(self) -> tuple[BEMControlAction, ...]:
        # Build the action table in a fixed, documented order.
        rotor, yaw, pitch = self.rotor_step_rad_s, self.yaw_step_deg, self.pitch_step_deg
        if self.joint:
            return tuple(
                BEMControlAction(*values)
                for values in itertools.product(
                    (-rotor, 0.0, rotor), (-yaw, 0.0, yaw), (-pitch, 0.0, pitch)
                )
            )
        # Soler et al. (2024), Sec. 2.2, actions a1-a7 in the paper's order.
        return (
            BEMControlAction(0.0, yaw, 0.0),
            BEMControlAction(0.0, -yaw, 0.0),
            BEMControlAction(0.0, 0.0, pitch),
            BEMControlAction(0.0, 0.0, -pitch),
            BEMControlAction(rotor, 0.0, 0.0),
            BEMControlAction(-rotor, 0.0, 0.0),
            HOLD,
        )

    def allows(self, control: BEMControlAction) -> bool:
        # Whether a combined move changes each control by at most one step of this set.
        return all(
            any(math.isclose(delta, value, abs_tol=1e-12) for value in (-step, 0.0, step))
            for delta, step in (
                (control.rotor_speed_delta_rad_s, self.rotor_step_rad_s),
                (control.yaw_delta_deg, self.yaw_step_deg),
                (control.pitch_delta_deg, self.pitch_step_deg),
            )
        )


ACTION_SETS = {
    # The paper's 7 actions: yaw +/-1 deg, pitch +/-1 deg, rotor +/-1 rpm, or none.
    "paper7": ActionSet("paper7", 2.0 * math.pi / 60.0, 1.0, 1.0, joint=False),
    # This project's earlier 27 joint actions: rotor +/-0.1 rad/s, yaw +/-5 deg,
    # pitch +/-1 deg, all combinations.
    "joint27": ActionSet("joint27", 0.1, 5.0, 1.0, joint=True),
}
DEFAULT_ACTION_SET = "paper7"


class BEMWindEnvironment:
    """Turbulent-wind environment driven by a generic BEM turbine model."""

    # Reward terms and allowed operating set S from Soler et al. (2024), Sec. 2.2.3.
    FORBIDDEN_ACTION_REWARD = -2.0
    SUSTAINED_EFFICIENCY_REWARD = 5.0
    SUSTAINED_EFFICIENCY_THRESHOLD = 0.975
    SUSTAINED_EFFICIENCY_STEPS = 20
    TIP_SPEED_RATIO_BOUNDS = (3.0, 12.0)
    ANGLE_OF_ATTACK_BOUNDS_DEG = (-10.0, 15.0)

    def __init__(
        self,
        wind_profile: Sequence[WindCondition] | None = None,
        spec: TurbineSpec = TurbineSpec(),
        wind_seed: int = 7,
        episode_steps: int = 300,
        mean_wind_speed_m_s: float = 8.0,
        turbulence_intensity: float = 0.12,
        wind_csv_path: Path | None = None,
        start_index: int = 0,
        end_index: int | None = None,
        action_set: str = DEFAULT_ACTION_SET,
    ) -> None:
        # Prepare a deterministic wind episode from a profile, CSV, or synthetic process.
        if action_set not in ACTION_SETS:
            raise ValueError(
                f"Unknown action set '{action_set}'; choose from {', '.join(ACTION_SETS)}"
            )
        self.action_set = ACTION_SETS[action_set]
        self.actions = self.action_set.actions
        self.spec = spec
        self.model = BladeElementMomentumModel(spec)
        if wind_profile is not None and wind_csv_path is not None:
            raise ValueError("Specify either wind_profile or wind_csv_path, not both")
        if wind_csv_path is not None:
            samples = self._load_wind_csv(wind_csv_path)
            stop_index = len(samples) if end_index is None else end_index
            if not 0 <= start_index < stop_index <= len(samples):
                raise ValueError("CSV sample range must be non-empty and within the file")
            self.wind_profile = tuple(samples[start_index:stop_index])
        elif wind_profile is not None:
            self.wind_profile = tuple(wind_profile)
        else:
            self.wind_profile = generate_turbulent_wind(
                episode_steps,
                mean_wind_speed_m_s,
                turbulence_intensity,
                wind_seed,
                spec.time_step_s,
            )
        if not self.wind_profile:
            raise ValueError("Wind profile must contain at least one time step")
        if any(
            not math.isfinite(sample.speed_m_s)
            or not math.isfinite(sample.direction_error_deg)
            or sample.speed_m_s < 0
            for sample in self.wind_profile
        ):
            raise ValueError("Wind profile readings must be finite with non-negative speed")
        self._cp_nominal = nominal_power_coefficient(spec)
        # True when the last step ended the task with no future reward to come. Never
        # true here: a turbine has no end state. Episodes stop when the wind record
        # runs out, at a training time limit, or on a win, but the turbine would keep
        # running, so learners keep valuing the future (time-limit truncation).
        self.last_step_terminal = False
        self._index = 0
        self._episode_energy_j = 0.0
        self._last_power_w = 0.0
        self._last_power_coefficient = 0.0
        self._high_efficiency_streak = 0
        self._rotor_speed_rad_s = self._optimal_speed(self.wind_profile[0].speed_m_s)
        self._yaw_heading_deg = 0.0
        self._pitch_deg = 2.0

    @staticmethod
    def _load_wind_csv(csv_path: Path) -> list[WindCondition]:
        # Validate and load the second input format for BEM wind time histories.
        profile: list[WindCondition] = []
        with csv_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
            reader = csv.DictReader(csv_file)
            required = {"wind_speed", "wind_direction_error"}
            if reader.fieldnames is None:
                raise ValueError(f"Wind CSV has no header: {csv_path}")
            missing = required.difference(reader.fieldnames)
            if missing:
                raise ValueError(
                    f"Wind CSV is missing columns: {', '.join(sorted(missing))}"
                )
            for line_number, row in enumerate(reader, start=2):
                try:
                    speed = float(row["wind_speed"])
                    direction = float(row["wind_direction_error"])
                    if not math.isfinite(speed) or not math.isfinite(direction):
                        raise ValueError("values must be finite")
                    if speed < 0:
                        raise ValueError("wind_speed must be non-negative")
                    profile.append(WindCondition(speed, direction))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid wind reading on CSV line {line_number}: {exc}"
                    ) from exc
        if not profile:
            raise ValueError(f"Wind CSV contains no data rows: {csv_path}")
        return profile

    @property
    def observation_size(self) -> int:
        # Return the feature count consumed by the DDQN network.
        return 9

    @property
    def action_size(self) -> int:
        # Return the number of discrete actions in the chosen action set.
        return len(self.actions)

    @property
    def episode_energy_j(self) -> float:
        # Expose electrical energy accumulated during the current episode.
        return self._episode_energy_j

    @property
    def nominal_power_coefficient(self) -> float:
        # Peak zero-yaw Cp of this turbine, the reward's normalizing constant.
        return self._cp_nominal

    @property
    def last_power_coefficient(self) -> float:
        # Aerodynamic Cp from the most recent step, before generator losses.
        return self._last_power_coefficient

    @property
    def duration_seconds(self) -> float:
        # Convert profile length to elapsed simulated seconds.
        return len(self.wind_profile) * self.spec.time_step_s

    def reset(self) -> list[float]:
        # Reset actuators and rotor state to a repeatable initial operating point.
        self._index = 0
        self.last_step_terminal = False
        self._episode_energy_j = 0.0
        self._last_power_w = 0.0
        self._last_power_coefficient = 0.0
        self._high_efficiency_streak = 0
        # Start at working speed (TSR 7 in the first wind), inside the allowed range.
        self._rotor_speed_rad_s = self._optimal_speed(self.wind_profile[0].speed_m_s)
        self._yaw_heading_deg = 0.0
        self._pitch_deg = 2.0
        return self._observation(self.wind_profile[0])

    def step(
        self, action: int | BEMControlAction
    ) -> tuple[list[float], float, bool]:
        """Apply an action, solve BEM, accumulate energy, and return (state, reward, done).

        action is an index into self.actions, or a BEMControlAction that moves each
        control by at most one step of the action set. The second form is for baselines
        that act on several controls per turn, like the paper's PID (Appendix B).
        As in the paper, each action sets the rotor speed directly (no spin-up).
        """
        if isinstance(action, BEMControlAction):
            if not self.action_set.allows(action):
                raise ValueError(
                    f"{action} is not a move of at most one '{self.action_set.name}' "
                    "step per control"
                )
            control = action
        else:
            if not 0 <= action < self.action_size:
                raise ValueError(f"Action must be in [0, {self.action_size - 1}]")
            control = self.actions[action]
        wind = self.wind_profile[self._index]
        spec = self.spec
        aerodynamic = self._apply_if_allowed(control, wind)
        forbidden = aerodynamic is None
        if forbidden:
            # Revoke the action: keep the current controls and simulate the step with them.
            aerodynamic = self._aerodynamics(
                wind, self._rotor_speed_rad_s, self._yaw_heading_deg, self._pitch_deg
            )
        # Electrical output: 94 % generator efficiency, capped at rated power.
        self._last_power_w = min(aerodynamic.power_w * 0.94, spec.rated_power_w)
        self._episode_energy_j += self._last_power_w * spec.time_step_s
        self._last_power_coefficient = power_coefficient(
            spec, aerodynamic.power_w, wind.speed_m_s
        )
        reward = self._reward(forbidden)
        self._index += 1
        terminated = self._index >= len(self.wind_profile)
        next_wind = self.wind_profile[min(self._index, len(self.wind_profile) - 1)]
        return self._observation(next_wind), reward, terminated

    def _reward(self, forbidden: bool) -> float:
        # Score Cp/Cp_nom, penalize revoked actions, and pay a bonus for sustained efficiency.
        if forbidden:
            self._high_efficiency_streak = 0
            return self.FORBIDDEN_ACTION_REWARD
        efficiency = self._clip(
            self._last_power_coefficient / self._cp_nominal, 0.0, 1.0
        )
        if efficiency < self.SUSTAINED_EFFICIENCY_THRESHOLD:
            self._high_efficiency_streak = 0
            return efficiency
        self._high_efficiency_streak += 1
        if self._high_efficiency_streak < self.SUSTAINED_EFFICIENCY_STEPS:
            return efficiency
        # Pay the bonus once per completed run, then start counting the next run.
        self._high_efficiency_streak = 0
        return self.SUSTAINED_EFFICIENCY_REWARD

    def _apply_if_allowed(
        self, control: BEMControlAction, wind: WindCondition
    ) -> BEMResult | None:
        # Commit the action and return its BEM loads, or None if it would leave the set S.
        spec = self.spec
        rotor_speed = self._rotor_speed_rad_s + control.rotor_speed_delta_rad_s
        # Yaw heading is unbounded so it can follow continuous (unwrapped) wind
        # directions; only the misalignment is limited, by max_yaw_error_deg.
        yaw_heading = self._yaw_heading_deg + control.yaw_delta_deg
        pitch = self._pitch_deg + control.pitch_delta_deg
        tolerance = 1e-9
        # Actuator limits: the current state always satisfies them.
        if (
            self._excess(
                rotor_speed, spec.min_rotor_speed_rad_s, spec.max_rotor_speed_rad_s
            )
            > tolerance
            or self._excess(pitch, 0.0, spec.max_pitch_deg) > tolerance
        ):
            return None
        # Wind-dependent limits: wind can push the current state outside them, so an
        # action is forbidden only if it adds to a violation, never for one it inherits.
        tsr_bounds = self.TIP_SPEED_RATIO_BOUNDS
        yaw_limit = spec.max_yaw_error_deg
        if self._excess(
            self._tip_speed_ratio(rotor_speed, wind), *tsr_bounds
        ) > self._excess(
            self._tip_speed_ratio(self._rotor_speed_rad_s, wind), *tsr_bounds
        ) + tolerance:
            return None
        if self._excess(
            self._yaw_error(wind, yaw_heading), -yaw_limit, yaw_limit
        ) > self._excess(
            self._yaw_error(wind, self._yaw_heading_deg), -yaw_limit, yaw_limit
        ) + tolerance:
            return None
        aerodynamic = self._aerodynamics(wind, rotor_speed, yaw_heading, pitch)
        excess = self._angle_of_attack_excess(aerodynamic)
        if excess > tolerance:
            current = self._aerodynamics(
                wind, self._rotor_speed_rad_s, self._yaw_heading_deg, self._pitch_deg
            )
            if excess > self._angle_of_attack_excess(current) + tolerance:
                return None
        self._rotor_speed_rad_s = rotor_speed
        self._yaw_heading_deg = yaw_heading
        self._pitch_deg = pitch
        return aerodynamic

    def _aerodynamics(
        self,
        wind: WindCondition,
        rotor_speed_rad_s: float,
        yaw_heading_deg: float,
        pitch_deg: float,
    ) -> BEMResult:
        # Evaluate BEM loads for a candidate rotor speed, yaw, and pitch.
        return self.model.calculate(
            wind.speed_m_s,
            rotor_speed_rad_s,
            pitch_deg,
            self._yaw_error(wind, yaw_heading_deg),
        )

    def _angle_of_attack_excess(self, aerodynamic: BEMResult) -> float:
        # Measure how far the blade angles of attack fall outside the allowed band.
        lower, upper = self.ANGLE_OF_ATTACK_BOUNDS_DEG
        if not math.isfinite(aerodynamic.min_angle_of_attack_deg):
            return 0.0
        return max(
            self._excess(aerodynamic.min_angle_of_attack_deg, lower, upper),
            self._excess(aerodynamic.max_angle_of_attack_deg, lower, upper),
        )

    def _tip_speed_ratio(self, rotor_speed_rad_s: float, wind: WindCondition) -> float:
        # Tip-speed ratio of a rotor speed; undefined (treated as allowed) in calm air.
        if wind.speed_m_s <= 1e-6:
            return sum(self.TIP_SPEED_RATIO_BOUNDS) / 2.0
        return rotor_speed_rad_s * self.spec.rotor_radius_m / wind.speed_m_s

    def _yaw_error(self, wind: WindCondition, yaw_heading_deg: float) -> float:
        # Misalignment between the wind direction and a nacelle heading.
        return self._wrap_degrees(wind.direction_error_deg - yaw_heading_deg)

    @staticmethod
    def _excess(value: float, lower: float, upper: float) -> float:
        # Distance by which a value lies outside a closed interval (zero inside).
        return max(lower - value, value - upper, 0.0)

    def _observation(self, wind: WindCondition) -> list[float]:
        # Normalize wind, yaw, rotor speed, pitch, heading, and recent generation state.
        yaw_error = self._wrap_degrees(wind.direction_error_deg - self._yaw_heading_deg)
        return [
            wind.speed_m_s / self.spec.rated_wind_speed_m_s,
            math.sin(math.radians(yaw_error)),
            math.cos(math.radians(yaw_error)),
            self._rotor_speed_rad_s / self.spec.max_rotor_speed_rad_s,
            self._pitch_deg / self.spec.max_pitch_deg,
            self._wrap_degrees(self._yaw_heading_deg) / 180.0,
            # Formerly the rotor-speed setpoint; equal to rotor speed now that actions
            # set it directly. Kept so the network input size stays 9.
            self._rotor_speed_rad_s / self.spec.max_rotor_speed_rad_s,
            self._last_power_w / self.spec.rated_power_w,
            self._wrap_degrees(wind.direction_error_deg) / 180.0,
        ]

    def _optimal_speed(self, wind_speed_m_s: float) -> float:
        # Set the nominal rotor speed from a tip-speed-ratio operating point.
        return self._clip(
            self.spec.tip_speed_ratio * wind_speed_m_s / self.spec.rotor_radius_m,
            self.spec.min_rotor_speed_rad_s,
            self.spec.max_rotor_speed_rad_s,
        )

    @staticmethod
    def _clip(value: float, lower: float, upper: float) -> float:
        # Keep a continuous command within its actuator or operating bounds.
        return max(lower, min(upper, value))

    @staticmethod
    def _wrap_degrees(angle: float) -> float:
        # Normalize angular error to the conventional minus/plus 180-degree range.
        return (angle + 180.0) % 360.0 - 180.0


def annual_energy_mwh(energy_j: float, duration_seconds: float) -> float:
    # Extrapolate mean simulated power to annual hours while keeping the unit explicit.
    if energy_j < 0 or duration_seconds <= 0:
        raise ValueError("Energy must be non-negative and duration must be positive")
    mean_power_w = energy_j / duration_seconds
    return mean_power_w * 8760.0 / 1_000_000.0
