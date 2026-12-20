import csv
import math
import random
import tempfile
import unittest
from pathlib import Path

from turbine_rl.bem import (
    ACTION_SETS,
    BEMControlAction,
    BEMWindEnvironment,
    TurbineSpec,
    WindCondition,
    power_coefficient,
)
from turbine_rl.environment import ControlAction, CsvWindEnvironment


class CsvWindEnvironmentTests(unittest.TestCase):
    def make_environment(self, rows: list[dict[str, float]]) -> CsvWindEnvironment:
        # Write a temporary canonical CSV fixture for environment behavior tests.
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        csv_path = Path(temporary_directory.name) / "wind.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=CsvWindEnvironment.REQUIRED_COLUMNS,
            )
            writer.writeheader()
            writer.writerows(rows)
        return CsvWindEnvironment(csv_path)

    @staticmethod
    def action_index(yaw_delta: float, pitch_delta: float, torque_delta: float) -> int:
        # Resolve a named control combination to the agent's discrete action ID.
        return CsvWindEnvironment.CONTROL_ACTIONS.index(
            ControlAction(yaw_delta, pitch_delta, torque_delta)
        )

    def test_action_space_and_observation_include_control_state(self) -> None:
        # Confirm multi-actuator controls update the emitted state dimensions.
        environment = self.make_environment(
            [
                {
                    "wind_speed": 12.0,
                    "yaw_error": 0.0,
                    "rotor_speed": 1.4,
                    "blade_pitch": 2.0,
                    "rotor_yaw": 180.0,
                }
            ]
        )

        observation = environment.reset()
        action = self.action_index(2.0, 1.0, 0.1)
        next_observation, _, done = environment.step(action)

        self.assertEqual(environment.action_size, 27)
        self.assertEqual(environment.observation_size, 8)
        self.assertEqual(len(observation), 8)
        self.assertTrue(done)
        self.assertAlmostEqual(next_observation[1], -2.0 / 30.0)
        self.assertAlmostEqual(next_observation[2], 1.34 / 2.0)
        self.assertAlmostEqual(next_observation[3], 3.0 / 25.0)
        self.assertAlmostEqual(next_observation[7], 0.6)

    def test_controls_are_bounded_and_overspeed_is_penalized(self) -> None:
        # Confirm repeated actions respect limits and the reward penalizes overspeed.
        row = {
            "wind_speed": 12.0,
            "yaw_error": 0.0,
            "rotor_speed": 2.5,
            "blade_pitch": 24.0,
            "rotor_yaw": 180.0,
        }
        environment = self.make_environment([row] * 20)
        action = self.action_index(2.0, 1.0, 0.1)

        for _ in range(20):
            observation, reward, done = environment.step(action)

        self.assertTrue(done)
        self.assertAlmostEqual(observation[2], 2.24 / 2.0)
        self.assertEqual(observation[3], 1.0)
        self.assertEqual(observation[6], 1.0)
        self.assertEqual(observation[7], 1.0)
        self.assertAlmostEqual(reward, math.cos(math.radians(30.0)) ** 3 - 0.072)

        overspeed_environment = self.make_environment([row])
        _, baseline_reward, _ = overspeed_environment.step(
            self.action_index(0.0, 0.0, 0.0)
        )
        self.assertAlmostEqual(baseline_reward, 0.1875)

    def test_out_of_range_action_is_rejected(self) -> None:
        # Reject action IDs that are not part of the discrete action table.
        environment = self.make_environment(
            [
                {
                    "wind_speed": 12.0,
                    "yaw_error": 0.0,
                    "rotor_speed": 1.0,
                    "blade_pitch": 0.0,
                    "rotor_yaw": 0.0,
                }
            ]
        )

        with self.assertRaises(ValueError):
            environment.step(environment.action_size)

    def test_csv_rejects_non_finite_sensor_values(self) -> None:
        # Fail fast when a sensor row contains NaN rather than silently training on it.
        with self.assertRaisesRegex(ValueError, "finite"):
            self.make_environment(
                [
                    {
                        "wind_speed": math.nan,
                        "yaw_error": 0.0,
                        "rotor_speed": 1.0,
                        "blade_pitch": 0.0,
                        "rotor_yaw": 0.0,
                    }
                ]
            )

    def test_csv_supports_contiguous_time_slices(self) -> None:
        # Verify start/end indices create non-overlapping chronological segments.
        rows = [
            {
                "wind_speed": float(index + 1),
                "yaw_error": 0.0,
                "rotor_speed": 1.0,
                "blade_pitch": 0.0,
                "rotor_yaw": 0.0,
            }
            for index in range(4)
        ]
        whole = self.make_environment(rows)
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "wind.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=CsvWindEnvironment.REQUIRED_COLUMNS,
                )
                writer.writeheader()
                writer.writerows(rows)
            training = CsvWindEnvironment(csv_path, end_index=2)
            validation = CsvWindEnvironment(csv_path, start_index=2)

        self.assertEqual(len(whole.samples), 4)
        self.assertEqual([item.wind_speed for item in training.samples], [1.0, 2.0])
        self.assertEqual([item.wind_speed for item in validation.samples], [3.0, 4.0])


class BEMRewardTests(unittest.TestCase):
    """Reward of Soler et al. (2024), Sec. 2.2.3, on the BEM environment.

    These tests use the 27 joint actions, whose 0.1 rad/s and 5 deg steps the expected
    values were worked out for; the action sets themselves are tested separately.
    """

    @staticmethod
    def action(rotor_delta: float, yaw_delta: float, pitch_delta: float) -> int:
        # Resolve a named control combination to its joint27 action ID.
        return ACTION_SETS["joint27"].actions.index(
            BEMControlAction(rotor_delta, yaw_delta, pitch_delta)
        )

    @staticmethod
    def steady_environment(
        wind_speed: float, steps: int, spec: TurbineSpec = TurbineSpec()
    ) -> BEMWindEnvironment:
        # Build an environment with constant, aligned wind and the 27 joint actions.
        return BEMWindEnvironment(
            wind_profile=[WindCondition(wind_speed, 0.0)] * steps,
            spec=spec,
            action_set="joint27",
        )

    def test_normal_step_reward_is_cp_over_nominal_cp(self) -> None:
        # An allowed action is scored by aerodynamic Cp before generator losses.
        environment = self.steady_environment(8.0, 5)
        environment.reset()
        spec = environment.spec
        # The rotor starts at TSR 7 and the action raises it by 0.1 rad/s at once.
        aerodynamic = environment.model.calculate(
            8.0, 7.0 * 8.0 / spec.rotor_radius_m + 0.1, 3.0, 0.0
        )
        expected = (
            power_coefficient(spec, aerodynamic.power_w, 8.0)
            / environment.nominal_power_coefficient
        )

        observation, reward, _ = environment.step(self.action(0.1, 0.0, 1.0))

        self.assertAlmostEqual(observation[4], 3.0 / spec.max_pitch_deg)
        self.assertAlmostEqual(reward, expected)
        self.assertGreater(reward, 0.0)
        self.assertLess(reward, 1.0)
        self.assertGreater(environment.episode_energy_j, 0.0)

    def test_forbidden_rotor_speed_is_revoked_and_penalized(self) -> None:
        # Raising rotor speed past 25 rpm costs -2 and changes no control.
        environment = self.steady_environment(8.0, 12)
        environment.reset()
        spec = environment.spec
        start = 7.0 * 8.0 / spec.rotor_radius_m
        allowed = int((spec.max_rotor_speed_rad_s - start) / 0.1 + 1e-9)
        self.assertEqual(allowed, 7)  # 1.87 -> 2.57 rad/s; 2.67 exceeds 2.62 (25 rpm).
        increase = self.action(0.1, 0.0, 0.0)
        for _ in range(allowed):
            previous, reward, _ = environment.step(increase)
            self.assertNotEqual(reward, BEMWindEnvironment.FORBIDDEN_ACTION_REWARD)
        energy_before = environment.episode_energy_j

        observation, reward, done = environment.step(increase)

        self.assertEqual(reward, -2.0)
        self.assertFalse(done)
        # Controlled state (rotor speed, pitch, yaw heading) is unchanged.
        self.assertEqual(observation[3:7], previous[3:7])
        # The time step still runs with the previous controls, so energy keeps accruing.
        self.assertGreater(environment.episode_energy_j, energy_before)

    def test_forbidden_tip_speed_ratio_is_revoked_and_penalized(self) -> None:
        # Raising rotor speed above TSR 12 is forbidden even though it is a legal speed.
        environment = self.steady_environment(4.0, 10)
        observation = environment.reset()
        increase = self.action(0.1, 0.0, 0.0)
        rewards = []
        for _ in range(7):
            previous = observation
            observation, reward, _ = environment.step(increase)
            rewards.append(reward)

        # At 4 m/s the rotor starts at TSR 7 (0.93 rad/s); six steps reach TSR 11.5,
        # and the seventh would reach 12.25.
        self.assertTrue(all(reward != -2.0 for reward in rewards[:6]))
        self.assertEqual(rewards[6], -2.0)
        self.assertEqual(observation[3:7], previous[3:7])
        self.assertAlmostEqual(
            observation[3] * environment.spec.max_rotor_speed_rad_s
            * environment.spec.rotor_radius_m / 4.0,
            11.5,
        )

    def test_rotor_starts_at_working_speed_inside_6_to_25_rpm(self) -> None:
        # TSR 7 in the first wind, clipped into the paper's 6-25 rpm range.
        rpm = 60.0 / (2.0 * math.pi)
        for wind_speed, expected_rpm in ((8.0, 7.0 * 8.0 / 30.0 * rpm), (2.0, 6.0), (13.0, 25.0)):
            with self.subTest(wind_speed=wind_speed):
                environment = self.steady_environment(wind_speed, 3)
                observation = environment.reset()
                spec = environment.spec
                self.assertAlmostEqual(
                    observation[3] * spec.max_rotor_speed_rad_s * rpm, expected_rpm
                )

    def test_rotor_speed_changes_immediately_and_holds(self) -> None:
        # One action moves rotor speed by 0.1 rad/s at once; holding keeps it fixed.
        environment = self.steady_environment(8.0, 6)
        observation = environment.reset()
        maximum = environment.spec.max_rotor_speed_rad_s
        start = observation[3] * maximum

        observation, _, _ = environment.step(self.action(0.1, 0.0, 0.0))
        self.assertAlmostEqual(observation[3] * maximum, start + 0.1)
        for _ in range(4):
            observation, _, _ = environment.step(self.action(0.0, 0.0, 0.0))
        self.assertAlmostEqual(observation[3] * maximum, start + 0.1)

    def test_bonus_after_twenty_consecutive_high_efficiency_steps(self) -> None:
        # Holding Cp/Cp_nom >= 97.5 % for 20 steps in a row pays +5 once, then restarts.
        spec = TurbineSpec(min_rotor_speed_rad_s=2.0)  # Rotor starts at TSR 7.5 in 8 m/s.
        environment = self.steady_environment(8.0, 40, spec)
        environment.reset()
        pitch_down = self.action(0.0, 0.0, -1.0)
        hold = self.action(0.0, 0.0, 0.0)

        _, first, _ = environment.step(pitch_down)  # Pitch 1 deg: below threshold.
        rewards = [environment.step(pitch_down)[1]]  # Pitch 0 deg: streak step 1.
        rewards.extend(environment.step(hold)[1] for _ in range(20))

        self.assertLess(first, 0.975)
        for reward in rewards[:19]:
            self.assertGreaterEqual(reward, 0.975)
            self.assertLessEqual(reward, 1.0)
        self.assertEqual(rewards[19], 5.0)
        self.assertGreaterEqual(rewards[20], 0.975)
        self.assertLessEqual(rewards[20], 1.0)

    def test_rewards_are_penalty_bonus_or_normalized_cp(self) -> None:
        # Random play on turbulent wind yields only -2, +5, or a value in [0, 1].
        environment = BEMWindEnvironment(episode_steps=300, wind_seed=11)
        rng = random.Random(3)
        environment.reset()
        rewards = []
        done = False
        while not done:
            _, reward, done = environment.step(rng.randrange(environment.action_size))
            rewards.append(reward)

        normal = [reward for reward in rewards if reward not in (-2.0, 5.0)]
        self.assertGreater(len(normal), 0)
        for reward in normal:
            self.assertGreaterEqual(reward, 0.0)
            self.assertLessEqual(reward, 1.0)


if __name__ == "__main__":
    # Allow running this test module directly as well as through discovery.
    unittest.main()
