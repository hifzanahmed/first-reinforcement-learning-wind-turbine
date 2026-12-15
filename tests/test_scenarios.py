import csv
import random
import tempfile
import unittest
from datetime import date
from pathlib import Path

from turbine_rl.bem import BEMWindEnvironment, WindCondition
from turbine_rl.benchmarks import NominalOptimumPolicy, UncontrolledPolicy
from turbine_rl.scenarios import (
    SteadyWindEnvironment,
    ccf,
    load_real_wind,
    make_evaluation_environments,
    narrow_wind,
    wide_wind,
)


class SteadyWindEnvironmentTests(unittest.TestCase):
    def test_episodes_last_at_most_150_steps_and_end_early_on_a_win(self) -> None:
        # Random play runs the full 150 steps; the optimum policy wins and stops sooner.
        environment = SteadyWindEnvironment(seed=1)
        rng = random.Random(2)
        winner = NominalOptimumPolicy(environment)
        lengths = []
        last_rewards = []
        for episode in range(6):
            state = environment.reset()
            done = False
            steps = 0
            while not done:
                action = (
                    rng.randrange(environment.action_size)
                    if episode % 2
                    else winner.select_action(state)
                )
                state, reward, done = environment.step(action)
                steps += 1
            lengths.append(steps)
            last_rewards.append(reward)

        self.assertTrue(all(1 <= length <= 150 for length in lengths))
        self.assertTrue(
            any(
                length < 150 and reward == 5.0
                for length, reward in zip(lengths, last_rewards)
            )
        )

    def test_each_episode_draws_one_steady_wind_in_the_training_ranges(self) -> None:
        # Speed ~ U(4, 13) m/s and direction ~ U(-30, 30) deg, constant within an episode.
        environment = SteadyWindEnvironment(seed=3)
        winds = []
        for _ in range(200):
            environment.reset()
            self.assertEqual(len(set(environment.wind_profile)), 1)
            self.assertEqual(len(environment.wind_profile), 150)
            winds.append(environment.wind_profile[0])

        speeds = [wind.speed_m_s for wind in winds]
        directions = [wind.direction_error_deg for wind in winds]
        self.assertTrue(all(4.0 <= speed <= 13.0 for speed in speeds))
        self.assertTrue(all(-30.0 <= direction <= 30.0 for direction in directions))
        # The draws spread over the ranges rather than repeating one wind.
        self.assertLess(min(speeds), 5.0)
        self.assertGreater(max(speeds), 12.0)
        self.assertLess(min(directions), -25.0)
        self.assertGreater(max(directions), 25.0)


class EvaluationWindTests(unittest.TestCase):
    def assert_spans(
        self, values: list[float], lower: float, upper: float
    ) -> None:
        # Values stay within [lower, upper] and reach close to both ends.
        self.assertGreaterEqual(min(values), lower - 1e-9)
        self.assertLessEqual(max(values), upper + 1e-9)
        self.assertLess(min(values), lower + 0.01 * (upper - lower))
        self.assertGreater(max(values), upper - 0.01 * (upper - lower))

    def test_narrow_wind_ranges(self) -> None:
        # Narrow: 7-13 m/s and +/-10 deg over one sinusoidal period.
        wind = narrow_wind(1000, seed=4)
        self.assert_spans([item.speed_m_s for item in wind], 7.0, 13.0)
        self.assert_spans([item.direction_error_deg for item in wind], -10.0, 10.0)

    def test_wide_wind_ranges(self) -> None:
        # Wide: 1-13 m/s and +/-30 deg over one sinusoidal period.
        wind = wide_wind(1000, seed=4)
        self.assert_spans([item.speed_m_s for item in wind], 1.0, 13.0)
        self.assert_spans([item.direction_error_deg for item in wind], -30.0, 30.0)

    def test_sinusoidal_winds_start_at_a_random_phase(self) -> None:
        # Different seeds start the same wave at different points.
        self.assertNotEqual(narrow_wind(100, seed=1)[0], narrow_wind(100, seed=2)[0])
        self.assertEqual(narrow_wind(100, seed=1), narrow_wind(100, seed=1))

    def test_real_wind_is_windowed_unwrapped_and_rate_limited(self) -> None:
        # Rows outside the date window are dropped, 350 -> 10 deg is a 20 deg turn,
        # and each step changes by at most 1 m/s and 5 deg.
        rows = [
            ("4/9/2025", 30.0, 0.0),
            ("4/10/2025", 5.0, 350.0),
            ("4/10/2025", 8.0, 10.0),
            ("4/10/2025", 8.0, 10.0),
            ("4/11/2025", 8.0, 10.0),
            ("4/11/2025", 8.0, 10.0),
            ("4/12/2025", 0.0, 180.0),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m2.csv"
            with path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(
                    [
                        "DATE (MM/DD/YYYY)",
                        "MST",
                        "Avg Wind Speed @ 80m [m/s]",
                        "Avg Wind Direction @ 80m [deg]",
                    ]
                )
                writer.writerows((day, "00:00", speed, way) for day, speed, way in rows)
            wind = load_real_wind(path, start_date=date(2025, 4, 10), days=2)

        self.assertEqual(
            [item.speed_m_s for item in wind], [5.0, 6.0, 7.0, 8.0, 8.0]
        )
        self.assertEqual(
            [item.direction_error_deg for item in wind], [0.0, 5.0, 10.0, 15.0, 20.0]
        )


class ControlCapacityFactorTests(unittest.TestCase):
    def test_uncontrolled_ccf_is_a_percentage_on_all_three_environments(self) -> None:
        # Holding the initial controls yields a CCF within [0, 100] everywhere.
        environments = make_evaluation_environments(sinusoidal_steps=400, real_days=1)
        self.assertEqual(list(environments), ["narrow", "wide", "real"])
        for name, environment in environments.items():
            with self.subTest(environment=name):
                value = ccf(environment, UncontrolledPolicy(environment))
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 100.0)

    def test_nominal_optimum_policy_ccf_is_near_100_on_steady_wind(self) -> None:
        # Steering to Cp_nom's TSR and pitch with zero yaw error approaches 100 %.
        # The rotor starts at its minimum speed, and the ~70-step spin-up is averaged
        # in, so the episode is long enough for it to matter little.
        environment = BEMWindEnvironment(
            wind_profile=[WindCondition(8.0, 10.0)] * 3000
        )
        value = ccf(environment, NominalOptimumPolicy(environment))

        self.assertGreaterEqual(value, 98.0)
        self.assertLessEqual(value, 100.0)


if __name__ == "__main__":
    # Allow running this test module directly as well as through discovery.
    unittest.main()
