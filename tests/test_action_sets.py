import math
import unittest

import torch

from turbine_rl.agent import DoubleDQNAgent
from turbine_rl.bem import (
    ACTION_SETS,
    HOLD,
    BEMControlAction,
    BEMWindEnvironment,
    WindCondition,
)
from turbine_rl.benchmarks import NominalOptimumPolicy, PIDController, UncontrolledPolicy
from turbine_rl.config import CONFIG
from turbine_rl.ddqn_workflow import _parse_args
from turbine_rl.scenarios import SteadyWindEnvironment, ccf, make_evaluation_environments

ONE_RPM = 2.0 * math.pi / 60.0


def environment(action_set: str, steps: int = 20) -> BEMWindEnvironment:
    # Constant 8 m/s wind, 10 degrees off the turbine's heading.
    return BEMWindEnvironment(
        wind_profile=[WindCondition(8.0, 10.0)] * steps, action_set=action_set
    )


class ActionSetTests(unittest.TestCase):
    """Fix 4: the paper's 7 single actions, with the 27 joint actions kept."""

    def test_paper_set_is_the_default_with_the_paper_actions_in_order(self) -> None:
        # a1-a7: yaw +1, yaw -1, pitch +1, pitch -1, rotor +1 rpm, rotor -1 rpm, none.
        self.assertEqual(CONFIG.action_set, "paper7")
        self.assertEqual(_parse_args([]).actions, "paper7")
        self.assertEqual(BEMWindEnvironment(wind_profile=[WindCondition(8.0, 0.0)]).action_size, 7)
        self.assertEqual(
            ACTION_SETS["paper7"].actions,
            (
                BEMControlAction(0.0, 1.0, 0.0),
                BEMControlAction(0.0, -1.0, 0.0),
                BEMControlAction(0.0, 0.0, 1.0),
                BEMControlAction(0.0, 0.0, -1.0),
                BEMControlAction(ONE_RPM, 0.0, 0.0),
                BEMControlAction(-ONE_RPM, 0.0, 0.0),
                HOLD,
            ),
        )

    def test_joint_set_keeps_the_previous_27_actions(self) -> None:
        # Every combination of rotor +/-0.1 rad/s, yaw +/-5 deg, pitch +/-1 deg.
        actions = ACTION_SETS["joint27"].actions
        self.assertEqual(len(actions), 27)
        self.assertEqual(len(set(actions)), 27)
        self.assertEqual(actions[13], HOLD)
        self.assertIn(BEMControlAction(0.1, -5.0, 1.0), actions)
        self.assertEqual(_parse_args(["--actions", "joint27"]).actions, "joint27")

    def test_each_paper_action_moves_exactly_its_control(self) -> None:
        # One step of a7..a1 changes only the named control, by exactly one unit.
        for index, control in enumerate(ACTION_SETS["paper7"].actions):
            with self.subTest(action=index):
                env = environment("paper7")
                env.reset()
                before = (env._rotor_speed_rad_s, env._yaw_heading_deg, env._pitch_deg)
                env.step(index)
                after = (env._rotor_speed_rad_s, env._yaw_heading_deg, env._pitch_deg)
                for change, expected in zip(
                    (b - a for a, b in zip(before, after)),
                    (control.rotor_speed_delta_rad_s, control.yaw_delta_deg, control.pitch_delta_deg),
                ):
                    self.assertAlmostEqual(change, expected)

    def test_combined_moves_are_limited_to_one_step_per_control(self) -> None:
        # Baselines may move all three controls in one turn, by one step each at most.
        env = environment("paper7")
        env.reset()
        env.step(BEMControlAction(ONE_RPM, 1.0, -1.0))
        with self.assertRaisesRegex(ValueError, "at most one 'paper7' step"):
            env.step(BEMControlAction(0.0, 5.0, 0.0))
        with self.assertRaises(ValueError):
            env.step(7)

    def test_agent_and_baselines_run_with_either_set(self) -> None:
        # Network output, PID, the optimum policy, and holding all work with both sets.
        for name, size in (("paper7", 7), ("joint27", 27)):
            with self.subTest(action_set=name):
                env = environment(name, steps=60)
                agent = DoubleDQNAgent(env.observation_size, env.action_size)
                outputs = agent.online_network(torch.zeros(1, env.observation_size))
                self.assertEqual(outputs.shape[1], size)
                for policy in (agent, PIDController(env), NominalOptimumPolicy(env), UncontrolledPolicy(env)):
                    self.assertTrue(0.0 <= ccf(env, policy) <= 100.0)
                self.assertEqual(SteadyWindEnvironment(action_set=name).action_size, size)

    def test_optimum_policy_still_reaches_cp_nom_with_paper_steps(self) -> None:
        # With 1-degree and 1-rpm steps the optimum is still reached within one episode.
        env = environment("paper7", steps=150)
        self.assertGreaterEqual(ccf(env, NominalOptimumPolicy(env)), 97.0)

    def test_real_wind_direction_limit_follows_the_yaw_step(self) -> None:
        # Paper: the wind changes at most as fast as one action can follow.
        for name, limit in (("paper7", 1.0), ("joint27", 5.0)):
            with self.subTest(action_set=name):
                real = make_evaluation_environments(
                    sinusoidal_steps=10, real_days=1, action_set=name
                )["real"]
                changes = [
                    abs(b.direction_error_deg - a.direction_error_deg)
                    for a, b in zip(real.wind_profile, real.wind_profile[1:])
                ]
                self.assertLessEqual(max(changes), limit + 1e-9)
                self.assertGreater(max(changes), limit - 1e-9)
                self.assertEqual(real.action_size, 7 if name == "paper7" else 27)

    def test_unknown_action_set_is_rejected(self) -> None:
        # A misspelt set name fails clearly instead of silently using a default.
        with self.assertRaisesRegex(ValueError, "Unknown action set"):
            environment("seven")


if __name__ == "__main__":
    unittest.main()
