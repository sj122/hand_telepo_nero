import unittest

from nero_hand_tracking.runner_config import (
    build_original_mapper_config,
    build_stable_mapper_config,
)


class RunnerConfigTests(unittest.TestCase):
    def test_original_runner_maps_left_right_to_x_and_forward_back_to_y(self):
        config = build_original_mapper_config()

        self.assertEqual(config.axis_order, ("x", "z", "y"))
        self.assertEqual(config.axis_signs, (1.0, 1.0, -1.0))
        self.assertEqual(config.scale_xyz, (1.0, 0.0, 1.0))

    def test_stable_runner_maps_left_right_to_x_and_forward_back_to_y(self):
        config = build_stable_mapper_config()

        self.assertEqual(config.axis_order, ("x", "z", "y"))
        self.assertEqual(config.axis_signs, (1.0, 1.0, -1.0))
        self.assertEqual(config.scale_xyz, (5.0, 0.0, 1.0))

    def test_stable_runner_uses_larger_xy_scale_and_limits(self):
        config = build_stable_mapper_config()

        self.assertEqual(config.scale_xyz, (5.0, 0.0, 1.0))
        self.assertEqual(config.max_delta_xyz, (0.20, 0.20, 0.06))


if __name__ == "__main__":
    unittest.main()
