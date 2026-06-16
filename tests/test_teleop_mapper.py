import math
import unittest

from nero_hand_tracking.teleop_mapper import MapperConfig, TeleopMapper, mm_deg_pose_to_m_rad


class TeleopMapperTests(unittest.TestCase):
    def test_mm_deg_pose_is_converted_to_meters_and_radians(self):
        pose = mm_deg_pose_to_m_rad((18.0, 38.0, 538.0, -91.0, 0.0, -91.0))

        self.assertEqual(pose[:3], (0.018, 0.038, 0.538))
        self.assertAlmostEqual(pose[3], math.radians(-91.0))
        self.assertAlmostEqual(pose[4], 0.0)
        self.assertAlmostEqual(pose[5], math.radians(-91.0))

    def test_fist_for_three_seconds_calibrates_origin(self):
        mapper = TeleopMapper(
            MapperConfig(
                scale_xyz=(1.0, 1.0, 1.0),
                deadband_xyz=(0.0, 0.0, 0.0),
                max_delta_xyz=(0.5, 0.5, 0.5),
                workspace_min_xyz=(-1.0, -1.0, -1.0),
                workspace_max_xyz=(1.0, 1.0, 1.0),
                alpha=1.0,
                calibration_hold_seconds=3.0,
                axis_order=("x", "y", "z"),
                axis_signs=(1.0, 1.0, 1.0),
            )
        )

        mapper.update(
            gesture="FIST",
            palm_point=(0.1, 0.2, 0.3),
            arm_reference=(0.4, 0.5, 0.6),
            now=0.0,
        )
        result = mapper.update(
            gesture="FIST",
            palm_point=(0.1, 0.2, 0.3),
            arm_reference=(0.4, 0.5, 0.6),
            now=3.1,
        )

        self.assertTrue(result.calibrated)
        self.assertEqual(result.state, "PAUSED")

    def test_open_hand_generates_target_with_axis_mapping(self):
        mapper = TeleopMapper(
            MapperConfig(
                scale_xyz=(1.0, 1.0, 1.0),
                deadband_xyz=(0.0, 0.0, 0.0),
                max_delta_xyz=(0.5, 0.5, 0.5),
                workspace_min_xyz=(-1.0, -1.0, -1.0),
                workspace_max_xyz=(1.0, 1.0, 1.0),
                alpha=1.0,
                calibration_hold_seconds=3.0,
                axis_order=("z", "x", "y"),
                axis_signs=(1.0, -1.0, 1.0),
            )
        )
        fixed_reference = (0.018, 0.038, 0.538)
        mapper.update("FIST", (0.0, 0.0, 0.0), fixed_reference, now=0.0)
        mapper.update("FIST", (0.0, 0.0, 0.0), fixed_reference, now=3.1)

        result = mapper.update(
            gesture="OPEN_HAND",
            palm_point=(0.02, 0.03, 0.04),
            arm_reference=fixed_reference,
            now=3.2,
        )

        self.assertEqual(result.state, "TRACKING")
        self.assertAlmostEqual(result.target_xyz[0], 0.058)
        self.assertAlmostEqual(result.target_xyz[1], 0.018)
        self.assertAlmostEqual(result.target_xyz[2], 0.568)

    def test_deadband_and_step_limit_are_applied(self):
        mapper = TeleopMapper(
            MapperConfig(
                scale_xyz=(1.0, 1.0, 1.0),
                deadband_xyz=(0.05, 0.05, 0.05),
                max_delta_xyz=(0.1, 0.1, 0.1),
                workspace_min_xyz=(-1.0, -1.0, -1.0),
                workspace_max_xyz=(1.0, 1.0, 1.0),
                alpha=1.0,
                calibration_hold_seconds=0.0,
                axis_order=("x", "y", "z"),
                axis_signs=(1.0, 1.0, 1.0),
            )
        )
        mapper.update("FIST", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), now=0.0)
        mapper.update("OPEN_HAND", (0.02, 0.2, 0.3), (0.0, 0.0, 0.0), now=0.1)
        result = mapper.update("OPEN_HAND", (0.02, 0.2, 0.3), (0.0, 0.0, 0.0), now=0.2)

        self.assertAlmostEqual(result.target_xyz[0], 0.0)
        self.assertAlmostEqual(result.target_xyz[1], 0.1)
        self.assertAlmostEqual(result.target_xyz[2], 0.1)


if __name__ == "__main__":
    unittest.main()
