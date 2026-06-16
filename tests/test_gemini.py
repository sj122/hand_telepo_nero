import importlib
import sys
import types
import unittest

import numpy as np


def load_gemini_module():
    sys.modules.pop("gemini", None)

    fake_cv2 = types.SimpleNamespace(
        COLOR_BGR2RGB=0,
        FONT_HERSHEY_SIMPLEX=0,
        cvtColor=lambda image, code: image,
        putText=lambda *args, **kwargs: None,
        imshow=lambda *args, **kwargs: None,
        waitKey=lambda *args, **kwargs: -1,
        destroyAllWindows=lambda: None,
    )
    fake_mp = types.SimpleNamespace(
        solutions=types.SimpleNamespace(
            hands=types.SimpleNamespace(
                Hands=lambda **kwargs: None,
                HAND_CONNECTIONS=None,
            ),
            drawing_utils=types.SimpleNamespace(
                draw_landmarks=lambda *args, **kwargs: None,
            ),
        )
    )
    fake_rs = types.SimpleNamespace(
        rs2_deproject_pixel_to_point=lambda intrinsics, pixel, depth: [0.0, 0.0, depth],
    )
    fake_pyagxarm = types.SimpleNamespace(
        create_agx_arm_config=lambda **kwargs: kwargs,
        ArmModel=types.SimpleNamespace(NERO="nero"),
        NeroFW=types.SimpleNamespace(V111="v111"),
        AgxArmFactory=types.SimpleNamespace(create_arm=lambda cfg: None),
    )

    sys.modules["cv2"] = fake_cv2
    sys.modules["mediapipe"] = fake_mp
    sys.modules["pyrealsense2"] = fake_rs
    sys.modules["pyAgxArm"] = fake_pyagxarm
    return importlib.import_module("gemini")


class FakeRobot:
    def __init__(self):
        self.moved = []

    def move_p(self, pose):
        self.moved.append(pose)


class FakeGripper:
    def __init__(self):
        self.commands = []

    def move_gripper_m(self, value, force):
        self.commands.append((value, force))


class GeminiTests(unittest.TestCase):
    def test_smooth_rotation_ignores_zero_norm_quaternion(self):
        gemini = load_gemini_module()
        recognizer = gemini.GestureRecognizer.__new__(gemini.GestureRecognizer)
        recognizer.smoothing_factor = 0.3
        recognizer.smoothed_rotation = gemini.Quaternion(0.0, 0.0, 0.0, 1.0)
        recognizer.last_valid_orientation = gemini.Quaternion(0.0, 0.0, 0.0, 1.0)

        result = recognizer.smooth_rotation(gemini.Quaternion(0.0, 0.0, 0.0, 0.0))

        self.assertAlmostEqual(result.x, 0.0)
        self.assertAlmostEqual(result.y, 0.0)
        self.assertAlmostEqual(result.z, 0.0)
        self.assertAlmostEqual(result.w, 1.0)

    def test_publish_target_pose_sends_real_move_p_command(self):
        gemini = load_gemini_module()
        recognizer = gemini.GestureRecognizer.__new__(gemini.GestureRecognizer)
        recognizer.armEndPos = gemini.Pose()
        recognizer.armEndPos.position = np.array([0.3, 0.0, 0.4])
        recognizer.armEndPos.orientation = gemini.Quaternion(0.0, 0.0, 0.0, 1.0)
        recognizer.base_frame_rotation = None
        recognizer.robot = FakeRobot()
        recognizer.end_effector = FakeGripper()
        recognizer.gripper_cmd = 0.0
        recognizer.command_interval = 0.0
        recognizer.gripper_command_interval = 0.0
        recognizer.last_motion_command_time = None
        recognizer.last_gripper_command_time = None
        recognizer.last_gripper_target = None
        recognizer.gripper_force = 1.0
        recognizer.gripper_max_width = 0.07
        recognizer.last_valid_orientation = gemini.Quaternion(0.0, 0.0, 0.0, 1.0)

        recognizer.publish_target_pose(
            0.1,
            -0.1,
            0.05,
            gemini.Quaternion(0.0, 0.0, 0.0, 1.0),
        )

        self.assertEqual(len(recognizer.robot.moved), 1)
        self.assertEqual(recognizer.robot.moved[0][:3], [0.4, -0.1, 0.45])
        self.assertEqual(len(recognizer.robot.moved[0]), 6)
        self.assertEqual(recognizer.end_effector.commands, [(0.0, 1.0)])

    def test_publish_target_pose_sends_agx_gripper_width(self):
        gemini = load_gemini_module()
        recognizer = gemini.GestureRecognizer.__new__(gemini.GestureRecognizer)
        recognizer.armEndPos = gemini.Pose()
        recognizer.armEndPos.position = np.array([0.3, 0.0, 0.4])
        recognizer.armEndPos.orientation = gemini.Quaternion(0.0, 0.0, 0.0, 1.0)
        recognizer.base_frame_rotation = None
        recognizer.robot = FakeRobot()
        recognizer.end_effector = FakeGripper()
        recognizer.gripper_cmd = 0.07
        recognizer.command_interval = 0.0
        recognizer.gripper_command_interval = 0.0
        recognizer.last_motion_command_time = None
        recognizer.last_gripper_command_time = None
        recognizer.last_gripper_target = None
        recognizer.gripper_force = 1.2
        recognizer.gripper_max_width = 0.07
        recognizer.last_valid_orientation = gemini.Quaternion(0.0, 0.0, 0.0, 1.0)

        recognizer.publish_target_pose(
            0.0,
            0.0,
            0.0,
            gemini.Quaternion(0.0, 0.0, 0.0, 1.0),
        )

        self.assertEqual(recognizer.end_effector.commands, [(0.07, 1.2)])


if __name__ == "__main__":
    unittest.main()
