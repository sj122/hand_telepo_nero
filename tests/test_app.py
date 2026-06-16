import unittest

from nero_hand_tracking.app import HandTrackingApp
from nero_hand_tracking.teleop_mapper import MapperConfig, TeleopMapper
from nero_hand_tracking.nero_controller import MotionConfig, NeroController


class FakeCamera:
    def __init__(self, frames):
        self.frames = frames

    def get_frame(self):
        return self.frames.pop(0)


class FakeTracker:
    def __init__(self, detections):
        self.detections = detections

    def process(self, color_image, depth_image, intrinsics):
        return self.detections.pop(0)


class FakeRobot:
    def enable(self):
        return True

    def set_speed_percent(self, percent):
        self.speed = percent

    def get_tcp_pose(self):
        class Message:
            msg = [0.3, 0.0, 0.4, -1.5708, 0.0, -3.14159]

        return Message()

    def move_p(self, pose):
        self.pose = pose


class HandTrackingAppTests(unittest.TestCase):
    def test_open_hand_after_calibration_sends_motion(self):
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
        controller = NeroController(
            robot=FakeRobot(),
            motion_config=MotionConfig(speed_percent=10, command_interval=0.0, orientation_rpy=(-1.0, 0.0, 1.0)),
            pose_source="tcp",
        )
        camera = FakeCamera(
            [
                ("c1", "d1", {"fx": 1.0, "fy": 1.0, "cx": 0.0, "cy": 0.0}),
                ("c2", "d2", {"fx": 1.0, "fy": 1.0, "cx": 0.0, "cy": 0.0}),
                ("c3", "d3", {"fx": 1.0, "fy": 1.0, "cx": 0.0, "cy": 0.0}),
            ]
        )
        tracker = FakeTracker(
            [
                {"gesture": "FIST", "palm_center_3d": (0.0, 0.0, 0.0)},
                {"gesture": "FIST", "palm_center_3d": (0.0, 0.0, 0.0)},
                {"gesture": "OPEN_HAND", "palm_center_3d": (0.1, 0.0, 0.0)},
            ]
        )
        app = HandTrackingApp(camera=camera, tracker=tracker, mapper=mapper, controller=controller)

        app.step(now=0.0)
        app.step(now=3.1)
        sent = app.step(now=3.2)

        self.assertTrue(sent)

    def test_small_target_change_is_skipped(self):
        class GateController:
            def __init__(self):
                self.sent = []

            def capture_reference_xyz(self):
                return (0.0, 0.0, 0.0)

            def send_target_xyz(self, xyz, now):
                self.sent.append((xyz, now))
                return True

        class GateMapper:
            def __init__(self):
                self.targets = [(0.1, 0.1, 0.1), (0.1005, 0.1004, 0.1003)]

            def update(self, gesture, palm_point, arm_reference, now):
                target = self.targets.pop(0)
                return type("Result", (), {"target_xyz": target, "state": "TRACKING", "calibrated": True})()

        controller = GateController()
        app = HandTrackingApp(
            camera=None,
            tracker=None,
            mapper=GateMapper(),
            controller=controller,
            min_target_change=0.002,
        )

        first = app.process_detection({"gesture": "OPEN_HAND", "palm_center_3d": (0.0, 0.0, 0.0)}, now=0.0)
        second = app.process_detection({"gesture": "OPEN_HAND", "palm_center_3d": (0.0, 0.0, 0.0)}, now=1.0)

        self.assertTrue(first)
        self.assertFalse(second)


if __name__ == "__main__":
    unittest.main()
