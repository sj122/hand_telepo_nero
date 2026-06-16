import unittest

from nero_hand_tracking.nero_controller import MotionConfig, NeroController


class FakeRobot:
    def __init__(self, enable_sequence=None):
        self.enabled = 0
        self.moved = []
        self.speed = None
        self.enable_sequence = list(enable_sequence or [True])

    def enable(self):
        self.enabled += 1
        if self.enable_sequence:
            return self.enable_sequence.pop(0)
        return True

    def get_tcp_pose(self):
        class Message:
            msg = [0.3, 0.0, 0.4, -1.5708, 0.0, -3.14159]

        return Message()

    def move_p(self, pose):
        self.moved.append(pose)

    def set_speed_percent(self, percent):
        self.speed = percent


class NeroControllerTests(unittest.TestCase):
    def test_controller_waits_until_enable_succeeds(self):
        robot = FakeRobot(enable_sequence=[False, False, True])

        NeroController(
            robot=robot,
            motion_config=MotionConfig(speed_percent=10, command_interval=0.2, orientation_rpy=(-1.0, 0.0, 1.0)),
        )

        self.assertEqual(robot.enabled, 3)

    def test_capture_reference_xyz_reads_current_tcp_pose(self):
        controller = NeroController(
            robot=FakeRobot(),
            motion_config=MotionConfig(speed_percent=10, command_interval=0.2, orientation_rpy=(-1.0, 0.0, 1.0)),
            pose_source="tcp",
        )

        xyz = controller.capture_reference_xyz()

        self.assertEqual(xyz, (0.3, 0.0, 0.4))

    def test_send_target_is_rate_limited(self):
        robot = FakeRobot()
        controller = NeroController(
            robot=robot,
            motion_config=MotionConfig(speed_percent=10, command_interval=0.2, orientation_rpy=(-1.0, 0.0, 1.0)),
            pose_source="tcp",
        )

        sent = controller.send_target_xyz((0.4, 0.1, 0.5), now=0.0)
        blocked = controller.send_target_xyz((0.5, 0.2, 0.6), now=0.1)
        resent = controller.send_target_xyz((0.5, 0.2, 0.6), now=0.3)

        self.assertTrue(sent)
        self.assertFalse(blocked)
        self.assertTrue(resent)
        self.assertEqual(len(robot.moved), 2)

    def test_send_target_uses_locked_orientation(self):
        robot = FakeRobot()
        controller = NeroController(
            robot=robot,
            motion_config=MotionConfig(
                speed_percent=10,
                command_interval=0.0,
                orientation_rpy=(-1.5882496, 0.0, -1.5882496),
            ),
            pose_source="tcp",
        )

        controller.send_target_xyz((0.018, 0.038, 0.538), now=0.0)

        self.assertEqual(robot.moved[0][:3], [0.018, 0.038, 0.538])
        self.assertEqual(robot.moved[0][3:], [-1.5882496, 0.0, -1.5882496])

    def test_capture_reference_xyz_can_read_flange_pose(self):
        class FlangeRobot(FakeRobot):
            def get_flange_pose(self):
                class Message:
                    msg = [-0.4, 0.1, 0.3, -1.5708, 0.0, -3.14159]

                return Message()

        controller = NeroController(
            robot=FlangeRobot(),
            motion_config=MotionConfig(speed_percent=10, command_interval=0.2, orientation_rpy=(-1.0, 0.0, 1.0)),
            pose_source="flange",
        )

        xyz = controller.capture_reference_xyz()

        self.assertEqual(xyz, (-0.4, 0.1, 0.3))


if __name__ == "__main__":
    unittest.main()
