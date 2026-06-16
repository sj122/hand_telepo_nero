from dataclasses import dataclass
import time
from typing import Optional, Tuple

from nero_hand_tracking.gripper_interface import GripperInterface, NullGripper
from nero_hand_tracking.types import Vector3


@dataclass(frozen=True)
class MotionConfig:
    speed_percent: int
    command_interval: float
    orientation_rpy: Tuple[float, float, float]


class NeroController:
    def __init__(
        self,
        robot,
        motion_config: MotionConfig,
        gripper: Optional[GripperInterface] = None,
        pose_source: str = "flange",
        enable_timeout: float = 5.0,
        enable_poll_interval: float = 0.05,
    ) -> None:
        self.robot = robot
        self.motion_config = motion_config
        self.gripper = gripper or NullGripper()
        self.pose_source = pose_source
        self.enable_timeout = enable_timeout
        self.enable_poll_interval = enable_poll_interval
        self.last_command_time: Optional[float] = None
        self._wait_until_enabled()
        self.robot.set_speed_percent(self.motion_config.speed_percent)

    def _wait_until_enabled(self) -> None:
        start_time = time.monotonic()
        while True:
            if self.robot.enable():
                return
            if time.monotonic() - start_time >= self.enable_timeout:
                raise RuntimeError("Failed to enable Nero arm within timeout")
            time.sleep(self.enable_poll_interval)

    def capture_reference_xyz(self) -> Vector3:
        if self.pose_source == "tcp":
            pose = self.robot.get_tcp_pose()
        elif self.pose_source == "flange":
            pose = self.robot.get_flange_pose()
        else:
            raise ValueError(f"Unsupported pose_source: {self.pose_source}")
        if pose is None:
            raise RuntimeError(f"Failed to read {self.pose_source} pose from Nero arm")
        return (pose.msg[0], pose.msg[1], pose.msg[2])

    def send_target_xyz(self, xyz: Vector3, now: float) -> bool:
        if self.last_command_time is not None:
            if now - self.last_command_time < self.motion_config.command_interval:
                return False

        roll, pitch, yaw = self.motion_config.orientation_rpy
        print(
            f"[NeroController] move_p target source={self.pose_source} "
            f"xyz=({xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}) "
            f"rpy=({roll:.4f}, {pitch:.4f}, {yaw:.4f})"
        )
        self.robot.move_p([xyz[0], xyz[1], xyz[2], roll, pitch, yaw])
        self.last_command_time = now
        return True

    def set_gripper_target(self, value: float) -> None:
        self.gripper.set_gripper_target(value)
