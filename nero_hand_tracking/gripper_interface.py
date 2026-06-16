from typing import Protocol


class GripperInterface(Protocol):
    def set_gripper_target(self, value: float) -> None:
        ...


class NullGripper:
    def set_gripper_target(self, value: float) -> None:
        return None
