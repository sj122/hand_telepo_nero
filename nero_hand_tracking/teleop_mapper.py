import math
from dataclasses import dataclass
from typing import Optional, Tuple

from nero_hand_tracking.types import Vector3


@dataclass(frozen=True)
class MapperConfig:
    scale_xyz: Vector3
    deadband_xyz: Vector3
    max_delta_xyz: Vector3
    workspace_min_xyz: Vector3
    workspace_max_xyz: Vector3
    alpha: float
    calibration_hold_seconds: float
    axis_order: Tuple[str, str, str]
    axis_signs: Vector3


@dataclass(frozen=True)
class MapperResult:
    state: str
    calibrated: bool
    target_xyz: Optional[Vector3]


def mm_deg_pose_to_m_rad(
    pose_mm_deg: Tuple[float, float, float, float, float, float]
) -> Tuple[float, float, float, float, float, float]:
    return (
        pose_mm_deg[0] / 1000.0,
        pose_mm_deg[1] / 1000.0,
        pose_mm_deg[2] / 1000.0,
        math.radians(pose_mm_deg[3]),
        math.radians(pose_mm_deg[4]),
        math.radians(pose_mm_deg[5]),
    )


class TeleopMapper:
    def __init__(self, config: MapperConfig) -> None:
        self.config = config
        self._calibration_start: Optional[float] = None
        self._origin: Optional[Vector3] = None
        self._arm_reference: Optional[Vector3] = None
        self._smoothed_delta: Optional[Vector3] = None
        self._state = "IDLE"

    def update(
        self,
        gesture: str,
        palm_point: Vector3,
        arm_reference: Vector3,
        now: float,
    ) -> MapperResult:
        if gesture == "FIST":
            if self._calibration_start is None:
                self._calibration_start = now
                self._state = "ARMED"
            if now - self._calibration_start >= self.config.calibration_hold_seconds:
                self._origin = palm_point
                self._arm_reference = arm_reference
                self._smoothed_delta = (0.0, 0.0, 0.0)
                self._state = "PAUSED"
            return MapperResult(state=self._state, calibrated=self._origin is not None, target_xyz=None)

        self._calibration_start = None
        if self._origin is None or self._arm_reference is None:
            self._state = "IDLE"
            return MapperResult(state=self._state, calibrated=False, target_xyz=None)

        if gesture != "OPEN_HAND":
            self._state = "PAUSED"
            return MapperResult(state=self._state, calibrated=True, target_xyz=None)

        raw_delta = tuple(palm_point[index] - self._origin[index] for index in range(3))
        if self._smoothed_delta is None:
            smoothed_delta = raw_delta
        else:
            smoothed_delta = tuple(
                (1.0 - self.config.alpha) * self._smoothed_delta[index]
                + self.config.alpha * raw_delta[index]
                for index in range(3)
            )
        self._smoothed_delta = smoothed_delta

        axis_lookup = {"x": smoothed_delta[0], "y": smoothed_delta[1], "z": smoothed_delta[2]}
        target = []
        for index, axis_name in enumerate(self.config.axis_order):
            value = axis_lookup[axis_name] * self.config.axis_signs[index] * self.config.scale_xyz[index]
            if abs(value) < self.config.deadband_xyz[index]:
                value = 0.0
            limit = self.config.max_delta_xyz[index]
            value = max(-limit, min(limit, value))
            coordinate = self._arm_reference[index] + value
            coordinate = max(
                self.config.workspace_min_xyz[index],
                min(self.config.workspace_max_xyz[index], coordinate),
            )
            target.append(coordinate)

        self._state = "TRACKING"
        return MapperResult(state=self._state, calibrated=True, target_xyz=tuple(target))
