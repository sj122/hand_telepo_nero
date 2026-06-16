from dataclasses import dataclass, field
from typing import Optional


@dataclass
class HandTrackingApp:
    camera: object
    tracker: object
    mapper: object
    controller: object
    min_target_change: float = 0.0
    last_sent_target_xyz: Optional[tuple[float, float, float]] = field(default=None, init=False)

    def _has_meaningful_change(self, target_xyz: tuple[float, float, float]) -> bool:
        if self.last_sent_target_xyz is None:
            return True
        return any(
            abs(target_xyz[index] - self.last_sent_target_xyz[index]) >= self.min_target_change
            for index in range(3)
        )

    def process_detection(self, detection: Optional[dict], now: float) -> bool:
        if not detection or detection.get("palm_center_3d") is None:
            return False

        arm_reference = self.controller.capture_reference_xyz()
        result = self.mapper.update(
            gesture=detection.get("gesture", "UNKNOWN"),
            palm_point=detection["palm_center_3d"],
            arm_reference=arm_reference,
            now=now,
        )
        if result.target_xyz is None:
            return False
        if not self._has_meaningful_change(result.target_xyz):
            return False
        sent = self.controller.send_target_xyz(result.target_xyz, now=now)
        if sent:
            self.last_sent_target_xyz = result.target_xyz
        return sent

    def step(self, now: float) -> bool:
        color_image, depth_image, intrinsics = self.camera.get_frame()
        detection = self.tracker.process(color_image, depth_image, intrinsics)
        return self.process_detection(detection, now)
