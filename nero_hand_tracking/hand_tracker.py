from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

from nero_hand_tracking.types import Vector3


PALM_INDICES = (0, 5, 9, 13, 17)
FINGERTIP_TO_MCP = ((8, 5), (12, 9), (16, 13), (20, 17))


def _distance(point_a: Any, point_b: Any) -> float:
    dx = point_a.x - point_b.x
    dy = point_a.y - point_b.y
    dz = getattr(point_a, "z", 0.0) - getattr(point_b, "z", 0.0)
    return (dx * dx + dy * dy + dz * dz) ** 0.5


def classify_gesture(landmarks: Sequence[Any]) -> str:
    wrist = landmarks[0]
    finger_extended = [
        _distance(landmarks[tip_index], wrist) > _distance(landmarks[mcp_index], wrist)
        for tip_index, mcp_index in FINGERTIP_TO_MCP
    ]
    if all(finger_extended):
        return "OPEN_HAND"
    if not any(finger_extended):
        return "FIST"
    return "UNKNOWN"


def _pixel_to_3d(u: int, v: int, depth_mm: float, intrinsics: Dict[str, float]) -> Optional[Vector3]:
    if depth_mm <= 0:
        return None
    z = depth_mm / 1000.0
    x = (u - intrinsics["cx"]) * z / intrinsics["fx"]
    y = (v - intrinsics["cy"]) * z / intrinsics["fy"]
    return (x, y, z)


def compute_palm_center(
    landmarks: Sequence[Any],
    image_shape: Tuple[int, int],
    depth_image,
    intrinsics: Dict[str, float],
) -> Optional[Vector3]:
    height, width = image_shape
    points = []
    for index in PALM_INDICES:
        u = int(landmarks[index].x * width)
        v = int(landmarks[index].y * height)
        if v < 0 or v >= len(depth_image) or u < 0 or u >= len(depth_image[0]):
            continue
        point = _pixel_to_3d(u, v, depth_image[v][u], intrinsics)
        if point is not None:
            points.append(point)
    if not points:
        return None
    return tuple(sum(point[axis] for point in points) / len(points) for axis in range(3))


@dataclass
class StaticHandTracker:
    """Test-friendly adapter with the same shape as the real tracker."""

    detections: Optional[list[dict]] = None

    def process(self, color_image, depth_image, intrinsics) -> Optional[dict]:
        if not self.detections:
            return None
        return self.detections.pop(0)


class MediaPipeHandTracker:
    def __init__(
        self,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        import mediapipe as mp

        self._mp = mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._drawing = mp.solutions.drawing_utils

    def process(self, color_image, depth_image, intrinsics) -> Optional[dict]:
        import cv2

        rgb_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb_image)
        if not results.multi_hand_landmarks:
            return None
        hand_landmarks = results.multi_hand_landmarks[0]
        gesture = classify_gesture(hand_landmarks.landmark)
        palm_center = compute_palm_center(
            hand_landmarks.landmark,
            image_shape=color_image.shape[:2],
            depth_image=depth_image,
            intrinsics=intrinsics,
        )
        return {
            "gesture": gesture,
            "palm_center_3d": palm_center,
            "landmarks": hand_landmarks,
        }

    def draw(self, image, landmarks) -> None:
        self._drawing.draw_landmarks(
            image,
            landmarks,
            self._mp.solutions.hands.HAND_CONNECTIONS,
        )

    def close(self) -> None:
        self._hands.close()
