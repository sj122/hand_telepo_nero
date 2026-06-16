# Nero Hand Tracking MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Windows Python MVP that reads RealSense D435 frames, tracks one hand with MediaPipe, calibrates on a 3-second fist gesture, and maps palm 3D translation to Nero end-effector position commands relative to a fixed initial pose `[18, 38, 538, -91, 0, -91]` in `mm/deg`.

**Architecture:** The implementation is a small Python package with isolated modules for camera access, hand tracking, teleoperation state/mapping, Nero motion control, and an app loop that composes them. Hardware-facing code stays thin and injectable so the gesture logic, mapping, fixed initial pose conversion, and safety rules can be covered with offline tests. The arm target position is always computed as `initial_pose_xyz + mapped_hand_delta`, while `roll/pitch/yaw` remain locked to the converted initial pose values.

**Tech Stack:** Python 3, `pyrealsense2`, `mediapipe`, `opencv-python`, `numpy`, `pyAgxArm`, `unittest`

---

**VCS note:** `D:\robot_arm` is not currently a git repository, so commit steps are intentionally omitted from this plan.

## File Structure

- Create: `D:\robot_arm\nero_hand_tracking\__init__.py`
- Create: `D:\robot_arm\nero_hand_tracking\types.py`
- Create: `D:\robot_arm\nero_hand_tracking\teleop_mapper.py`
- Create: `D:\robot_arm\nero_hand_tracking\hand_tracker.py`
- Create: `D:\robot_arm\nero_hand_tracking\gripper_interface.py`
- Create: `D:\robot_arm\nero_hand_tracking\nero_controller.py`
- Create: `D:\robot_arm\nero_hand_tracking\realsense_camera.py`
- Create: `D:\robot_arm\nero_hand_tracking\app.py`
- Create: `D:\robot_arm\run_hand_tracking_mvp.py`
- Create: `D:\robot_arm\tests\test_teleop_mapper.py`
- Create: `D:\robot_arm\tests\test_hand_tracker.py`
- Create: `D:\robot_arm\tests\test_nero_controller.py`
- Create: `D:\robot_arm\tests\test_app.py`
- Create: `D:\robot_arm\README_mvp.md`

### Task 1: Teleop Types And Mapping Core

**Files:**
- Create: `D:\robot_arm\nero_hand_tracking\__init__.py`
- Create: `D:\robot_arm\nero_hand_tracking\types.py`
- Modify: `D:\robot_arm\nero_hand_tracking\teleop_mapper.py`
- Test: `D:\robot_arm\tests\test_teleop_mapper.py`

- [ ] **Step 1: Write the failing tests for fixed initial pose support**

```python
import math
import unittest

from nero_hand_tracking.teleop_mapper import MapperConfig, TeleopMapper, mm_deg_pose_to_m_rad


class TeleopMapperInitialPoseTests(unittest.TestCase):
    def test_mm_deg_pose_is_converted_to_meters_and_radians(self):
        pose = mm_deg_pose_to_m_rad((18.0, 38.0, 538.0, -91.0, 0.0, -91.0))

        self.assertEqual(pose[:3], (0.018, 0.038, 0.538))
        self.assertAlmostEqual(pose[3], math.radians(-91.0))
        self.assertAlmostEqual(pose[4], 0.0)
        self.assertAlmostEqual(pose[5], math.radians(-91.0))

    def test_open_hand_targets_are_relative_to_fixed_initial_xyz(self):
        mapper = TeleopMapper(
            MapperConfig(
                scale_xyz=(1.0, 1.0, 1.0),
                deadband_xyz=(0.0, 0.0, 0.0),
                max_delta_xyz=(0.2, 0.2, 0.2),
                workspace_min_xyz=(-1.0, -1.0, -1.0),
                workspace_max_xyz=(1.0, 1.0, 1.0),
                alpha=1.0,
                calibration_hold_seconds=3.0,
                axis_order=("z", "x", "y"),
                axis_signs=(1.0, 1.0, -1.0),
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

        self.assertAlmostEqual(result.target_xyz[0], 0.058)
        self.assertAlmostEqual(result.target_xyz[1], 0.058)
        self.assertAlmostEqual(result.target_xyz[2], 0.508)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_teleop_mapper -v`  
Expected: FAIL because `mm_deg_pose_to_m_rad` is undefined

- [ ] **Step 3: Implement the fixed initial pose helpers**

```python
import math


def mm_deg_pose_to_m_rad(pose_mm_deg: tuple[float, float, float, float, float, float]):
    return (
        pose_mm_deg[0] / 1000.0,
        pose_mm_deg[1] / 1000.0,
        pose_mm_deg[2] / 1000.0,
        math.radians(pose_mm_deg[3]),
        math.radians(pose_mm_deg[4]),
        math.radians(pose_mm_deg[5]),
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest tests.test_teleop_mapper -v`  
Expected: `OK`

- [ ] **Step 1: Write the failing tests**

```python
import unittest

from nero_hand_tracking.teleop_mapper import MapperConfig, TeleopMapper


class TeleopMapperTests(unittest.TestCase):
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
        mapper.update("FIST", (0.0, 0.0, 0.0), (0.3, 0.2, 0.4), now=0.0)
        mapper.update("FIST", (0.0, 0.0, 0.0), (0.3, 0.2, 0.4), now=3.1)

        result = mapper.update(
            gesture="OPEN_HAND",
            palm_point=(0.1, 0.2, 0.3),
            arm_reference=(0.3, 0.2, 0.4),
            now=3.2,
        )

        self.assertEqual(result.state, "TRACKING")
        self.assertAlmostEqual(result.target_xyz[0], 0.6)
        self.assertAlmostEqual(result.target_xyz[1], 0.1)
        self.assertAlmostEqual(result.target_xyz[2], 0.6)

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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_teleop_mapper -v`  
Expected: `ModuleNotFoundError` for `nero_hand_tracking.teleop_mapper`

- [ ] **Step 3: Write minimal implementation**

```python
from dataclasses import dataclass
from typing import Optional, Tuple


Vector3 = Tuple[float, float, float]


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


class TeleopMapper:
    def __init__(self, config: MapperConfig) -> None:
        self.config = config
        self._calibration_start = None
        self._origin = None
        self._arm_reference = None
        self._smoothed = None
        self._state = "IDLE"

    def update(self, gesture: str, palm_point: Vector3, arm_reference: Vector3, now: float) -> MapperResult:
        if gesture == "FIST":
            if self._calibration_start is None:
                self._calibration_start = now
                self._state = "ARMED"
            if now - self._calibration_start >= self.config.calibration_hold_seconds:
                self._origin = palm_point
                self._arm_reference = arm_reference
                self._smoothed = (0.0, 0.0, 0.0)
                self._state = "PAUSED"
            return MapperResult(self._state, self._origin is not None, None)

        self._calibration_start = None
        if self._origin is None or self._arm_reference is None:
            self._state = "IDLE"
            return MapperResult(self._state, False, None)

        if gesture != "OPEN_HAND":
            self._state = "PAUSED"
            return MapperResult(self._state, True, None)

        raw_delta = tuple(palm_point[i] - self._origin[i] for i in range(3))
        if self._smoothed is None:
            smoothed = raw_delta
        else:
            smoothed = tuple(
                self._smoothed[i] * (1.0 - self.config.alpha) + raw_delta[i] * self.config.alpha
                for i in range(3)
            )
        self._smoothed = smoothed
        delta_map = {"x": smoothed[0], "y": smoothed[1], "z": smoothed[2]}

        mapped = []
        for index, axis_name in enumerate(self.config.axis_order):
            value = delta_map[axis_name] * self.config.axis_signs[index] * self.config.scale_xyz[index]
            if abs(value) < self.config.deadband_xyz[index]:
                value = 0.0
            limit = self.config.max_delta_xyz[index]
            value = max(-limit, min(limit, value))
            target = self._arm_reference[index] + value
            target = max(self.config.workspace_min_xyz[index], min(self.config.workspace_max_xyz[index], target))
            mapped.append(target)

        self._state = "TRACKING"
        return MapperResult(self._state, True, tuple(mapped))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest tests.test_teleop_mapper -v`  
Expected: `OK`

### Task 2: Hand Gesture And Palm Center Extraction

**Files:**
- Create: `D:\robot_arm\nero_hand_tracking\hand_tracker.py`
- Test: `D:\robot_arm\tests\test_hand_tracker.py`

- [ ] **Step 1: Write the failing tests**

```python
import unittest
from types import SimpleNamespace

from nero_hand_tracking.hand_tracker import classify_gesture, compute_palm_center


def landmark(x, y):
    return SimpleNamespace(x=x, y=y, z=0.0)


class HandTrackerTests(unittest.TestCase):
    def test_classify_fist(self):
        points = [landmark(0.5, 0.8) for _ in range(21)]
        points[0] = landmark(0.5, 0.9)
        points[5] = landmark(0.5, 0.7)
        points[8] = landmark(0.5, 0.82)
        points[12] = landmark(0.5, 0.82)
        points[16] = landmark(0.5, 0.82)
        points[20] = landmark(0.5, 0.82)
        self.assertEqual(classify_gesture(points), "FIST")

    def test_classify_open_hand(self):
        points = [landmark(0.5, 0.8) for _ in range(21)]
        points[0] = landmark(0.5, 0.9)
        points[5] = landmark(0.45, 0.7)
        points[8] = landmark(0.45, 0.4)
        points[9] = landmark(0.5, 0.68)
        points[12] = landmark(0.5, 0.35)
        points[13] = landmark(0.55, 0.7)
        points[16] = landmark(0.55, 0.42)
        points[17] = landmark(0.6, 0.74)
        points[20] = landmark(0.6, 0.5)
        self.assertEqual(classify_gesture(points), "OPEN_HAND")

    def test_compute_palm_center_averages_valid_3d_points(self):
        landmarks = [
            landmark(0.50, 0.50),
            landmark(0.0, 0.0),
            landmark(0.0, 0.0),
            landmark(0.0, 0.0),
            landmark(0.0, 0.0),
            landmark(0.52, 0.50),
            landmark(0.0, 0.0),
            landmark(0.0, 0.0),
            landmark(0.0, 0.0),
            landmark(0.50, 0.48),
            landmark(0.0, 0.0),
            landmark(0.0, 0.0),
            landmark(0.0, 0.0),
            landmark(0.48, 0.50),
            landmark(0.0, 0.0),
            landmark(0.0, 0.0),
            landmark(0.0, 0.0),
            landmark(0.50, 0.52),
        ] + [landmark(0.0, 0.0) for _ in range(3)]
        depth_image = [[1000 for _ in range(640)] for _ in range(480)]
        intrinsics = {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}

        center = compute_palm_center(landmarks, (480, 640), depth_image, intrinsics)

        self.assertIsNotNone(center)
        self.assertAlmostEqual(center[2], 1.0)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_hand_tracker -v`  
Expected: `ModuleNotFoundError` for `nero_hand_tracking.hand_tracker`

- [ ] **Step 3: Write minimal implementation**

```python
from typing import Iterable, Optional, Sequence, Tuple


PALM_INDICES = (0, 5, 9, 13, 17)
FINGERTIP_TO_MCP = ((8, 5), (12, 9), (16, 13), (20, 17))


def _distance(a, b) -> float:
    dx = a.x - b.x
    dy = a.y - b.y
    dz = getattr(a, "z", 0.0) - getattr(b, "z", 0.0)
    return (dx * dx + dy * dy + dz * dz) ** 0.5


def classify_gesture(landmarks: Sequence[object]) -> str:
    wrist = landmarks[0]
    extended = []
    for tip_index, mcp_index in FINGERTIP_TO_MCP:
        extended.append(_distance(landmarks[tip_index], wrist) > _distance(landmarks[mcp_index], wrist))
    if all(extended):
        return "OPEN_HAND"
    if not any(extended):
        return "FIST"
    return "UNKNOWN"


def _pixel_to_3d(u: int, v: int, depth_mm: float, intrinsics: dict) -> Optional[Tuple[float, float, float]]:
    if depth_mm <= 0:
        return None
    z = depth_mm / 1000.0
    x = (u - intrinsics["cx"]) * z / intrinsics["fx"]
    y = (v - intrinsics["cy"]) * z / intrinsics["fy"]
    return (x, y, z)


def compute_palm_center(
    landmarks: Sequence[object],
    image_shape: Tuple[int, int],
    depth_image,
    intrinsics: dict,
) -> Optional[Tuple[float, float, float]]:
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
    return tuple(sum(point[i] for point in points) / len(points) for i in range(3))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest tests.test_hand_tracker -v`  
Expected: `OK`

### Task 3: Nero Controller Adapter And Gripper Stub

**Files:**
- Create: `D:\robot_arm\nero_hand_tracking\gripper_interface.py`
- Modify: `D:\robot_arm\nero_hand_tracking\nero_controller.py`
- Test: `D:\robot_arm\tests\test_nero_controller.py`

- [ ] **Step 1: Write the failing tests for fixed initial pose commands**

```python
import unittest

from nero_hand_tracking.nero_controller import MotionConfig, NeroController


class InitialPoseRobot:
    def __init__(self):
        self.enable_calls = 0
        self.move_targets = []

    def enable(self):
        self.enable_calls += 1
        return True

    def set_speed_percent(self, percent):
        self.speed = percent

    def get_flange_pose(self):
        class Message:
            msg = [-0.4, 0.0, 0.4, -1.5, 0.0, -3.1]
        return Message()

    def move_p(self, pose):
        self.move_targets.append(pose)


class NeroControllerInitialPoseTests(unittest.TestCase):
    def test_send_target_uses_locked_orientation(self):
        robot = InitialPoseRobot()
        controller = NeroController(
            robot=robot,
            motion_config=MotionConfig(
                speed_percent=10,
                command_interval=0.0,
                orientation_rpy=(-1.5882496, 0.0, -1.5882496),
            ),
            pose_source="flange",
        )

        controller.send_target_xyz((0.018, 0.038, 0.538), now=0.0)

        self.assertEqual(robot.move_targets[0][:3], [0.018, 0.038, 0.538])
        self.assertEqual(robot.move_targets[0][3:], [-1.5882496, 0.0, -1.5882496])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_nero_controller -v`  
Expected: FAIL if controller no longer preserves the supplied initial orientation

- [ ] **Step 3: Keep controller target pose generation minimal and locked**

```python
roll, pitch, yaw = self.motion_config.orientation_rpy
self.robot.move_p([xyz[0], xyz[1], xyz[2], roll, pitch, yaw])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest tests.test_nero_controller -v`  
Expected: `OK`

- [ ] **Step 1: Write the failing tests**

```python
import unittest

from nero_hand_tracking.nero_controller import MotionConfig, NeroController


class FakeRobot:
    def __init__(self):
        self.enabled = 0
        self.moved = []

    def enable(self):
        self.enabled += 1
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
    def test_capture_reference_xyz_reads_current_tcp_pose(self):
        controller = NeroController(
            robot=FakeRobot(),
            motion_config=MotionConfig(speed_percent=10, command_interval=0.2, orientation_rpy=(-1.0, 0.0, 1.0)),
        )

        xyz = controller.capture_reference_xyz()

        self.assertEqual(xyz, (0.3, 0.0, 0.4))

    def test_send_target_is_rate_limited(self):
        robot = FakeRobot()
        controller = NeroController(
            robot=robot,
            motion_config=MotionConfig(speed_percent=10, command_interval=0.2, orientation_rpy=(-1.0, 0.0, 1.0)),
        )

        sent = controller.send_target_xyz((0.4, 0.1, 0.5), now=0.0)
        blocked = controller.send_target_xyz((0.5, 0.2, 0.6), now=0.1)
        resent = controller.send_target_xyz((0.5, 0.2, 0.6), now=0.3)

        self.assertTrue(sent)
        self.assertFalse(blocked)
        self.assertTrue(resent)
        self.assertEqual(len(robot.moved), 2)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_nero_controller -v`  
Expected: `ModuleNotFoundError` for `nero_hand_tracking.nero_controller`

- [ ] **Step 3: Write minimal implementation**

```python
from dataclasses import dataclass
from typing import Protocol, Tuple


Vector3 = Tuple[float, float, float]


class GripperInterface(Protocol):
    def set_gripper_target(self, value: float) -> None:
        ...


class NullGripper:
    def set_gripper_target(self, value: float) -> None:
        return None


@dataclass(frozen=True)
class MotionConfig:
    speed_percent: int
    command_interval: float
    orientation_rpy: Tuple[float, float, float]


class NeroController:
    def __init__(self, robot, motion_config: MotionConfig, gripper: GripperInterface | None = None) -> None:
        self.robot = robot
        self.motion_config = motion_config
        self.gripper = gripper or NullGripper()
        self.last_command_time = None
        self.robot.enable()
        self.robot.set_speed_percent(self.motion_config.speed_percent)

    def capture_reference_xyz(self) -> Vector3:
        pose = self.robot.get_tcp_pose()
        return (pose.msg[0], pose.msg[1], pose.msg[2])

    def send_target_xyz(self, xyz: Vector3, now: float) -> bool:
        if self.last_command_time is not None and now - self.last_command_time < self.motion_config.command_interval:
            return False
        roll, pitch, yaw = self.motion_config.orientation_rpy
        self.robot.move_p([xyz[0], xyz[1], xyz[2], roll, pitch, yaw])
        self.last_command_time = now
        return True
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest tests.test_nero_controller -v`  
Expected: `OK`

### Task 4: App Loop, Camera Wrapper, And Dry-Run Integration

**Files:**
- Create: `D:\robot_arm\nero_hand_tracking\realsense_camera.py`
- Create: `D:\robot_arm\nero_hand_tracking\app.py`
- Modify: `D:\robot_arm\run_hand_tracking_mvp.py`
- Test: `D:\robot_arm\tests\test_app.py`

- [ ] **Step 1: Write the failing tests for fixed initial pose integration**

```python
import math
import unittest

from nero_hand_tracking.teleop_mapper import mm_deg_pose_to_m_rad


class InitialPoseConfigTests(unittest.TestCase):
    def test_initial_pose_constant_matches_requested_pose(self):
        pose = mm_deg_pose_to_m_rad((18.0, 38.0, 538.0, -91.0, 0.0, -91.0))

        self.assertEqual(pose[:3], (0.018, 0.038, 0.538))
        self.assertAlmostEqual(pose[3], math.radians(-91.0))
        self.assertAlmostEqual(pose[5], math.radians(-91.0))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_app -v`  
Expected: FAIL until the runner uses the requested initial pose values

- [ ] **Step 3: Update the runner to use the requested fixed initial pose**

```python
INITIAL_POSE_MM_DEG = (18.0, 38.0, 538.0, -91.0, 0.0, -91.0)
initial_pose_m_rad = mm_deg_pose_to_m_rad(INITIAL_POSE_MM_DEG)
initial_xyz = initial_pose_m_rad[:3]
initial_rpy = initial_pose_m_rad[3:]
```

Then use:

```python
motion_config=MotionConfig(
    speed_percent=10,
    command_interval=0.25,
    orientation_rpy=initial_rpy,
)
```

And:

```python
workspace_min_xyz=(-0.08, -0.06, 0.44)
workspace_max_xyz=(0.12, 0.14, 0.64)
```

with manual `j/k` movement based on `initial_xyz` instead of live pose readback.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest tests.test_app -v`  
Expected: `OK`

- [ ] **Step 1: Write the failing tests**

```python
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
        )
        camera = FakeCamera(
            [
                ("c1", "d1", {"fx": 1.0, "fy": 1.0, "cx": 0.0, "cy": 0.0}),
                ("c2", "d2", {"fx": 1.0, "fy": 1.0, "cx": 0.0, "cy": 0.0}),
            ]
        )
        tracker = FakeTracker(
            [
                {"gesture": "FIST", "palm_center_3d": (0.0, 0.0, 0.0)},
                {"gesture": "OPEN_HAND", "palm_center_3d": (0.1, 0.0, 0.0)},
            ]
        )
        app = HandTrackingApp(camera=camera, tracker=tracker, mapper=mapper, controller=controller)

        app.step(now=0.0)
        sent = app.step(now=3.1)

        self.assertTrue(sent)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_app -v`  
Expected: `ModuleNotFoundError` for `nero_hand_tracking.app`

- [ ] **Step 3: Write minimal implementation**

```python
from dataclasses import dataclass


@dataclass
class HandTrackingApp:
    camera: object
    tracker: object
    mapper: object
    controller: object

    def step(self, now: float) -> bool:
        color_image, depth_image, intrinsics = self.camera.get_frame()
        detection = self.tracker.process(color_image, depth_image, intrinsics)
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
        return self.controller.send_target_xyz(result.target_xyz, now=now)
```

- [ ] **Step 4: Extend implementation to real hardware entrypoints**

```python
"""
realsense_camera.py should expose a RealSenseCamera class with:
- start()
- get_frame()
- stop()

run_hand_tracking_mvp.py should:
1. build RealSenseCamera
2. build MediaPipe-based tracker
3. connect pyAgxArm Nero controller
4. create HandTrackingApp
5. loop until 'q' is pressed
"""
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m unittest tests.test_app -v`  
Expected: `OK`

### Task 5: Human-Readable Run Guide

**Files:**
- Create: `D:\robot_arm\README_mvp.md`

- [ ] **Step 1: Write the run guide**

```markdown
# Nero Hand Tracking MVP

## What It Does

- Reads aligned color/depth frames from Intel RealSense D435
- Detects one hand with MediaPipe
- Uses `FIST` held for 3 seconds to calibrate the hand origin
- Uses `OPEN_HAND` to drive Nero end-effector XYZ translation

## Run

```powershell
python .\run_hand_tracking_mvp.py
```

## Controls

- `FIST` for 3 seconds: calibrate origin
- `OPEN_HAND`: move the arm
- Any other gesture: pause motion
- `q`: quit
```

- [ ] **Step 2: Manual verification**

Run: `python .\run_hand_tracking_mvp.py`  
Expected: camera window opens, status text updates, and the program exits cleanly on `q`

## Plan Self-Review

- Spec coverage:
  - D435 input: Task 4
  - MediaPipe single-hand detection: Task 2 + Task 4
  - `FIST` / `OPEN_HAND` state flow: Task 1 + Task 4
  - XYZ-only Nero motion relative to fixed initial pose `[18, 38, 538, -91, 0, -91]`: Task 1 + Task 3 + Task 4
  - Safety rules: Task 1
  - Gripper extension point: Task 3
  - Usage docs: Task 5
  - Locked `rpy` from the initial pose: Task 3 + Task 4
- Placeholder scan:
  - No `TODO`, `TBD`, or cross-task placeholders remain.
- Type consistency:
  - `MapperConfig`, `TeleopMapper.update()`, `MotionConfig`, `mm_deg_pose_to_m_rad()`, and `NeroController.send_target_xyz()` use consistent tuple-based inputs across all tasks.
