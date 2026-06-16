# Nero Hand Tracking MVP Stable Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a separate stable-entry variant of the Windows hand-tracking MVP that prioritizes smoothness over responsiveness while preserving the original `run_hand_tracking_mvp.py`.

**Architecture:** The stable variant adds a dedicated palm-position smoothing module and a new runner script while reusing the current camera, hand-tracker, mapper, and controller modules. Stability comes from stronger palm filtering, a minimum target-change threshold, tighter deadband and per-step limits, and lower command refresh cadence, while keeping the fixed initial pose and locked `rpy`.

**Tech Stack:** Python 3, `collections.deque`, `numpy`-compatible tuples, `pyrealsense2`, `mediapipe`, `opencv-python`, `pyAgxArm`, `unittest`

---

**VCS note:** `D:\robot_arm` is not currently a git repository, so commit steps are intentionally omitted from this plan.

## File Structure

- Create: `D:\robot_arm\nero_hand_tracking\position_smoother.py`
- Create: `D:\robot_arm\run_hand_tracking_mvp_stable.py`
- Modify: `D:\robot_arm\nero_hand_tracking\app.py`
- Modify: `D:\robot_arm\README_mvp.md`
- Create: `D:\robot_arm\tests\test_position_smoother.py`
- Modify: `D:\robot_arm\tests\test_app.py`

### Task 1: Stable Palm Position Smoother

**Files:**
- Create: `D:\robot_arm\nero_hand_tracking\position_smoother.py`
- Create: `D:\robot_arm\tests\test_position_smoother.py`

- [ ] **Step 1: Write the failing tests**

```python
import unittest

from nero_hand_tracking.position_smoother import StablePositionSmoother


class StablePositionSmootherTests(unittest.TestCase):
    def test_first_sample_is_returned_directly(self):
        smoother = StablePositionSmoother(alpha=0.2, history_size=5)

        result = smoother.update((0.1, 0.2, 0.3))

        self.assertEqual(result, (0.1, 0.2, 0.3))

    def test_smoother_reduces_spike_effect(self):
        smoother = StablePositionSmoother(alpha=0.2, history_size=5)

        smoother.update((0.0, 0.0, 0.0))
        smoother.update((0.0, 0.0, 0.0))
        result = smoother.update((0.3, 0.0, 0.0))

        self.assertLess(result[0], 0.15)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_position_smoother -v`  
Expected: `ModuleNotFoundError` for `nero_hand_tracking.position_smoother`

- [ ] **Step 3: Write minimal implementation**

```python
from collections import deque


class StablePositionSmoother:
    def __init__(self, alpha: float, history_size: int) -> None:
        self.alpha = alpha
        self.history_size = history_size
        self._ema = None
        self._history = deque(maxlen=history_size)

    def update(self, position):
        if self._ema is None:
            self._ema = position
            self._history.append(position)
            return position

        self._ema = tuple(
            (1.0 - self.alpha) * self._ema[i] + self.alpha * position[i]
            for i in range(3)
        )
        self._history.append(self._ema)
        return tuple(sum(item[i] for item in self._history) / len(self._history) for i in range(3))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest tests.test_position_smoother -v`  
Expected: `OK`

### Task 2: App-Level Minimum-Change Gate

**Files:**
- Modify: `D:\robot_arm\nero_hand_tracking\app.py`
- Modify: `D:\robot_arm\tests\test_app.py`

- [ ] **Step 1: Write the failing tests**

```python
import unittest

from nero_hand_tracking.app import HandTrackingApp


class FakeController:
    def __init__(self):
        self.sent = []

    def capture_reference_xyz(self):
        return (0.0, 0.0, 0.0)

    def send_target_xyz(self, xyz, now):
        self.sent.append((xyz, now))
        return True


class FakeMapper:
    def __init__(self, targets):
        self.targets = targets

    def update(self, gesture, palm_point, arm_reference, now):
        target = self.targets.pop(0)
        return type("Result", (), {"target_xyz": target, "state": "TRACKING", "calibrated": True})()


class StableAppGateTests(unittest.TestCase):
    def test_small_target_change_is_skipped(self):
        app = HandTrackingApp(
            camera=None,
            tracker=None,
            mapper=FakeMapper([(0.1, 0.1, 0.1), (0.1005, 0.1004, 0.1003)]),
            controller=FakeController(),
            min_target_change=0.002,
        )

        first = app.process_detection({"gesture": "OPEN_HAND", "palm_center_3d": (0.0, 0.0, 0.0)}, now=0.0)
        second = app.process_detection({"gesture": "OPEN_HAND", "palm_center_3d": (0.0, 0.0, 0.0)}, now=1.0)

        self.assertTrue(first)
        self.assertFalse(second)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_app -v`  
Expected: FAIL because `HandTrackingApp` has no `min_target_change` behavior

- [ ] **Step 3: Write minimal implementation**

```python
from dataclasses import dataclass, field


@dataclass
class HandTrackingApp:
    camera: object
    tracker: object
    mapper: object
    controller: object
    min_target_change: float = 0.0
    last_sent_target_xyz: tuple[float, float, float] | None = field(default=None, init=False)

    def _has_meaningful_change(self, target_xyz):
        if self.last_sent_target_xyz is None:
            return True
        return any(abs(target_xyz[i] - self.last_sent_target_xyz[i]) >= self.min_target_change for i in range(3))
```

Then before `send_target_xyz`, skip if `_has_meaningful_change()` is false, and update `last_sent_target_xyz` on successful send.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest tests.test_app -v`  
Expected: `OK`

### Task 3: Stable Runner Script

**Files:**
- Create: `D:\robot_arm\run_hand_tracking_mvp_stable.py`

- [ ] **Step 1: Write the stable runner**

```python
# Reuse the same fixed initial pose:
INITIAL_POSE_MM_DEG = (18.0, 38.0, 538.0, -91.0, 0.0, -91.0)

# Stable settings:
# - keep speed_percent unchanged
# - increase deadband
# - reduce max_delta_xyz
# - increase command_interval
# - add stronger position smoothing
```

Use:

```python
deadband_xyz=(0.015, 0.015, 0.015)
max_delta_xyz=(0.03, 0.03, 0.03)
alpha=0.2
command_interval=0.45
min_target_change=0.003
history_size=5
```

And smooth the palm center before passing it to `app.process_detection(...)`.

- [ ] **Step 2: Syntax verification**

Run: `python -m py_compile run_hand_tracking_mvp_stable.py`  
Expected: no output

### Task 4: Stable Variant Documentation

**Files:**
- Modify: `D:\robot_arm\README_mvp.md`

- [ ] **Step 1: Update the run guide**

Add:

```markdown
## Stable Variant

Run:

```powershell
python .\run_hand_tracking_mvp_stable.py
```

Use this variant when you want lower jitter and smoother motion at the cost of slower response.
```

- [ ] **Step 2: Manual verification note**

Run: `python .\run_hand_tracking_mvp_stable.py`  
Expected: camera window opens, status text updates, and stable variant feels visibly less jittery than the original runner

## Plan Self-Review

- Spec coverage:
  - separate stable entry: Task 3
  - original runner preserved: Task 3
  - stronger palm smoothing: Task 1 + Task 3
  - larger deadband/smaller step limit/longer command interval: Task 3
  - minimum target-change skip: Task 2
  - docs update: Task 4
- Placeholder scan:
  - No `TODO`, `TBD`, or unresolved implementation placeholders remain.
- Type consistency:
  - `StablePositionSmoother.update()`, `HandTrackingApp.process_detection()`, and `NeroController.send_target_xyz()` all use tuple-based XYZ values.
