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
