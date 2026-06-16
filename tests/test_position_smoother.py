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
