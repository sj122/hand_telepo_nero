from collections import deque


class StablePositionSmoother:
    def __init__(self, alpha: float, history_size: int) -> None:
        self.alpha = alpha
        self.history = deque(maxlen=history_size)
        self.ema = None

    def update(self, position):
        if self.ema is None:
            self.ema = position
            self.history.append(position)
            return position

        self.ema = tuple(
            (1.0 - self.alpha) * self.ema[index] + self.alpha * position[index]
            for index in range(3)
        )
        self.history.append(self.ema)
        return tuple(sum(item[index] for item in self.history) / len(self.history) for index in range(3))
