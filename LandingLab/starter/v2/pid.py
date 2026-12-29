"""A cascaded discrete PID baseline. The command with highest urgency fires."""


class PID:
    def __init__(self):
        self.ix = self.iy = self.ia = 0.0

    def __call__(self, state):
        x, y, vx, vy, angle, spin, left, right = map(float, state)
        clip = lambda a, b: max(-b, min(b, a))
        self.ix = clip(self.ix + x / 50, 0.6)
        target = clip(0.52 * x + 1.05 * vx + 0.022 * self.ix, 0.4)
        err = target - angle
        self.ia = clip(self.ia + err / 50, 0.4)
        turn = 0.54 * err + 0.018 * self.ia - 1.05 * spin
        height_err = 0.58 * abs(x) - y
        self.iy = clip(self.iy + height_err / 50, 0.5)
        burn = 0.52 * height_err + 0.012 * self.iy - 0.54 * vy
        if left or right:
            turn, burn = 0.0, -0.54 * vy
        if burn > max(0.05, abs(turn)):
            return 2
        return 1 if turn > 0.05 else 3 if turn < -0.05 else 0
