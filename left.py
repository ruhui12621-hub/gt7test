import numpy as np


class Left:
    """Latch a large braking overlay after the preceding right. Integrate HUD speed."""

    def __init__(self):
        self.d = None
        self.v = 44.0
        self.last = None
        self.steer = 0
        self.seen_right = False

    def update(self, t, im, route, x, speed, prior):
        if route is not None and route[0] > 4 and route[1] > 10:
            self.seen_right = True
        if self.d is None:
            b, g, r = im[270:360, 200:760].astype(float).transpose(2, 0, 1)
            if (
                not self.seen_right
                or np.sum((r - g > 42) & (r - b > 40)) < 10500
                or (route is not None and route[0] > 0)
            ):
                self.steer = prior[0]
                return prior
            self.d = -16.0
            self.last = t
        if speed is not None and abs(speed / 3.6 - self.v) < 6:
            self.v = speed / 3.6
        self.d += (t - self.last) * self.v
        self.last = t
        d = self.d
        if d > 147:
            return None
        e = x if x is not None else -115
        m = route[0] if route else 0
        if d < 0:
            target = -14000 + e * 38
        elif d < 72 or (d < 85 and m < -10):
            target = np.clip(-20100 + e * 58, -31200, -11500)
        else:
            target = np.clip(-16600 + e * 80 + max(-6, min(m, 8)) * 550, -25200, 10000)
            if x is None:
                target = max(target, np.clip(-12000 + 1500 * m, -24000, 8500))
            if m >= -4 and d < 112:
                target = max(target, -9100 + 1150 * m)
            if m > 6 and d > 106:
                target = max(target, 480 * m)
        self.steer = int(np.clip(target, self.steer - 4200, self.steer + 4200))
        goal = np.interp(
            d, [-16, 0, 15, 32, 65, 89, 145], [165, 153, 137, 127, 124, 121, 130]
        )
        err = self.v * 3.6 - goal
        if d < 22 and err > 1:
            return self.steer, 0, int(min(150, 70 + err * 6))
        if d < 12:
            return self.steer, 0, 0
        gas = int(np.clip(165 - err * 6, 110, 216))
        if d > 91:
            gas = max(198, gas)
        return self.steer, gas, 0
