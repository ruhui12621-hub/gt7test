import numpy as np


def _unit(a):
    a = a.astype(float).ravel()
    a -= a.mean()
    return a / max(1e-8, np.linalg.norm(a))


def _gray(frame):
    if frame.shape != (540, 960, 3):
        raise ValueError("Expected 960x540 BGR")
    return frame[376:391, :, 0].astype(float) * 0.25 + frame[376:391, :, 1] * 0.75


class Speed:
    """Supply ten labeled ones-digit frames and one frame showing 100-199."""

    def __init__(self, digits, hundred):
        if len(digits) != 10:
            raise ValueError("Supply frames for 0 through 9")
        self.templates = np.array([_unit(_gray(f)[:, 454:472]) for f in digits])
        self.one = _unit(_gray(hundred)[:, 425:433])

    def read(self, frame):
        a = _gray(frame)
        h = _unit(a[:, 425:433]) @ self.one
        if 0.42 < h < 0.77:
            return None
        speed = int(h >= 0.77)
        for x in (434, 454):
            corr = self.templates @ _unit(a[:, x : x + 18])
            if max(corr) < 0.74 or np.diff(np.sort(corr)[-2:])[0] < 0.012:
                return None
            speed = speed * 10 + int(corr.argmax())
        return speed
