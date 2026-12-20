"""S14 Dunlop sprint. Pure policy, BGR input, no game I/O."""
import cv2
import numpy as np


def offset(frame):
    """Fit nearby dashes on the direct capture feed at y=290."""
    b, g, r = cv2.split(frame[269:355].astype(np.int16))
    mask = ((g-b >= 18) & (r-g >= 6) & (r-g < 50) & (r-b > 30)).astype(np.uint8)
    pts = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if not (5 <= w <= 98 and 2 <= h < 32 and w >= h and cv2.contourArea(c) > .24*w*h):
            continue
        j = y+h//2
        left, right = x-w//4-2, x+w+w//4+2
        if left < 0 or right >= 960 or max(r[j,left]-b[j,left], r[j,right]-b[j,right]) > 17:
            continue
        dx, row = int(x+w/2-480), j+269
        if row >= 278 and .22*(row-274) < w < 1.7*(row-270) and abs(dx) < 390:
            pts.append((dx,row,w))
    pairs = []
    for x,y,w in pts:
        for u,v,width in pts:
            if 4 <= v-y <= 30 and .95*w <= width and abs(u-x) < 10*(v-y)+12:
                e = x+(u-x)*max(-.4,min(1,(290-y)/(v-y)))
                pairs.append((abs(y-288)+abs(v-300)+.025*abs(e),e))
    return min(pairs)[1] if pairs else None


def brake_zone(frame):
    b,g,r = cv2.split(frame[276:332,290:670].astype(np.int16))
    return np.count_nonzero((r-g > 43) & (r-b > 43)) > 4300


class Dunlop:
    """One instance per retry. Elapsed seconds from the retry confirmation ACK."""
    def __init__(self):
        self.error = 0.
        self.marker = None

    def update(self, t, frame):
        return self._update(t, frame, 35)

    def _update(self, t, frame, limit):
        if frame.shape != (540,960,3) or frame.dtype != np.uint8:
            raise ValueError("Use 960x540 BGR uint8")
        if t < 0 or t > limit:
            return 0,0,0
        if t < 7.1:
            return 0,212,0
        if t < 9:
            return 4850,212,0
        x = offset(frame)
        if t < 14.5 and x is not None and x < -75 and self.error > 35:
            x = None
        if self.marker is None and t > 21 and brake_zone(frame):
            self.marker = t
        if self.marker is not None:
            elapsed = t-self.marker
            # Gaps deliberately fall back to visual steering as in S14.
            if .25 <= elapsed < 1.05:
                return -2700,0,165
            if 1.05 <= elapsed < 3.25:
                return -28600,110,0
            if 3.55 <= elapsed < 3.82:
                return -6600,145,0
            if 4.22 <= elapsed < 6.49:
                return 26800,165,0
            if elapsed >= 6.85:
                return self.exit_steer(elapsed, x),212,0
        old = self.error
        self.error = .55*old+.45*x if x is not None else old*.94
        bias = 2400 if t < 14.9 else 8100 if t < 21.6 else 0
        correction = self.error*(32 if t < 15 else 52)+min(2200,max(-2200,(self.error-old)*136))
        return int(bias+min(10200,max(-10200,correction))),212 if t < 17 else 155,0

    def exit_steer(self, elapsed, x):
        return int(max(-12500,min(12500,(x or 0)*65)))


class ThroughLeft(Dunlop):
    """S18. Stop after one additional left, or earlier if the bridge is missing."""
    def __init__(self):
        super().__init__()
        self.bridge = None
        self.done = False

    def exit_steer(self, elapsed, x):
        bias = 4400 if elapsed < 8.7 else 0
        return int(max(-12500,min(12500,(x or 0)*65+bias)))

    def update(self, t, frame):
        if self.done or t < 0 or t > 40.5:
            self.done = True
            return 0,0,0
        if frame.shape != (540,960,3) or frame.dtype != np.uint8:
            raise ValueError("Use 960x540 BGR uint8")
        if self.bridge is None:
            # Dark arch above bright sky on this HUD and lighting preset.
            if (30 < t <= 35.4 and self.marker is not None
                    and frame[91:153,340:620,0].mean() < 112
                    and frame[226:248,340:620,0].mean() > 140):
                self.bridge = t
            elif t > 35.4:
                self.done = True
                return 0,0,0
            else:
                return self._update(t,frame,35.4)
        u = t-self.bridge
        if u > 5.1:
            self.done = True
            return 0,0,0
        bias = 0 if u < 1.55 else -8300 if u < 3.95 else -4800
        old = self.error
        x = offset(frame)
        self.error = .5*old+.5*x if x is not None else .93*old
        change = max(-2700,min(2700,(self.error-old)*145))
        steer = bias+self.error*65+change
        return int(max(-24500,min(24500,steer))),184,0
