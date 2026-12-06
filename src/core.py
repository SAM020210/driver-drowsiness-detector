"""Core drowsiness-detection logic (proof of concept, no camera needed)."""
import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from statistics import median


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def eye_aspect_ratio(p):
    """p = [p1..p6]; p1/p4 are the eye corners, p2/p3 upper lid, p5/p6 lower lid."""
    return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2.0 * dist(p[0], p[3]))


def mouth_aspect_ratio(top, bottom, left, right):
    return dist(top, bottom) / dist(left, right)


class State(Enum):
    CALIBRATING = "CALIBRATING"
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    ALARM = "ALARM"
    NO_FACE = "NO_FACE"


@dataclass
class Config:
    calibration_s: float = 10.0      # time used to learn the open-eye baseline
    closed_ratio: float = 0.75       # eye is "closed" below ratio * baseline EAR
    microsleep_s: float = 1.5        # continuous closure that triggers the alarm
    perclos_window_s: float = 60.0   # sliding window for PERCLOS
    perclos_warn: float = 0.15
    perclos_alarm: float = 0.25
    yawn_mar: float = 0.60           # MAR above this = mouth wide open
    yawn_min_s: float = 1.5          # minimum duration of a yawn
    yawn_window_s: float = 600.0
    yawns_warn: int = 3
    no_face_s: float = 3.0
    recover_s: float = 3.0           # alert time needed to leave ALARM


class PerclosWindow:
    """Time-weighted fraction of the last `window_s` seconds with closed eyes."""

    def __init__(self, window_s, min_span_s=10.0):
        self.window_s, self.min_span_s = window_s, min_span_s
        self.samples = deque()                      # (timestamp, closed)

    def add(self, t, closed):
        self.samples.append((t, closed))
        while self.samples and self.samples[0][0] < t - self.window_s:
            self.samples.popleft()

    def value(self):
        s = list(self.samples)
        span = s[-1][0] - s[0][0] if len(s) > 1 else 0.0
        if span < self.min_span_s:
            return 0.0
        closed = sum(b[0] - a[0] for a, b in zip(s, s[1:]) if a[1])
        return closed / span


class DrowsinessDetector:
    def __init__(self, cfg=None):
        self.cfg = cfg or Config()
        self.state = State.CALIBRATING
        self.t0 = None
        self.calib_samples, self.threshold = [], None
        self.perclos = PerclosWindow(self.cfg.perclos_window_s)
        self.closed_since = None        # start time of current eye closure
        self.yawn_since, self.yawns = None, deque()
        self.no_face_since, self.alarm_clear_since = None, None

    def update(self, t, ear, mar):
        """ear/mar are None when no face was found. Returns the new State."""
        c = self.cfg
        self.t0 = t if self.t0 is None else self.t0
        if ear is None:                                        # face lost
            if self.no_face_since is None:
                self.no_face_since = t
            self.closed_since = self.yawn_since = None
            if t - self.no_face_since >= c.no_face_s:
                self.state = State.NO_FACE
            return self.state
        self.no_face_since = None
        if self.threshold is None:                             # calibration
            self.calib_samples.append(ear)
            if t - self.t0 >= c.calibration_s and len(self.calib_samples) >= 30:
                self.threshold = c.closed_ratio * median(self.calib_samples)
                self.state = State.NORMAL
            return self.state
        closed = ear < self.threshold
        self.perclos.add(t, closed)
        if closed:
            if self.closed_since is None:
                self.closed_since = t
        else:
            self.closed_since = None
        closure_s = t - self.closed_since if self.closed_since is not None else 0.0
        if mar > c.yawn_mar:                                   # yawn tracking
            self.yawn_since = t if self.yawn_since is None else self.yawn_since
        elif self.yawn_since is not None:
            if t - self.yawn_since >= c.yawn_min_s:
                self.yawns.append(t)
            self.yawn_since = None
        while self.yawns and self.yawns[0] < t - c.yawn_window_s:
            self.yawns.popleft()
        p = self.perclos.value()
        alarm = closure_s >= c.microsleep_s or p >= c.perclos_alarm
        warn = p >= c.perclos_warn or len(self.yawns) >= c.yawns_warn
        if alarm:
            self.state, self.alarm_clear_since = State.ALARM, None
        elif self.state == State.ALARM:                        # hysteresis
            if self.alarm_clear_since is None:
                self.alarm_clear_since = t
            if t - self.alarm_clear_since >= c.recover_s:
                self.state = State.WARNING if warn else State.NORMAL
        else:
            self.state = State.WARNING if warn else State.NORMAL
        return self.state
