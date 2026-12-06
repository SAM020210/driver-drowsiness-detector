from src.core import *

FPS = 15
DT = 1.0 / FPS


def run(det, seq):
    """seq = list of (seconds, ear, mar); ear None = no face. Returns states."""
    t, out = getattr(det, "_t", 0.0), []
    for secs, ear, mar in seq:
        for _ in range(int(secs * FPS)):
            out.append((round(t, 2), det.update(t, ear, mar)))
            t += DT
    det._t = t
    return out


def calibrated():
    d = DrowsinessDetector()
    run(d, [(11, 0.30, 0.2)])
    assert d.state == State.NORMAL and abs(d.threshold - 0.225) < 1e-9
    return d


def test_ear_values():
    open_eye = [(0, 0), (1, 1), (2, 1), (3, 0), (2, -1), (1, -1)]
    shut_eye = [(0, 0), (1, .1), (2, .1), (3, 0), (2, -.1), (1, -.1)]
    assert abs(eye_aspect_ratio(open_eye) - 2 / 3) < 1e-9
    assert eye_aspect_ratio(shut_eye) < 0.1


def test_calibration():
    d = DrowsinessDetector()
    assert run(d, [(5, 0.30, 0.2)])[-1][1] == State.CALIBRATING
    assert run(d, [(6, 0.30, 0.2)])[-1][1] == State.NORMAL


def test_short_closure_no_alarm():
    d = calibrated()
    s = run(d, [(1.0, 0.10, 0.2), (3, 0.30, 0.2)])
    assert all(x[1] != State.ALARM for x in s)


def test_microsleep_alarm_and_recovery():
    d = calibrated()
    s = run(d, [(2.0, 0.10, 0.2)])
    first = next(t for t, st in s if st == State.ALARM)
    assert first - s[0][0] <= 1.6                     # alarm ~1.5 s after closure
    s = run(d, [(2.0, 0.30, 0.2)])
    assert s[-1][1] == State.ALARM                    # hysteresis keeps alarm
    s = run(d, [(2.0, 0.30, 0.2)])
    assert s[-1][1] == State.NORMAL                   # recovered after 3 s alert


def test_perclos_warning():
    d = calibrated()
    cycle = [(0.4, 0.10, 0.2), (1.6, 0.30, 0.2)]      # 20 % closed, no long closure
    s = run(d, cycle * 40)
    assert s[-1][1] == State.WARNING
    assert all(x[1] != State.ALARM for x in s)


def test_yawns_warning():
    d = calibrated()
    s = run(d, ([(2.0, 0.30, 0.8), (5, 0.30, 0.2)]) * 3)
    assert s[-1][1] == State.WARNING


def test_no_face():
    d = calibrated()
    assert run(d, [(2, None, None)])[-1][1] == State.NORMAL
    assert run(d, [(2, None, None)])[-1][1] == State.NO_FACE


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); n += 1; print("PASS", name)
    print(n, "tests passed")
