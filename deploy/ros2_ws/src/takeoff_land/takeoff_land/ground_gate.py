#!/usr/bin/env python3
"""
ground_gate.py
==================================================================
Pre-flight helpers for "is the height estimate usable on the ground?".
Pure numpy, no ROS. Added 2026-09-14 in ~/drone_ws_jeremy.

    takeoff_land/takeoff_land/ground_gate.py   <- this file
    fm_deploy/fm_deploy/ground_gate.py         <- identical copy (fm_deploy
                                                  does not depend on
                                                  takeoff_land). Keep the two
                                                  files byte-identical;
                                                  offline_test_ground_gate.py
                                                  checks it.

WHY (Jetson ~/.ros/log, 2026-09-13: 10 refusals `EKF NEVER BECAME
TRUSTWORTHY` plus 6 runs stopped while waiting in the same gate):

1. The std and the peak-to-peak of the RAW window mixed two different things.
   With the PX4 height reference on GPS, the EKF z on the ground wanders
   smoothly (about 0.04-0.05 m/s for minutes). A clean ramp of 0.25 m across
   a 5 s window already has std 0.25/sqrt(12) = 0.072 m, so slow drift was
   reported as "jitter std=0.08-0.33 m", and peak-to-peak added the noise on
   top of the drift. Fitting a straight line separates them:
       jitter = std of what is left after removing the line   (fast noise)
       trend  = |slope| x window length                      (slow drift)

2. |mean z| <= max_ground_z compared z with 0, but z = 0 is where PX4's EKF
   initialised at BOOT, not the ground. After the GPS height moved a few
   metres the drone sat still at z = -3 .. -8 m and was refused; every run
   that flew that day had max_ground_z raised to 5 or 100 by hand, i.e. the
   check was switched off. Replacement: over the last N seconds the EKF z
   must change by the same amount as the barometric altitude (an
   independent sensor). The drone sits still, so both should be ~0.

3. A gate that first has to FILL a window and then HOLD for stable_dur can
   never pass when timeout < fill + hold (15:24-15:51: 30 s window, 45 s
   timeout, 6 of 7 runs refused). effective_timeout() prevents that.
"""
import numpy as np


def window_stats(t, z):
    """Straight-line fit of the samples z(t).

    Returns None with fewer than 3 samples, otherwise a dict:
      n       number of samples
      span    seconds from the first to the last sample
      mean    mean of z
      std     raw standard deviation (the old "jitter" number)
      spread  max - min (the old "drift" number)
      jitter  standard deviation of the residual after the line fit
      slope   fitted rate of change (units per second)
      trend   |slope| * span = how far the line moves across the window
    """
    t = np.asarray(t, dtype=float)
    z = np.asarray(z, dtype=float)
    n = int(z.size)
    if n < 3 or t.size != n:
        return None
    span = float(t[-1] - t[0])
    tc = t - t.mean()
    zc = z - z.mean()
    den = float(np.dot(tc, tc))
    slope = float(np.dot(tc, zc) / den) if den > 0.0 else 0.0
    resid = zc - slope * tc
    return {
        "n": n,
        "span": span,
        "mean": float(z.mean()),
        "std": float(z.std()),
        "spread": float(z.max() - z.min()),
        "jitter": float(resid.std()),
        "slope": slope,
        "trend": abs(slope) * max(span, 0.0),
    }


def tail(samples, window_s, now=None):
    """Times and values of the (t, v) samples from the last window_s seconds."""
    if not samples:
        return [], []
    if now is None:
        now = samples[-1][0]
    ts, vs = [], []
    for t, v in samples:
        if 0.0 <= now - t <= window_s:
            ts.append(t)
            vs.append(v)
    return ts, vs


def change_over(samples, lookback_s, avg_s=2.0, now=None):
    """How much a signal changed over the last lookback_s seconds.

    samples: (t, v) pairs in time order. Both ends are averaged over avg_s so
    a single noisy sample does not decide. Returns None until the history
    covers lookback_s + avg_s."""
    if not samples:
        return None
    if now is None:
        now = samples[-1][0]
    if now - samples[0][0] < lookback_s + avg_s:
        return None
    end = [v for t, v in samples if 0.0 <= now - t <= avg_s]
    start = [v for t, v in samples if lookback_s <= now - t <= lookback_s + avg_s]
    if not end or not start:
        return None
    return float(np.mean(end) - np.mean(start))


def effective_timeout(timeout_s, fill_s, hold_s, margin_s=15.0):
    """A timeout that leaves time to fill the window, hold, and margin_s more.

    Returns (timeout, raised). raised is True when the given timeout was too
    short to ever pass and had to be increased."""
    need = float(fill_s) + float(hold_s) + float(margin_s)
    t = float(timeout_s)
    if t < need:
        return need, True
    return t, False
