#!/usr/bin/env python3
"""Offline tests for takeoff_land.ground_gate (2026-09-14). No ROS graph,
no MAVROS, no hardware.

    source /opt/ros/humble/setup.bash && source ~/drone_ws_jeremy/install/setup.bash
    /usr/bin/python3 offline_test_ground_gate.py
"""
import math
import sys

import numpy as np

import takeoff_land.ground_gate as gg
import fm_deploy.ground_gate as gg_fm

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))


rng = np.random.default_rng(1)
DT = 0.1
t5 = np.arange(0.0, 5.0 + 1e-9, DT)

# 1. a slow ramp is TREND, not jitter (the 2026-09-13 mix-up)
z = 0.05 * t5 + rng.normal(0, 0.02, t5.size)
s = gg.window_stats(t5, z)
check("ramp 0.05 m/s: jitter ~ noise 0.02", abs(s["jitter"] - 0.02) < 0.008, f"jitter={s['jitter']:.4f}")
check("ramp 0.05 m/s: trend ~ 0.25 m over 5 s", abs(s["trend"] - 0.25) < 0.03, f"trend={s['trend']:.3f}")
check("ramp 0.05 m/s: slope ~ +0.05", abs(s["slope"] - 0.05) < 0.006, f"slope={s['slope']:+.4f}")
check("ramp: the OLD raw std already exceeds the noise by 3x", s["std"] > 3 * 0.02, f"raw std={s['std']:.4f}")

# 2. still + noise: no trend
z = 3.0 + rng.normal(0, 0.03, t5.size)
s = gg.window_stats(t5, z)
check("still: trend small", s["trend"] < 0.06, f"trend={s['trend']:.3f}")
check("still: jitter ~ 0.03", abs(s["jitter"] - 0.03) < 0.01, f"jitter={s['jitter']:.4f}")
check("still: mean kept", abs(s["mean"] - 3.0) < 0.03)

# 3. too few samples
check("window_stats None with 2 samples", gg.window_stats([0, 1], [0, 1]) is None)

# 4. the 2026-08-27 swing (+-5 m, 50 s period): no 5 s hold may pass
#    jitter < 0.08 and trend <= 0.2 (the takeoff_land defaults)
t = np.arange(0.0, 120.0, DT)
z = 5.0 * np.sin(2 * math.pi * t / 50.0) + rng.normal(0, 0.02, t.size)
run = best = 0.0
for i in range(int(5.0 / DT), t.size):
    w = gg.window_stats(t[i - int(5.0 / DT):i + 1], z[i - int(5.0 / DT):i + 1])
    if w["jitter"] < 0.08 and w["trend"] <= 0.2:
        run += DT
        best = max(best, run)
    else:
        run = 0.0
check("2026-08-27 swing: longest passing stretch < 5 s hold", best < 5.0, f"longest={best:.1f}s")

# 5. tail
samples = [(0.1 * i, float(i)) for i in range(100)]
ts, vs = gg.tail(samples, 1.0)
check("tail keeps the last 1.0 s", len(ts) in (10, 11) and vs[-1] == 99.0, f"n={len(ts)}")

# 6. change_over
still = [(0.1 * i, 130.0 + rng.normal(0, 0.03)) for i in range(300)]
d = gg.change_over(still, 20.0)
check("change_over still ~ 0", d is not None and abs(d) < 0.05, f"d={d}")
ramp = [(0.1 * i, 0.03 * 0.1 * i) for i in range(300)]
d = gg.change_over(ramp, 20.0)
check("change_over ramp 0.03 m/s over 20 s ~ 0.60 m", d is not None and abs(d - 0.60) < 0.07, f"d={d}")
check("change_over None when history too short", gg.change_over(ramp[:150], 20.0) is None)

# 7. EKF following a GPS wander vs a still barometer: divergence
tt = np.arange(0.0, 60.0, DT)
ekf = [(float(a), float(1.2 * math.sin(2 * math.pi * a / 60.0))) for a in tt]
baro = [(float(a), 130.0 + float(rng.normal(0, 0.03))) for a in tt]
worst = 0.0
for k in range(int(22 / DT), tt.size, 10):
    now = float(tt[k])
    de = gg.change_over(ekf[:k + 1], 20.0, now=now)
    db = gg.change_over(baro[:k + 1], 20.0, now=now)
    if de is not None and db is not None:
        worst = max(worst, abs(de - db))
check("GPS wander 1.2 m amplitude / 60 s: EKF-vs-baro diff > 0.5 m somewhere", worst > 0.5, f"max diff={worst:.2f}m")

# 8. effective_timeout
to, raised = gg.effective_timeout(45.0, 30.0, 3.0)
check("45 s timeout with 30 s window + 3 s hold is raised", raised and to >= 48.0, f"timeout={to}")
to, raised = gg.effective_timeout(60.0, 5.0, 5.0)
check("60 s timeout with 5 s window + 5 s hold is kept", (not raised) and to == 60.0)

# 9. the two copies are identical
with open(gg.__file__, "rb") as a, open(gg_fm.__file__, "rb") as b:
    same = a.read() == b.read()
check("takeoff_land/ground_gate.py == fm_deploy/ground_gate.py", same, f"{gg.__file__} | {gg_fm.__file__}")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
