#!/usr/bin/env python3
"""Offline tests for BaroAltitudeEstimator / BaroZPublisher (no ROS spin).

2026-09-14 BAROSLOW revision: EKF altitude + slow, bounded barometric drift
correction (see baro_altitude.py). Replaces the 2026-09-13 tests of the
barometer-in-the-loop version (kept as offline_test_estimator.py.bak-BAROSLOW-*).

2026-09-14 NANGUARD (night): section 11 checks that non-finite values never
reach the correction or the published setpoint.

Run with the system python under the ROS env:
    /usr/bin/python3 offline_test_estimator.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser("~/drone_ws_jeremy/src/takeoff_land_barometer"))
import takeoff_land_barometer.baro_altitude as ba  # noqa: E402
from takeoff_land_barometer.baro_altitude import BaroAltitudeEstimator, BaroZPublisher  # noqa: E402
from mavros_msgs.msg import Altitude, PositionTarget  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + ("  " + detail if detail else ""))


class Clock:
    """Monkey-patchable time.time for deterministic tests."""
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


H0 = 130.0
Z0 = -6.0                     # EKF z on the ground (2026-09-13 style offset)
rng = np.random.default_rng(1)


def make_est(clock, **kw):
    ba.time.time = clock            # module-level patch (ba.time is the stdlib module)
    ekf = {"z": Z0, "vz": 0.0}
    est = BaroAltitudeEstimator(None, lambda: ekf["z"], get_ekf_vz=lambda: ekf["vz"], **kw)
    return est, ekf


def feed(est, h, clock, dt=0.1):
    m = Altitude()
    m.monotonic = float(h)
    clock.t += dt
    est.cb_altitude(m)


def ground_ref(est, clock):
    for _ in range(100):                   # 10 s on the ground, noise 0.085 RMS
        feed(est, H0 + rng.normal(0, 0.085), clock)
    st = est.window_stats(5.0)
    est.set_ground(st["mean"], Z0)
    return st


def hover(**kw):
    """Estimator after the ground reference, EKF and barometer both at 2.0 m,
    6 s of steady hover (past freeze_hold_s)."""
    ck = Clock()
    e, ekf = make_est(ck, **kw)
    ground_ref(e, ck)
    ekf["z"] = Z0 + 2.0
    for _ in range(60):
        feed(e, H0 + 2.0 + rng.normal(0, 0.085), ck)
        e.altitude()
    return e, ekf, ck


# ── 1. defaults, ground reference, setpoint law ─────────────────────────────
clock = Clock()
est, ekf = make_est(clock)
check("defaults: gain 0.3, tau 8 s, raw_tau 1 s, freeze 0.15 m/s + 3 s, clamp 1.5 m",
      (est.gain, est.tau, est.raw_tau, est.freeze_vz, est.freeze_hold, est.max_cmd_off)
      == (0.3, 8.0, 1.0, 0.15, 3.0, 1.5))
st = ground_ref(est, clock)
check("ground window: filtered std small (raw low-pass 1 s, gate unchanged)", st["std"] < 0.05,
      f"std={st['std']:.3f} spread={st['spread']:.3f} raw_std={st['raw_std']:.3f}")
alt, mode = est.altitude()
check("on the ground: alt 0, EKF-LOCK, correction 0",
      abs(alt) < 1e-9 and mode == "EKF-LOCK" and est.corr == 0.0, f"alt={alt:.3f} mode={mode} corr={est.corr}")
zsp = est.z_setpoint(2.0)
check("z_setpoint = z_ground + alt_target + corr", abs(zsp - (Z0 + 2.0)) < 1e-9, f"zsp={zsp:.3f}")

# ── 2. climb: barometer 2 m too high above 1 m -> correction stays frozen ────
modes, max_corr, true_alt = set(), 0.0, 0.0
for _ in range(50):                        # 5 s at 0.4 m/s -> 2.0 m
    true_alt = min(2.0, true_alt + 0.04)
    ekf["z"], ekf["vz"] = Z0 + true_alt, 0.4
    feed(est, H0 + true_alt + (2.0 if true_alt > 1.0 else 0.0) + rng.normal(0, 0.085), clock)
    a, m = est.altitude()
    modes.add(m)
    max_corr = max(max_corr, abs(est.corr))
check("climb: only EKF-LOCK / HOLD, correction never moves",
      modes <= {"EKF-LOCK", "HOLD"} and max_corr == 0.0, f"modes={sorted(modes)} max|corr|={max_corr:.3f}")
check("climb: altitude = EKF altitude (ignores the +2 m barometer error)", abs(a - 2.0) < 1e-9, f"alt={a:.3f}")
ekf["vz"] = 0.0
held = []
for _ in range(25):                        # 2.5 s after the climb, barometer still wrong
    feed(est, H0 + 4.0 + rng.normal(0, 0.085), clock)
    held.append(est.altitude()[1])
check("HOLD for freeze_hold_s (3 s) after the vertical motion",
      set(held) == {"HOLD"} and est.corr == 0.0, f"{set(held)} corr={est.corr}")
for _ in range(10):
    feed(est, H0 + 4.0 + rng.normal(0, 0.085), clock)
    m = est.altitude()[1]
check("after the hold time: BARO", m == "BARO", f"mode={m}")

# ── 3. hover: barometer 2.5 m too high for 12 s (the 2026-09-14 flights) ─────
e, h, ck = hover()
check("steady hover, sensors agree: BARO, |corr| < 0.05",
      e.mode == "BARO" and abs(e.corr) < 0.05, f"mode={e.mode} corr={e.corr:.3f}")
corrs = []
for _ in range(120):
    feed(e, H0 + 2.0 + 2.5 + rng.normal(0, 0.085), ck)
    e.altitude()
    corrs.append(e.corr)
peak = min(corrs)
bound = 0.3 * 2.5 * (1.0 - math.exp(-12.0 / 8.0))
check("12 s of +2.5 m barometer error: |corr| <= gain*2.5*(1-exp(-12/8)) = 0.58 m",
      -bound - 0.05 <= peak <= -0.35, f"peak corr={peak:.3f} bound={bound:.3f}")
for _ in range(400):
    feed(e, H0 + 2.0 + rng.normal(0, 0.085), ck)
    e.altitude()
check("40 s after the error is gone the correction has decayed (|corr| < 0.05)",
      abs(e.corr) < 0.05, f"corr={e.corr:.3f}")
e1, h1, ck1 = hover(gain=1.0, tau_s=1.0)
for _ in range(120):
    feed(e1, H0 + 2.0 + 2.5 + rng.normal(0, 0.085), ck1)
    e1.altitude()
check("same error, gain 1.0 / tau 1 s (fast, like the first version): corr clamped at -1.5",
      e1.corr <= -1.45, f"corr={e1.corr:.3f}")

# ── 4. slow GPS drift in the hover: EKF +1.2 m over 60 s, barometer steady ───
lag = 0.02 * 8.0
for g, tol in ((0.3, 0.06), (1.0, 0.10)):
    e, h, ck = hover(gain=g)
    for i in range(600):
        h["z"] = Z0 + 2.0 + 0.002 * (i + 1)
        feed(e, H0 + 2.0 + rng.normal(0, 0.085), ck)
        a, _ = e.altitude()
    exp_corr = g * (1.2 - lag)
    check(f"drift +1.2 m/60 s, gain {g}: corr ~ gain*(drift - rate*tau) = {exp_corr:.2f}",
          abs(e.corr - exp_corr) < tol, f"corr={e.corr:.3f}")
    check(f"drift, gain {g}: altitude = EKF altitude - corr", abs(a - (3.2 - e.corr)) < 1e-6, f"alt={a:.3f}")

# ── 5. clamp: huge EKF offset, gain 1.0 -> corr stops at max_cmd_offset ──────
e, h, ck = hover(gain=1.0)
h["z"] = Z0 + 2.0 + 6.0
for _ in range(600):
    feed(e, H0 + 2.0 + rng.normal(0, 0.085), ck)
    e.altitude()
check("|corr| clamped at max_cmd_offset 1.5 m", abs(e.corr - 1.5) < 1e-9,
      f"corr={e.corr:.3f} drift_est={e.drift_est:.2f}")

# ── 6. stale barometer: correction frozen, EKF motion tracked ───────────────
e, h, ck = hover(gain=1.0)
for i in range(100):
    h["z"] = Z0 + 2.0 + 0.01 * (i + 1)
    feed(e, H0 + 2.0 + rng.normal(0, 0.085), ck)
    e.altitude()
c0 = e.corr
ck.t += 2.0
h["z"] += 1.0
a, m = e.altitude()
check("no sample for 2 s -> STALE, correction frozen", m == "STALE" and e.corr == c0,
      f"mode={m} corr {c0:.3f} -> {e.corr:.3f}")
check("STALE: altitude follows the EKF", abs(a - ((h["z"] - Z0) - c0)) < 1e-9, f"alt={a:.3f}")
check("stale_for reports the gap", e.stale_for() > 1.9, f"{e.stale_for():.2f}")

# ── 7. descent at 0.3 m/s with a barometer error: frozen, continuous ────────
e, h, ck = hover(gain=1.0)
for i in range(200):
    h["z"] = Z0 + 2.0 + 0.005 * (i + 1)          # +1 m EKF drift -> some correction
    feed(e, H0 + 2.0 + rng.normal(0, 0.085), ck)
    e.altitude()
c0 = e.corr
modes, prev, max_step = set(), None, 0.0
z = h["z"]
for _ in range(100):                             # 10 s at 0.3 m/s
    z -= 0.03
    h["z"], h["vz"] = z, -0.3
    feed(e, H0 + (z - Z0) - 1.0 + rng.normal(0, 0.085), ck)   # barometer 1 m LOW
    a, m = e.altitude()
    modes.add(m)
    if prev is not None:
        max_step = max(max_step, abs(a - prev))
    prev = a
check("descent: correction frozen (HOLD / EKF-LOCK)", modes <= {"HOLD", "EKF-LOCK"} and e.corr == c0 and c0 > 0.3,
      f"modes={sorted(modes)} corr {c0:.3f} -> {e.corr:.3f}")
check("descent: altitude continuous (step <= 0.031 m per 0.1 s)", max_step <= 0.031, f"max step={max_step:.4f}")

# ── 8. glitch rejection (unchanged) ─────────────────────────────────────────
c2 = Clock()
est2, _ = make_est(c2)
for _ in range(50):
    feed(est2, 100.0, c2)
feed(est2, 105.0, c2)
check("single outlier rejected", abs(est2._h_filt - 100.0) < 0.01, f"filt={est2._h_filt:.3f} glitches={est2._n_glitch}")
for _ in range(5):
    feed(est2, 105.0, c2)
check("persistent step accepted after 3 samples", est2._h_filt > 100.5, f"filt={est2._h_filt:.3f}")


# ── 9. BaroZPublisher ───────────────────────────────────────────────────────
class FakeNode:
    pass


class FakePub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


c3 = Clock()
ba.time.time = c3
hold3 = {"z": 5.0, "vz": 0.0}
est3 = BaroAltitudeEstimator(None, lambda: hold3["z"], get_ekf_vz=lambda: hold3["vz"], gain=1.0, tau_s=0.5)
node = FakeNode()
node._baro = est3
node._ground_z = 5.0
pub = BaroZPublisher(FakePub(), node)
m = PositionTarget(); m.type_mask = PositionTarget.IGNORE_VX; m.position.z = 7.0
pub.publish(m)
check("before the reference: passthrough", pub._real.msgs[-1].position.z == 7.0)
for _ in range(30):
    feed(est3, 50.0, c3)
est3.set_ground(50.0, 5.0)
m = PositionTarget(); m.type_mask = PositionTarget.IGNORE_VX; m.position.z = 7.0     # nominal = ground_z + 2
pub.publish(m)
check("on the ground: sent = nominal (corr 0)", abs(pub._real.msgs[-1].position.z - 7.0) < 1e-9,
      f"sent {pub._real.msgs[-1].position.z:.3f}")
hold3["z"] = 7.8                                  # hover: EKF 0.8 m above the barometer
for _ in range(80):                               # 8 s: past the hold time, tau 0.5 s
    feed(est3, 52.0, c3)
    est3.altitude()
m = PositionTarget(); m.type_mask = PositionTarget.IGNORE_VX; m.position.z = 7.0
pub.publish(m)
sent = pub._real.msgs[-1].position.z
alt, mode = est3.altitude()
check("BARO: EKF 0.8 m above the barometer -> sent = nominal + 0.8, altitude 2.0",
      mode == "BARO" and abs(sent - 7.8) < 0.03 and abs(alt - 2.0) < 0.03,
      f"mode={mode} sent={sent:.3f} alt={alt:.3f}")
m = PositionTarget(); m.type_mask = PositionTarget.IGNORE_PZ | PositionTarget.IGNORE_VX; m.position.z = 7.0
pub.publish(m)
check("IGNORE_PZ messages untouched", pub._real.msgs[-1].position.z == 7.0)
check("rewrite counter (2 rewritten)", pub.n_rewritten == 2, f"n={pub.n_rewritten}")


# ── 10. closed-loop simulation (plant as offline_fake_px4) ──────────────────
def transient(amp=2.5, delay=8.0, rise=2.0, hold=12.0, fall=6.0):
    def f(ta):
        s = ta - delay
        if s <= 0.0:
            return 0.0
        if s < rise:
            return amp * s / rise
        if s < rise + hold:
            return amp
        if s < rise + hold + fall:
            return amp * (1.0 - (s - rise - hold) / fall)
        return 0.0
    return f


def simulate(gain=0.3, tau=8.0, drift_rate=0.0, jump_t=None, jump_m=0.0, baro_err=None,
             dur=70.0, target=2.0, seed=3):
    """PX4 position loop P=1/s on the EKF z, |vz| <= 0.5 m/s, 0.3 s lag.
    EKF z = true + bias; baro = true + ground effect + error + N(0, 0.085) @10 Hz.
    Returns (trace, max |true - target| after 15 s, min true altitude after 15 s)."""
    ck = Clock()
    ba.time.time = ck
    r = np.random.default_rng(seed)
    z_true, vz, bias = 0.0, 0.0, Z0
    ekf = {"z": bias, "vz": 0.0}
    e = BaroAltitudeEstimator(None, lambda: ekf["z"], get_ekf_vz=lambda: ekf["vz"],
                              gain=gain, tau_s=tau, ground_effect_alt=1.0)
    for _ in range(100):
        feed(e, H0 + r.normal(0, 0.085), ck)
    e.set_ground(e.window_stats(5.0)["mean"], bias)
    dt, t, next_baro, t_air = 0.02, 0.0, 0.0, None
    trace = []
    while t < dur:
        if jump_t is not None and abs(t - jump_t) < dt / 2:
            bias += jump_m
        bias += drift_rate * dt
        ekf["z"], ekf["vz"] = z_true + bias, vz
        if t_air is None and z_true > 0.3:
            t_air = t
        if t >= next_baro:
            ge = -0.3 * max(0.0, 1.0 - z_true / 0.8)
            be = baro_err(t - t_air) if (baro_err is not None and t_air is not None) else 0.0
            msg = Altitude()
            msg.monotonic = H0 + z_true + ge + be + r.normal(0, 0.085)
            e.cb_altitude(msg)
            next_baro += 0.1
        zsp = e.z_setpoint(target)
        vz_cmd = max(-0.5, min(0.5, 1.0 * (zsp - ekf["z"])))
        vz += (vz_cmd - vz) * dt / 0.3
        z_true = max(0.0, z_true + vz * dt)
        ck.t += dt
        t += dt
        trace.append((t, z_true, ekf["z"], e.last_alt, e.corr))
    tr = np.array(trace)
    s = tr[tr[:, 0] > 15.0]
    return tr, float(np.abs(s[:, 1] - target).max()), float(s[:, 1].min())


tr, err, zmin = simulate()
check("sim nominal: hover error < 0.15 m", err < 0.15, f"max|err|={err:.3f}")
t_reach = tr[np.argmax(tr[:, 1] > 1.85), 0]
check("sim: reaches 1.85 m within 8 s (the correction no longer slows the climb)", t_reach < 8.0, f"t={t_reach:.1f}s")
tr, err, zmin_slow = simulate(baro_err=transient(), dur=60.0)
check("sim: barometer +2.5 m for 12 s in the hover -> dip < 0.75 m (gain 0.3, tau 8 s)",
      2.0 - zmin_slow < 0.75, f"min true alt={zmin_slow:.2f} (target 2.0)")
tr, err, zmin_fast = simulate(gain=1.0, tau=1.0, baro_err=transient(), dur=60.0)
check("sim: same error, fast full correction (gain 1, tau 1 s) dips at least 0.3 m deeper",
      zmin_fast < zmin_slow - 0.3, f"min true alt fast={zmin_fast:.2f} slow={zmin_slow:.2f}")
tr, err, zmin = simulate(drift_rate=-0.025)
check("sim: EKF drift -1.75 m/70 s, gain 0.3 -> ~70 % of the drift remains (0.9-1.5 m, documented)",
      0.9 < err < 1.5, f"max|err|={err:.3f}")
tr, err, zmin = simulate(gain=1.0, drift_rate=-0.025)
check("sim: same drift, gain 1.0 -> error < 0.35 m", err < 0.35, f"max|err|={err:.3f}")
tr, err, zmin = simulate(jump_t=30.0, jump_m=+1.5)
check("sim: +1.5 m EKF jump in the hover moves the drone like takeoff_land (> 1.0 m, documented)",
      err > 1.0, f"max|err|={err:.3f}")

# ── 11. NANGUARD (2026-09-14 night): invalid values never reach the setpoint ─
e, h, ck = hover()
for _ in range(80):                                  # build a real correction first
    h["z"] = Z0 + 2.0 + 0.8
    feed(e, H0 + 2.0 + rng.normal(0, 0.085), ck)
    e.altitude()
c0 = e.corr
h["z"] = float("nan")
feed(e, H0 + 2.0, ck)
a, m = e.altitude()
check("NANGUARD: EKF z NaN -> mode INVALID, altitude NaN, correction frozen and finite",
      m == "INVALID" and math.isnan(a) and e.corr == c0 and math.isfinite(e.corr) and abs(c0) > 0.05,
      f"mode={m} alt={a} corr {c0:.3f} -> {e.corr}")
zsp = e.z_setpoint(2.0)
check("NANGUARD: z_setpoint stays finite (= z_ground + target + frozen corr)",
      math.isfinite(zsp) and abs(zsp - (Z0 + 2.0 + c0)) < 1e-9, f"zsp={zsp}")
for _ in range(15):
    feed(e, H0 + 2.0, ck)
    e.altitude()
check("NANGUARD: invalid_for() counts the invalid time", e.invalid_for() > 1.0, f"{e.invalid_for():.2f}s")


class _Mix(ba.BaroHoldMixin):
    pass


mx = _Mix()
mx._baro, mx._baro_stale_abort_s = e, 0.0            # stale abort disabled on purpose
prob = mx._baro_health_problem()
check("NANGUARD: health check aborts on a non-finite EKF z (even with the stale abort off)",
      prob is not None and "NOT FINITE" in prob, f"{prob}")
h["z"] = Z0 + 2.8
feed(e, H0 + 2.0, ck)
a, m = e.altitude()
check("NANGUARD: valid EKF z again -> leaves INVALID, invalid_for 0, health OK",
      m != "INVALID" and math.isfinite(a) and e.invalid_for() == 0.0 and mx._baro_health_problem() is None,
      f"mode={m} alt={a:.3f}")

for g in (0.3, 0.0):
    e, h, ck = hover(gain=g)
    c_before = e.corr
    e.drift_est = float("nan")                       # the state reproduced in the review
    feed(e, H0 + 2.0 + rng.normal(0, 0.085), ck)
    e.altitude()
    check(f"NANGUARD: drift_est NaN, gain {g}: corr stays finite, not +1.5 (old code: +1.5)",
          math.isfinite(e.corr) and abs(e.corr - c_before) < 0.05 and math.isfinite(e.drift_est),
          f"corr {c_before:.3f} -> {e.corr:.3f} drift_est={e.drift_est}")

e, h, ck = hover()
h["vz"] = float("nan")
modes = set()
for _ in range(30):                                  # 3 s, barometer 2.5 m too high
    feed(e, H0 + 2.0 + 2.5 + rng.normal(0, 0.085), ck)
    modes.add(e.altitude()[1])
check("NANGUARD: EKF vz NaN counts as motion -> HOLD, correction does not move",
      modes == {"HOLD"} and abs(e.corr) < 0.05, f"modes={sorted(modes)} corr={e.corr:.3f}")

ck5 = Clock()
e5, ekf5 = make_est(ck5)


def _no_vz():
    raise RuntimeError("no velocity")


e5._get_ekf_vz = _no_vz
ground_ref(e5, ck5)
ekf5["z"] = Z0 + 2.0
ms = set()
for _ in range(60):
    feed(e5, H0 + 2.0 + 2.5, ck5)
    ms.add(e5.altitude()[1])
check("NANGUARD: EKF vz getter raising -> HOLD the whole time, corr 0",
      ms == {"HOLD"} and e5.corr == 0.0, f"modes={sorted(ms)} corr={e5.corr}")

ck6 = Clock()
e6, _ = make_est(ck6)
for _ in range(30):
    feed(e6, H0, ck6)
ok_nan = e6.set_ground(float("nan"), Z0)
ok_inf = e6.set_ground(H0, float("inf"))
check("NANGUARD: set_ground refuses non-finite references (returns False, not ready)",
      ok_nan is False and ok_inf is False and not e6.ready, f"{ok_nan} {ok_inf} ready={e6.ready}")
check("NANGUARD: set_ground with finite values returns True", e6.set_ground(H0, Z0) is True and e6.ready)

node7 = FakeNode()
node7._baro = e6
node7._ground_z = float("nan")                       # a broken nominal frame
pub7 = BaroZPublisher(FakePub(), node7)
m = PositionTarget(); m.type_mask = PositionTarget.IGNORE_VX; m.position.z = 7.0
pub7.publish(m)
check("NANGUARD: publisher never sends a non-finite z (keeps the nominal)",
      pub7._real.msgs[-1].position.z == 7.0 and pub7.n_nonfinite == 1 and pub7.n_rewritten == 0,
      f"sent={pub7._real.msgs[-1].position.z} nonfinite={pub7.n_nonfinite}")


# ── 12. PX4HGT (2026-09-14 night): gain from the PX4 height source ─────────
import time as _time                                  # noqa: E402
S = ba
check("PX4HGT: 1/7/1 -> GNSS, no note", S.px4_height_source(1, 7, 1) == ("GNSS", ""))
src, note = S.px4_height_source(0, 5, 1)
check("PX4HGT: 0/5/1 (2026-09-14 23:08) -> BARO, no note", src == "BARO" and note == "", f"{src} {note}")
src, note = S.px4_height_source(0, 7, 1)
check("PX4HGT: 0/7/1 -> GNSS with a note (GPS altitude fusion still on, 2026-09-13)",
      src == "GNSS" and "GPS altitude fusion is ON" in note, f"{src} | {note}")
src, note = S.px4_height_source(1, 5, 1)
check("PX4HGT: 1/5/1 -> BARO with a note (fallback)", src == "BARO" and "falls back" in note, f"{src} | {note}")
check("PX4HGT: 0/5/0 -> OTHER", S.px4_height_source(0, 5, 0)[0] == "OTHER")
check("PX4HGT: unreadable -> UNKNOWN", S.px4_height_source(None, 5, 1)[0] == "UNKNOWN")
check("PX4HGT: gains GNSS 0.3 / BARO 0.0 / OTHER 0 / UNKNOWN 0",
      (S.gain_for_source("GNSS", 0.3, 0.0), S.gain_for_source("BARO", 0.3, 0.0),
       S.gain_for_source("OTHER", 0.3, 0.2), S.gain_for_source("UNKNOWN", 0.3, 0.2)) == (0.3, 0.0, 0.0, 0.0))
check("PX4HGT: baro_gain_px4_baro is honoured when set", S.gain_for_source("BARO", 0.3, 0.2) == 0.2)

ck8 = Clock()
e8, _ = make_est(ck8, gain=0.0)
ba.time.time = _time.perf_counter                     # the resolver loops on real time
check("PX4HGT: set_gain applies finite values, ignores NaN, floors at 0",
      e8.set_gain(0.3) == 0.3 and e8.set_gain(float("nan")) == 0.3 and e8.set_gain(-1.0) == 0.0)


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, m):
        self.lines.append(("I", m))

    def warn(self, m):
        self.lines.append(("W", m))


class _Host(ba.BaroHoldMixin):
    def __init__(self, est, px4, check=True, timeout=0.3):
        self._baro, self._px4, self._log = est, px4, _Log()
        self._baro_tag, self._baro_px4_check, self._baro_px4_timeout = "[BARO]", check, timeout
        self._baro_px4_retry_s = 0.0
        self._baro_gain_gnss, self._baro_gain_px4_baro = 0.3, 0.0
        self._baro_px4_source = self._baro_px4_values = None

    def get_logger(self):
        return self._log

    def _baro_cancelled(self):
        return False

    def _get_px4_param_int(self, name, timeout=5.0):
        return self._px4.get(name)


for px4, want_src, want_gain in (({"EKF2_HGT_REF": 0, "EKF2_GPS_CTRL": 5, "EKF2_BARO_CTRL": 1}, "BARO", 0.0),
                                 ({"EKF2_HGT_REF": 1, "EKF2_GPS_CTRL": 7, "EKF2_BARO_CTRL": 1}, "GNSS", 0.3),
                                 ({}, "UNKNOWN", 0.0)):
    hst = _Host(e8, px4)
    e8.set_gain(0.77)
    hst._baro_resolve_px4_height_source()
    check(f"PX4HGT: resolver {px4 or 'no params'} -> {want_src}, gain {want_gain}",
          hst._baro_px4_source == want_src and e8.gain == want_gain,
          f"source={hst._baro_px4_source} gain={e8.gain} log={hst._log.lines[-1][1][:90]}")
hst = _Host(e8, {"EKF2_HGT_REF": 0, "EKF2_GPS_CTRL": 5, "EKF2_BARO_CTRL": 1}, check=False)
hst._baro_resolve_px4_height_source()
check("PX4HGT: baro_px4_check:=false -> fixed baro_gain even with PX4 on the barometer",
      hst._baro_px4_source == "CHECK-OFF" and e8.gain == 0.3, f"source={hst._baro_px4_source} gain={e8.gain}")

# why the correction must be off with PX4 on the barometer: the EKF follows a
# +1.5 m barometer error with a 3 s lag, a 0.3 gain pushes the setpoint DOWN
e9, h9, ck9 = hover(gain=0.3)
lagged, corrs = 0.0, []
for i in range(150):                                  # 15 s
    berr = min(1.5, 0.075 * (i + 1))                  # 1.5 m within 2 s
    lagged += (berr - lagged) * 0.1 / 3.0
    h9["z"] = Z0 + 2.0 + lagged
    feed(e9, H0 + 2.0 + berr + rng.normal(0, 0.085), ck9)
    e9.altitude()
    corrs.append(e9.corr)
check("PX4HGT: PX4 on the barometer + gain 0.3 -> setpoint pushed down while the EKF lags "
      "(the barometer error counted twice)", min(corrs) < -0.02, f"min corr={min(corrs):.3f} m")

n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
sys.exit(1 if n_fail else 0)
