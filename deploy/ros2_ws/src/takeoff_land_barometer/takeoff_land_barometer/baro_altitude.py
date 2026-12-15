#!/usr/bin/env python3
"""
baro_altitude.py
==================================================================
BAROMETRIC ALTITUDE CORRECTION for the OFFBOARD flight programs
(2026-09-13, revised 2026-09-14 after the first real flights — see REVISION).

WHY THIS EXISTS
    The EKF height on this drone follows the GPS (EKF2_HGT_REF = 1). On
    2026-09-13 the GPS height wandered 1.2-3.6 m peak-to-peak while the
    drone sat on the ground, and during the 15:05 fm_deploy flight the
    drone lost ~0.9 m of physical altitude in 40 s while the EKF insisted it
    was still at the target (PX4 holds the EKF z, so the drone physically
    follows every GPS wander). Nothing on the companion computer can fix
    the estimator itself, but the programs can correct the setpoints they
    send with the barometer.

REVISION 2026-09-14 (drone_ws_jeremy) — why the first version was replaced
    The first version closed the whole altitude loop on the barometer:

        z_setpoint = z_ekf + gain * (alt_target - alt_baro)    gain 0.7, 1 s low-pass

    Five real flights on 2026-09-14 (ULog 100-104; reference = integrated
    GPS Doppler vertical velocity) showed that IN THE AIR this barometer is
    the worse source over short horizons:
      - after the climb it read 1.5-2.9 m too HIGH for 10-25 s (propeller
        airflow around the Pixhawk is the suspected cause, not verified);
        the loop pushed the drone down to 0.14-0.48 m above the take-off
        point (ULog 100, 101, 102);
      - error vs the reference after removing a 10 s moving average:
        barometer 0.17-0.54 m std, GPS height 0.03-0.10 m; the drone really
        moved up and down 1.0-1.9 m peak-to-peak, led by the loop's own
        correction by 2-3 s.
    On the ground the barometer is still the better source (the GPS height
    moved 6-9 m within a minute when the GPS was poor), and in flight the GPS
    height still drifted 0.6-1.6 m over a 40-90 s flight. So the barometer is
    now used ONLY as a slow, bounded correction of the EKF drift:

        drift_raw = (z_ekf - z_ground) - alt_baro            EKF above baro -> +
        drift_est = low-pass(drift_raw, tau_s), updated only when steady in
                    the air (mode BARO), frozen otherwise
        corr      = clamp(gain * drift_est, +-max_cmd_offset)
        altitude  = (z_ekf - z_ground) - corr
        z_setpoint(alt_target) = z_ground + alt_target + corr

    PX4 tracks the nominal EKF-frame setpoint at its own speed (takeoff,
    descent and the planner's trajectory are not slowed down); fast motion
    and the short-term altitude come from the EKF; the barometer can move the
    setpoint by at most max_cmd_offset, no faster than tau_s allows, and not
    at all while climbing or descending. Replay of the 2026-09-14 recordings
    (true-altitude error RMS / worst): first version 0.75 / 2.27 m, EKF only
    0.81 / 1.61 m, this revision gain 0.3: 0.73 / 1.45 m, gain 1.0:
    0.59 / 1.45 m. Re-referencing the barometer at hover start was tried in
    the replay and made it worse (0.74-0.78 / 1.62-1.65 m) because the
    airflow error lasts well into the hover — not implemented.

    Modes (shown on the status line):
      EKF-LOCK  estimate below ground_effect_alt: correction frozen (ground
                effect; the first/last metre behave like takeoff_land)
      HOLD      |EKF vz| > freeze_vz, and for freeze_hold_s after: frozen
      BARO      steady in the air: drift_est updated with tau_s
      STALE     no barometer sample for stale_s: frozen
      INVALID   EKF z not finite: correction frozen, altitude NaN

NANGUARD 2026-09-14 (night, drone_ws_jeremy) - invalid-value handling
    A code review (Codex) found that a non-finite drift_est made
    max(-1.5, min(1.5, gain * nan)) return +1.5 m (also with gain 0), and that
    a missing / non-finite EKF vz never froze the correction. Now:
      - set_ground() refuses non-finite references (returns False);
      - a non-finite EKF z -> mode INVALID, correction frozen, altitude NaN;
        _baro_health_problem() aborts once that lasts longer than stale_s;
      - a missing / non-finite EKF vz counts as vertical motion (HOLD);
      - drift_est is only updated with finite values and corr always stays
        finite (a non-finite drift_est is re-derived from corr);
      - BaroZPublisher never publishes a non-finite z (keeps the nominal);
      - the ground gate skips non-finite EKF z samples.

PX4HGT 2026-09-14 (night, drone_ws_jeremy) - which height does PX4 fly on?
    On 2026-09-14 ~23:08 the PX4 height source was switched to the barometer
    (EKF2_HGT_REF 0 + EKF2_GPS_CTRL 5, GPS altitude fusion off). Then the EKF
    z already follows the barometer, "EKF - barometer" is no longer GPS drift,
    and the correction would add the barometer's error a second time while
    the EKF lags behind it. During the ground reference wait the node now
    reads EKF2_HGT_REF / EKF2_GPS_CTRL / EKF2_BARO_CTRL through MAVROS
    (baro_px4_check, default true) and picks the gain:
      GPS altitude fusion ON (bit 1 of EKF2_GPS_CTRL)  -> GNSS    -> baro_gain (0.3)
      OFF and EKF2_BARO_CTRL 1                         -> BARO    -> baro_gain_px4_baro (0.0)
      OFF and EKF2_BARO_CTRL 0                         -> OTHER   -> 0.0
      not readable within baro_px4_check_timeout_s     -> UNKNOWN -> 0.0
    EKF2_HGT_REF alone does not decide it: with GPS altitude fusion still on,
    EKF2_HGT_REF 0 kept the EKF z on the GPS on 2026-09-13 (correlation +0.99).
    baro_px4_check:=false restores the fixed baro_gain (offline tests).

WHAT IT CAN AND CANNOT DO
    - Corrects slow GPS-height drift in the POSITION setpoint, partially
      (gain) and with a lag (about drift rate x tau_s).
    - A sudden GPS jump in z_ekf moves the drone like takeoff_land does
      until the correction catches up; the altitude estimate shows the jump,
      so max_alt_error may abort and land. (The first version hid jumps, at
      the price of following every barometer error.)
    - It cannot remove GPS noise from PX4's own VERTICAL VELOCITY estimate
      (the EKF fuses GPS velocity); the pre-flight gate still refuses a
      wildly jittering EKF.
    - Barometers drift with weather (slowly), with temperature (Pixhawk
      warm-up: about -3.5 m in the first 2 minutes after boot on this
      board, measured 2026-09-13) and read LOW under propeller downwash
      close to the ground (ground effect). The ground reference is taken ON
      THE GROUND right before arming, after the warm-up/settle gate.
    - Measured on this drone (2026-09-13 22:4x, indoors): /mavros/altitude
      arrives at 10 Hz, the raw barometric altitude has ~0.085 m RMS white
      noise. The raw value is low-passed with raw_tau_s (1 s, used by the
      pre-flight gate); the in-flight correction adds tau_s on top.

SIGNALS
    /mavros/altitude .monotonic  = PX4 vehicle_air_data.baro_alt_meter,
                                   the pure barometric altitude (NOT the
                                   EKF). .amsl/.local/.relative are EKF.
    EKF z / vz                   = /px4/sensors local_z / vel_z (the same
                                   values the existing nodes fly on).

This module is deliberately free of any mission logic. BaroHoldMixin
plugs it into TakeoffLandNode / ForwardMoveNode / FMInferenceRealNode
by (1) wrapping the setpoint publisher so every PositionTarget gets its z
re-computed, (2) replacing the pre-flight ground-reference wait, and
(3) providing altitude/sanity helpers. The mission sequences themselves
are inherited unchanged from the original packages.
"""
import collections
import math
import threading
import time

import numpy as np
from mavros_msgs.msg import Altitude, PositionTarget
from takeoff_land.ground_gate import (  # NEW (2026-09-14)
    effective_timeout, window_stats as fit_window)
from rclpy.qos import (QoSProfile, ReliabilityPolicy, HistoryPolicy,
                       DurabilityPolicy)

_ALT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST, depth=10,
    durability=DurabilityPolicy.VOLATILE)

# NEW (2026-09-14 PX4HGT): PX4 height source -> gain of the correction
PX4_HGT_GNSS, PX4_HGT_BARO, PX4_HGT_OTHER, PX4_HGT_UNKNOWN = "GNSS", "BARO", "OTHER", "UNKNOWN"


def px4_height_source(hgt_ref, gps_ctrl, baro_ctrl):
    """What the PX4 EKF height follows, from EKF2_HGT_REF / EKF2_GPS_CTRL /
    EKF2_BARO_CTRL. GPS altitude fusion (bit 1 of EKF2_GPS_CTRL) decides it:
    on 2026-09-13 EKF2_HGT_REF 0 with GPS altitude fusion still on kept the
    EKF z on the GPS (correlation +0.99). Returns (source, note)."""
    try:
        hgt_ref, gps_ctrl, baro_ctrl = int(hgt_ref), int(gps_ctrl), int(baro_ctrl)
    except (TypeError, ValueError):
        return PX4_HGT_UNKNOWN, "parameters not readable"
    if gps_ctrl & 0b10:
        note = "" if hgt_ref == 1 else (
            f"EKF2_HGT_REF={hgt_ref} but GPS altitude fusion is ON: the GPS "
            "height still dominates the EKF z")
        return PX4_HGT_GNSS, note
    if baro_ctrl == 1:
        note = "" if hgt_ref == 0 else (
            f"EKF2_HGT_REF={hgt_ref} with GPS altitude fusion OFF: PX4 falls "
            "back to the barometer")
        return PX4_HGT_BARO, note
    return PX4_HGT_OTHER, "neither GPS altitude nor barometer fusion is enabled"


def gain_for_source(source, gain_gnss, gain_px4_baro):
    """Correction gain for a PX4 height source (see px4_height_source)."""
    if source == PX4_HGT_GNSS:
        return max(0.0, float(gain_gnss))
    if source == PX4_HGT_BARO:
        return max(0.0, float(gain_px4_baro))
    return 0.0


class BaroAltitudeEstimator:
    """EKF altitude above the take-off point with a slow barometric drift
    correction, and the matching EKF-frame setpoint (2026-09-14 revision,
    see the module docstring).

    Thread-safe: fed from a ROS callback, read from the setpoint timer and
    from the mission thread.
    """

    MODE_EKF_LOCK = "EKF-LOCK"   # near the ground: correction frozen
    MODE_HOLD     = "HOLD"       # climbing / descending (+ hold time): frozen
    MODE_BARO     = "BARO"       # steady in the air: correction updated
    MODE_STALE    = "STALE"      # barometer stream stopped: frozen
    MODE_INVALID  = "INVALID"    # EKF z not finite: frozen (NEW 2026-09-14 NANGUARD)

    def __init__(self, node, get_ekf_z, *, gain=0.3, tau_s=8.0,
                 ground_effect_alt=1.0, blend_s=2.0, glitch_m=1.5,
                 stale_s=1.0, max_cmd_offset=1.5, get_ekf_vz=None,
                 freeze_vz=0.15, freeze_hold_s=3.0, raw_tau_s=1.0,
                 topic="/mavros/altitude"):
        self._node       = node
        self._get_ekf_z  = get_ekf_z
        self._get_ekf_vz = get_ekf_vz
        self.gain        = max(0.0, float(gain))
        self.tau         = max(0.05, float(tau_s))      # drift correction (2026-09-14)
        self.raw_tau     = max(0.05, float(raw_tau_s))  # raw barometer low-pass
        self.ge_alt      = float(ground_effect_alt)
        self.blend_s     = max(0.0, float(blend_s))     # unused since 2026-09-14
        self.glitch_m    = float(glitch_m)
        self.stale_s     = float(stale_s)
        self.max_cmd_off = float(max_cmd_offset)
        self.freeze_vz   = float(freeze_vz)
        self.freeze_hold = max(0.0, float(freeze_hold_s))

        self._lock = threading.Lock()
        # raw feed
        self._h_raw    = None    # last accepted raw barometric altitude (m)
        self._h_filt   = None    # low-passed (raw_tau)
        self._t_last   = None    # wall time of the last accepted sample
        self._n_msgs   = 0
        self._n_glitch = 0
        self._glitch_run = 0
        self._hist     = collections.deque(maxlen=1200)   # (t, raw, filt), 2 min @10 Hz
        # ground reference
        self.ready       = False
        self.h_ground    = None    # barometric altitude on the ground (filtered)
        self.z_ground    = None    # EKF z on the ground (same window)
        # correction state (2026-09-14)
        self.mode        = self.MODE_EKF_LOCK
        self.drift_est   = 0.0     # low-passed (EKF altitude - barometric altitude), m
        self.corr        = 0.0     # applied correction = clamp(gain * drift_est), m
        self._t_upd      = None    # wall time of the last altitude() evaluation
        self._t_motion   = 0.0     # last time |vz| > freeze_vz
        self.last_alt    = 0.0
        self.last_detail = ""
        self.n_mode_switch = 0
        self._t_invalid  = None    # NEW (NANGUARD): first time the EKF z was not finite

    # ── raw feed ──────────────────────────────────────────────────────────
    def cb_altitude(self, msg: Altitude):
        h = float(msg.monotonic)
        if not math.isfinite(h):
            return
        now = time.time()
        with self._lock:
            self._n_msgs += 1
            if self._h_filt is not None and self._t_last is not None:
                dt = now - self._t_last
                # Glitch rejection: a single sample far from the filtered
                # value is dropped; if it persists (a real step) it is
                # accepted after 3 samples so the filter can follow it.
                if abs(h - self._h_filt) > self.glitch_m and dt < self.stale_s:
                    self._glitch_run += 1
                    if self._glitch_run < 3:
                        self._n_glitch += 1
                        return
                self._glitch_run = 0
                a = 1.0 - math.exp(-max(0.0, dt) / self.raw_tau)
                self._h_filt += a * (h - self._h_filt)
            else:
                self._h_filt = h
            self._h_raw  = h
            self._t_last = now
            self._hist.append((now, h, self._h_filt))

    def stale_for(self):
        """Seconds since the last accepted barometer sample (inf if none)."""
        with self._lock:
            if self._t_last is None:
                return float("inf")
            return time.time() - self._t_last

    def invalid_for(self):
        """Seconds the EKF z has been non-finite (0 while valid).
        NEW (2026-09-14 NANGUARD); updated by altitude()."""
        with self._lock:
            if self._t_invalid is None:
                return 0.0
            return time.time() - self._t_invalid

    def rate_hz(self, window_s=5.0):
        with self._lock:
            if len(self._hist) < 2:
                return 0.0
            now = self._hist[-1][0]
            n = sum(1 for t, _, _ in self._hist if now - t <= window_s)
            return n / window_s

    def window_stats(self, window_s):
        """Stats of the FILTERED barometric altitude over the last window_s.
        Returns dict(n, mean, std, spread, raw_std) or None if too few."""
        with self._lock:
            if not self._hist:
                return None
            now = self._hist[-1][0]
            f = [flt for t, _, flt in self._hist if now - t <= window_s]
            r = [raw for t, raw, _ in self._hist if now - t <= window_s]
        if len(f) < 3:
            return None
        f = np.asarray(f); r = np.asarray(r)
        return {"n": int(len(f)), "mean": float(f.mean()), "std": float(f.std()),
                "spread": float(f.max() - f.min()), "raw_std": float(r.std())}

    def trend_stats(self, window_s):
        """Straight-line fit of the FILTERED barometric altitude over the last
        window_s (takeoff_land.ground_gate.window_stats), or None.
        NEW (2026-09-14): used by the pre-flight settle check."""
        with self._lock:
            if not self._hist:
                return None
            now = self._hist[-1][0]
            pts = [(t, flt) for t, _, flt in self._hist if now - t <= window_s]
        if len(pts) < 3:
            return None
        return fit_window([p[0] for p in pts], [p[1] for p in pts])

    # ── ground reference ──────────────────────────────────────────────────
    def set_ground(self, h_ground, z_ground):
        """Store the ground references. Returns False and changes nothing if
        either value is not finite (NEW 2026-09-14 NANGUARD)."""
        h_ground, z_ground = float(h_ground), float(z_ground)
        if not (math.isfinite(h_ground) and math.isfinite(z_ground)):
            return False
        with self._lock:
            self.h_ground   = h_ground
            self.z_ground   = z_ground
            self.mode       = self.MODE_EKF_LOCK
            self.drift_est  = 0.0
            self.corr       = 0.0
            self._t_upd     = None
            self._t_motion  = time.time()
            self._t_invalid = None
            self.ready      = True
        return True

    def set_gain(self, gain):
        """Change the correction gain (NEW 2026-09-14 PX4HGT; called on the
        ground, before the reference). A non-finite value is ignored.
        Returns the gain in use."""
        g = float(gain)
        with self._lock:
            if math.isfinite(g):
                self.gain = max(0.0, g)
            return self.gain

    # ── estimate ──────────────────────────────────────────────────────────
    def altitude(self):
        """Current altitude above the take-off point (m) and the mode used.

        altitude = (z_ekf - z_ground) - corr. The correction is updated
        (low-pass tau_s towards gain * (EKF altitude - barometric altitude))
        only in mode BARO; see the module docstring for the modes.
        """
        try:
            z_e = float(self._get_ekf_z())
        except Exception:
            z_e = float("nan")
        vz = None
        if self._get_ekf_vz is not None:
            try:
                vz = float(self._get_ekf_vz())
            except Exception:
                vz = None
        now = time.time()
        with self._lock:
            if not self.ready or self._h_filt is None:
                self.last_alt, self.last_detail = 0.0, "no reference"
                return 0.0, self.mode
            # NEW (2026-09-14 NANGUARD): a non-finite EKF z freezes everything;
            # the altitude is reported as NaN and _baro_health_problem() aborts
            # when it lasts longer than stale_s.
            if not math.isfinite(z_e):
                if self._t_invalid is None:
                    self._t_invalid = now
                self._t_upd = now
                if self.mode != self.MODE_INVALID:
                    self.mode = self.MODE_INVALID
                    self.n_mode_switch += 1
                self.last_alt = float("nan")
                self.last_detail = f"EKF z not finite ({z_e}), corr={self.corr:+.2f} frozen"
                return float("nan"), self.mode
            self._t_invalid = None
            ekf_rel = z_e - self.z_ground
            alt_b = self._h_filt - self.h_ground
            drift_raw = ekf_rel - alt_b
            if self._get_ekf_vz is not None:
                # NEW (NANGUARD): a missing / non-finite vz counts as motion
                if vz is None or not math.isfinite(vz) or abs(vz) > self.freeze_vz:
                    self._t_motion = now
            est = ekf_rel - self.corr
            if (now - self._t_last) > self.stale_s:
                mode = self.MODE_STALE
            elif est < self.ge_alt:
                mode = self.MODE_EKF_LOCK
            elif now - self._t_motion < self.freeze_hold:
                mode = self.MODE_HOLD
            else:
                mode = self.MODE_BARO
            if (mode == self.MODE_BARO and self._t_upd is not None
                    and math.isfinite(drift_raw)):
                dt = min(max(0.0, now - self._t_upd), 1.0)
                a = 1.0 - math.exp(-dt / self.tau)
                self.drift_est += a * (drift_raw - self.drift_est)
            self._t_upd = now
            if not math.isfinite(self.drift_est):
                # NEW (NANGUARD): a bad state must never reach the setpoint
                self.drift_est = self.corr / self.gain if self.gain > 0.0 else 0.0
            corr = self.gain * self.drift_est
            if math.isfinite(corr):
                self.corr = max(-self.max_cmd_off, min(self.max_cmd_off, corr))
            if mode != self.mode:
                self.mode = mode
                self.n_mode_switch += 1
            alt = ekf_rel - self.corr
            self.last_alt = float(alt)
            self.last_detail = (f"baro={alt_b:+.2f} ekf={ekf_rel:+.2f} "
                                f"drift={drift_raw:+.2f} corr={self.corr:+.2f}")
            return float(alt), self.mode

    def z_setpoint(self, alt_target):
        """EKF-frame z to command for alt_target (m above the take-off point):
        z_ground + alt_target + corr (2026-09-14)."""
        self.altitude()
        with self._lock:
            return float(self.z_ground) + float(alt_target) + self.corr

    def stats_line(self):
        with self._lock:
            n, g = self._n_msgs, self._n_glitch
        return (f"balt={self.last_alt:5.2f}m {self.mode} "
                f"[{self.last_detail}] baro {self.rate_hz():.0f}Hz "
                f"msgs={n} glitch={g}")


class BaroZPublisher:
    """Wraps the node's PositionTarget publisher: every message that carries
    a position z (IGNORE_PZ not set) gets its z converted from the NOMINAL
    EKF-frame value the mission code computed (ground_z + altitude) into the
    barometer-corrected setpoint. Messages published before the ground
    reference exists pass through unchanged. Nothing else is touched."""

    def __init__(self, real_pub, node):
        self._real = real_pub
        self._node = node
        self.n_rewritten = 0
        self.last_nominal = None
        self.last_sent = None
        self.n_nonfinite = 0      # NEW (NANGUARD): corrected z was not finite -> nominal kept

    def publish(self, msg):
        try:
            est = self._node._baro
            if (isinstance(msg, PositionTarget) and est.ready
                    and not (msg.type_mask & PositionTarget.IGNORE_PZ)):
                nominal = float(msg.position.z)
                alt_target = nominal - float(self._node._ground_z)
                z_new = float(est.z_setpoint(alt_target))
                if math.isfinite(z_new):          # NEW (2026-09-14 NANGUARD)
                    msg.position.z = z_new
                    self.n_rewritten += 1
                else:
                    self.n_nonfinite += 1         # keep the nominal z
                self.last_nominal, self.last_sent = nominal, msg.position.z
        except Exception:
            # never let a bookkeeping error stop the setpoint stream
            pass
        return self._real.publish(msg)

    def __getattr__(self, name):
        return getattr(self._real, name)


class BaroHoldMixin:
    """Mixin for the flight nodes. Put it FIRST in the base list so its
    methods override the originals:

        class TakeoffLandBaroNode(BaroHoldMixin, TakeoffLandNode): ...

    Call self._baro_init() at the end of __init__ (after the original
    constructor created the publisher and read its parameters).
    """

    # ── setup ──────────────────────────────────────────────────────────────
    def _baro_init(self, log_tag="[BARO]"):
        self._baro_tag = log_tag
        p = self.declare_parameter
        # 2026-09-14 revision (see the module docstring). baro_gain and
        # baro_tau_s keep their names but changed meaning: before, a loop gain
        # (0.7) and the raw low-pass (1.0 s).
        p("baro_gain",              0.3)    # fraction of the drift estimate applied
        # NEW (2026-09-14 PX4HGT): baro_gain applies while PX4's EKF height
        # follows the GPS; with PX4 on the barometer the correction is off
        p("baro_gain_px4_baro",     0.0)    # gain when PX4 flies on the barometer
        p("baro_px4_check",         True)   # read EKF2_HGT_REF / EKF2_GPS_CTRL via MAVROS
        p("baro_px4_check_timeout_s", 40.0) # s; not readable -> UNKNOWN -> gain 0
        p("baro_tau_s",             8.0)    # s; drift-correction time constant
        p("baro_raw_tau_s",         1.0)    # s; raw barometer low-pass (pre-flight gate)
        p("baro_freeze_vz",         0.15)   # m/s; |EKF vz| above this freezes the correction
        p("baro_freeze_hold_s",     3.0)    # s; stays frozen this long after the motion
        p("baro_ground_effect_alt", 1.0)    # m; below this: correction frozen
        p("baro_blend_s",           2.0)    # unused since 2026-09-14 (old command lines)
        p("baro_glitch_m",          1.5)    # m; single-sample outlier reject
        p("baro_stale_s",           1.0)    # s without samples -> correction frozen
        p("baro_stale_abort_s",     5.0)    # s without samples -> abort (0=never)
        p("baro_max_cmd_offset",    1.5)    # m; |correction| bound
        # pre-flight gate on the barometer (filtered value, ekf_window_s)
        p("baro_gate_std",          0.08)   # m
        p("baro_gate_drift",        0.30)   # m peak-to-peak
        p("baro_min_rate_hz",       5.0)    # Hz
        # pre-flight gate on the EKF z (jitter only — slow drift is what the
        # barometer correction compensates, |z| is irrelevant to it)
        p("ekf_gate_std",           0.15)   # m (takeoff_land uses 0.08); 2026-09-14: detrended jitter
        # NEW (2026-09-14, drone_ws_jeremy): barometer warm-up / weather gate.
        # The filtered barometer must not trend by more than
        # baro_settle_max_drift over baro_settle_window_s before the ground
        # reference is taken. The reference is held for the whole flight, so a
        # barometer still settling after power-on (this board: about -3.5 m in
        # the first 2 min) turns into a wrong correction in the air.
        p("baro_settle_window_s",   30.0)   # s
        p("baro_settle_max_drift",  0.30)   # m of fitted trend over the window

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self._baro = BaroAltitudeEstimator(
            self, self._baro_ekf_z, get_ekf_vz=self._baro_ekf_vz,
            gain=(0.0 if bool(g("baro_px4_check")) else float(g("baro_gain"))),
            tau_s=float(g("baro_tau_s")),
            raw_tau_s=float(g("baro_raw_tau_s")),
            freeze_vz=float(g("baro_freeze_vz")),
            freeze_hold_s=float(g("baro_freeze_hold_s")),
            ground_effect_alt=float(g("baro_ground_effect_alt")),
            blend_s=float(g("baro_blend_s")), glitch_m=float(g("baro_glitch_m")),
            stale_s=float(g("baro_stale_s")),
            max_cmd_offset=float(g("baro_max_cmd_offset")))
        self._baro_stale_abort_s = float(g("baro_stale_abort_s"))
        self._baro_gate_std      = float(g("baro_gate_std"))
        self._baro_gate_drift    = float(g("baro_gate_drift"))
        self._baro_min_rate      = float(g("baro_min_rate_hz"))
        self._ekf_gate_std       = float(g("ekf_gate_std"))
        self._baro_settle_win    = float(g("baro_settle_window_s"))    # NEW (2026-09-14)
        self._baro_settle_max    = float(g("baro_settle_max_drift"))   # NEW
        self._baro_stale_latched = False
        # NEW (2026-09-14 PX4HGT): the gain is chosen in _wait_ekf_stable()
        self._baro_gain_gnss     = float(g("baro_gain"))
        self._baro_gain_px4_baro = float(g("baro_gain_px4_baro"))
        self._baro_px4_check     = bool(g("baro_px4_check"))
        self._baro_px4_timeout   = float(g("baro_px4_check_timeout_s"))
        self._baro_px4_retry_s   = 1.0
        self._baro_px4_source    = None
        self._baro_px4_values    = None

        # The host node declared max_ground_z / max_ground_drift with
        # takeoff_land's defaults (1.0 m / 0.2 m). For the barometric loop
        # the absolute EKF z is irrelevant and slow drift is compensated, so
        # unless the launch file / command line set them explicitly, use the
        # barometer defaults (the launch files pass the same values).
        overrides = getattr(self, "_parameter_overrides", {}) or {}
        if "max_ground_z" not in overrides and hasattr(self, "_max_ground_z"):
            self._max_ground_z = 1000.0
        if "max_ground_drift" not in overrides and hasattr(self, "_max_gnd_drift"):
            self._max_gnd_drift = 0.5
        # NEW (2026-09-14): waiting out a barometer warm-up takes longer than
        # the host's EKF gate timeout (takeoff_land 60 s, fm_deploy 45 s).
        if "ground_gate_timeout_s" not in overrides and hasattr(self, "_gate_timeout"):
            self._gate_timeout = 120.0

        self.create_subscription(Altitude, "/mavros/altitude",
                                 self._baro.cb_altitude, _ALT_QOS)
        # Every setpoint the inherited code publishes goes through here.
        self._pub_sp = BaroZPublisher(self._pub_sp, self)

        if self._baro_px4_check:   # NEW (2026-09-14 PX4HGT)
            gain_txt = (f"gain from the PX4 height source: GPS {self._baro_gain_gnss:.2f} / "
                        f"barometer {self._baro_gain_px4_baro:.2f}")
        else:
            gain_txt = f"gain {self._baro.gain:.2f}, baro_px4_check off"
        self.get_logger().info("=" * 62)
        self.get_logger().info(
            f"{log_tag} ALTITUDE = EKF z + slow barometric drift correction "
            f"(2026-09-14): corr = clamp(({gain_txt}) x drift, "
            f"+-{self._baro.max_cmd_off:.1f}m), tau={self._baro.tau:.1f}s, frozen "
            f"while |vz|>{self._baro.freeze_vz:.2f}m/s (+{self._baro.freeze_hold:.0f}s) "
            f"and below {self._baro.ge_alt:.1f}m. Barometer from /mavros/altitude "
            f"(monotonic), x/y stay GPS/EKF.")
        self.get_logger().info(
            f"{log_tag} PX4 parameters are NOT touched (EKF2_HGT_REF stays as "
            "it is). Pilot modes behave exactly as before.")
        self.get_logger().info(
            f"{log_tag} ground gate: EKF |z|<={getattr(self, '_max_ground_z', float('nan')):.0f}m "
            f"trend<={getattr(self, '_max_gnd_drift', float('nan')):.2f}m "
            f"jitter<{self._ekf_gate_std:.2f}m | baro std<{self._baro_gate_std:.2f}m "
            f"spread<={self._baro_gate_drift:.2f}m rate>={self._baro_min_rate:.0f}Hz "
            f"settle<={self._baro_settle_max:.2f}m/{self._baro_settle_win:.0f}s")
        self.get_logger().info("=" * 62)

    # ── accessors that differ between the node families ───────────────────
    def _baro_ekf_z(self):
        ds = getattr(self, "_drone_state", None)
        if ds is not None:
            return float(ds.global_pos[2])
        return float(self._pos[2])

    def _baro_ekf_vz(self):
        ds = getattr(self, "_drone_state", None)
        if ds is not None:
            return float(ds.global_vel[2])
        return float(self._vel[2])

    def _baro_cancelled(self):
        """True when an abort flag of the host node is set."""
        ab = getattr(self, "_aborted", None)
        if callable(ab) and ab():
            return True
        if getattr(self, "_abort_reason", None) is not None:
            return True
        return bool(getattr(self, "_kill_latched", False)
                    or getattr(self, "_disarm_abort", False)
                    or getattr(self, "_rc_override", False)
                    or getattr(self, "_link_lost", False))

    # ── NEW (2026-09-14 PX4HGT): which height does PX4 fly on? ─────────────
    def _baro_resolve_px4_height_source(self):
        """Read EKF2_HGT_REF / EKF2_GPS_CTRL / EKF2_BARO_CTRL through MAVROS
        (the host node's _get_px4_param_int) and set the correction gain, see
        px4_height_source(). Called from _wait_ekf_stable(), on the ground."""
        tag = self._baro_tag
        if not self._baro_px4_check:
            self._baro_px4_source = "CHECK-OFF"
            g = self._baro.set_gain(self._baro_gain_gnss)
            self.get_logger().info(
                f"{tag} PX4 height-source check off (baro_px4_check:=false): "
                f"correction gain {g:.2f} (baro_gain)")
            return
        getter = getattr(self, "_get_px4_param_int", None)
        vals, t0 = None, time.time()
        while getter is not None and time.time() - t0 < self._baro_px4_timeout:
            if self._baro_cancelled():
                break
            r = getter("EKF2_HGT_REF", timeout=3.0)
            c = getter("EKF2_GPS_CTRL", timeout=3.0) if r is not None else None
            b = getter("EKF2_BARO_CTRL", timeout=3.0) if c is not None else None
            if None not in (r, c, b):
                vals = (r, c, b)
                break
            time.sleep(self._baro_px4_retry_s)
        if vals is None:
            source, note = PX4_HGT_UNKNOWN, (
                "EKF2_HGT_REF / EKF2_GPS_CTRL / EKF2_BARO_CTRL not readable within "
                f"{self._baro_px4_timeout:.0f}s")
        else:
            source, note = px4_height_source(*vals)
        g = self._baro.set_gain(gain_for_source(source, self._baro_gain_gnss,
                                                self._baro_gain_px4_baro))
        self._baro_px4_source, self._baro_px4_values = source, vals
        shown = ("?" if vals is None else
                 f"EKF2_HGT_REF={vals[0]} EKF2_GPS_CTRL={vals[1]} EKF2_BARO_CTRL={vals[2]}")
        if source == PX4_HGT_GNSS:
            self.get_logger().info(
                f"{tag} PX4 height source: {shown} -> EKF height follows the GPS "
                f"-> barometric drift correction ON, gain {g:.2f} (baro_gain)")
        elif source == PX4_HGT_BARO:
            self.get_logger().info(
                f"{tag} PX4 height source: {shown} -> EKF height follows the BAROMETER "
                f"-> correction gain {g:.2f} (baro_gain_px4_baro; 0 = off, the "
                f"barometer is already inside PX4's estimate)")
        else:
            self.get_logger().warn(
                f"{tag} PX4 height source {source} ({shown}) -> correction gain "
                f"{g:.2f}: the program flies the EKF height like takeoff_land.")
        if note:
            self.get_logger().warn(f"{tag} {note}")

    def _baro_alt(self):
        """Altitude above the take-off point (m) from the estimator."""
        return self._baro.altitude()[0]

    # ── pre-flight ground reference (replaces _wait_ekf_stable) ───────────
    def _wait_ekf_stable(self, tol=0.08, stable_dur=5.0, timeout=None,
                         pre_wait=None):
        """Determine the ground references, or None if not trustworthy.

        Same shape as the original (pre-wait, window, held stable_dur,
        timeout) but with the criteria the barometric loop actually needs:

          barometer (filtered):  rate >= baro_min_rate_hz, std < baro_gate_std,
                                 spread <= baro_gate_drift over ekf_window_s
                                 (the reference everything is measured
                                 against must be quiet), and
                                 fitted trend <= baro_settle_max_drift over
                                 baro_settle_window_s (NEW 2026-09-14): the
                                 ground reference is held for the whole
                                 flight, so a barometer still settling after
                                 power-on (this board: about -3.5 m in the
                                 first 2 min) or a fast weather change would
                                 become an altitude error in the air
          EKF z:                 jitter (std AFTER removing the fitted line)
                                 < ekf_gate_std. PX4 flies on its own vertical
                                 VELOCITY, which this loop cannot fix, so a
                                 violently jittering EKF is still refused.
                                 2026-09-14: this was the raw std, which also
                                 counted slow drift, exactly what the loop
                                 compensates. Fitted trend <= max_ground_drift
                                 and |z| <= max_ground_z are still applied,
                                 with the relaxed defaults of the barometer
                                 launch files.
        The timeout is ground_gate_timeout_s (120 s by default with the
        barometer), raised if it cannot cover the windows plus stable_dur.
        Returns the EKF ground z (the inherited code stores it as
        self._ground_z and keeps computing NOMINAL setpoints from it) and
        stores the barometric ground level in the estimator.
        """
        tag = self._baro_tag
        if pre_wait is None:
            pre_wait = float(getattr(self, "_ekf_pre_wait", 10.0))
        if timeout is None:
            timeout = float(getattr(self, "_gate_timeout", 120.0))
        self.get_logger().info(
            f"{tag} Waiting {pre_wait:.0f}s for GPS/EKF/baro initial convergence...")
        t_pre = time.time()
        while time.time() - t_pre < pre_wait:
            if self._baro_cancelled():
                return None
            time.sleep(0.1)
        self._baro_resolve_px4_height_source()   # NEW (2026-09-14 PX4HGT)
        if self._baro_cancelled():
            return None

        win_s = float(getattr(self, "_ekf_window_s", 5.0))
        max_drift = float(getattr(self, "_max_gnd_drift", 0.5))
        max_gz = float(getattr(self, "_max_ground_z", 1000.0))
        settle_s = self._baro_settle_win
        timeout, raised = effective_timeout(timeout, max(win_s, settle_s), stable_dur)
        if raised:
            self.get_logger().warn(
                f"{tag} Ground reference timeout raised to {timeout:.0f}s "
                f"(barometer history {settle_s:.0f}s + hold {stable_dur:.0f}s).")
        self.get_logger().info(
            f"{tag} Ground reference: baro(filtered) std<{self._baro_gate_std}m "
            f"spread<={self._baro_gate_drift}m rate>={self._baro_min_rate:.0f}Hz, "
            f"trend<={self._baro_settle_max}m over {settle_s:.0f}s | "
            f"EKF z jitter<{self._ekf_gate_std}m trend<={max_drift}m |z|<={max_gz}m "
            f"| over {win_s:.1f}s, held {stable_dur:.0f}s (timeout {timeout:.0f}s)")

        t0 = time.time()
        z_hist = collections.deque()      # (wall time, EKF z)
        stable_start = None
        last_report = 0.0
        es = bs = ts = None
        while time.time() - t0 < timeout:
            if self._baro_cancelled():
                self.get_logger().warn(f"{tag} ground reference cancelled (abort).")
                return None
            now = time.time()
            z_now = self._baro_ekf_z()
            if math.isfinite(z_now):              # NEW (2026-09-14 NANGUARD)
                z_hist.append((now, z_now))
            while z_hist and now - z_hist[0][0] > win_s:
                z_hist.popleft()
            problem = None
            es = fit_window([t for t, _ in z_hist], [z for _, z in z_hist])
            bs = self._baro.window_stats(win_s)
            if es is None or es["span"] < 0.9 * win_s:
                have = 0.0 if es is None else es["span"]
                problem = f"collecting samples ({have:.0f}/{win_s:.0f}s)"
            elif bs is None:
                problem = "no barometer data on /mavros/altitude yet"
            elif self._baro.rate_hz() < self._baro_min_rate:
                problem = (f"barometer rate {self._baro.rate_hz():.1f} Hz "
                           f"(need >= {self._baro_min_rate:.0f})")
            elif bs["std"] > self._baro_gate_std:
                problem = f"baro jitter std={bs['std']:.3f}m (need <{self._baro_gate_std}m)"
            elif bs["spread"] > self._baro_gate_drift:
                problem = (f"baro drifting {bs['spread']:.2f}m over {win_s:.0f}s "
                           f"(need <={self._baro_gate_drift}m)")
            else:
                ts = self._baro.trend_stats(settle_s)
                if ts is None or ts["span"] < 0.9 * settle_s:
                    have = 0.0 if ts is None else ts["span"]
                    problem = (f"collecting barometer history for the settle check "
                               f"({have:.0f}/{settle_s:.0f}s)")
                elif ts["trend"] > self._baro_settle_max:
                    problem = (f"barometer still drifting {ts['slope'] * 60.0:+.2f}m/min "
                               f"({ts['trend']:.2f}m over {settle_s:.0f}s, need <="
                               f"{self._baro_settle_max}m) - Pixhawk warming up after "
                               f"power-on, or a weather change; wait")
                elif es["jitter"] > self._ekf_gate_std:
                    problem = (f"EKF z jitter {es['jitter']:.3f}m after removing the "
                               f"trend (need <{self._ekf_gate_std}m)")
                elif es["trend"] > max_drift:
                    problem = (f"EKF z drifting {es['slope']:+.3f}m/s = {es['trend']:.2f}m "
                               f"over {win_s:.0f}s (need <={max_drift}m)")
                elif abs(es["mean"]) > max_gz:
                    problem = f"EKF z={es['mean']:.2f}m on the ground (need |z|<={max_gz}m)"
            if problem is None:
                if stable_start is None:
                    stable_start = now
                elif now - stable_start >= stable_dur:
                    z_ground = es["mean"]
                    h_ground = float(bs["mean"])
                    if not self._baro.set_ground(h_ground, z_ground):   # NEW (NANGUARD)
                        stable_start = None
                        self.get_logger().warn(
                            f"{tag} ground reference not finite (baro {h_ground}, "
                            f"EKF {z_ground}) - not used, still waiting")
                        time.sleep(0.1)
                        continue
                    self.get_logger().info(
                        f"{tag} Ground reference OK. baro h_ground={h_ground:.2f}m "
                        f"(std={bs['std']:.3f}, spread={bs['spread']:.2f}m, raw std "
                        f"{bs['raw_std']:.3f}, trend {ts['trend']:.2f}m/{settle_s:.0f}s) "
                        f"| EKF ground_z={z_ground:.3f}m (jitter={es['jitter']:.3f}, "
                        f"trend={es['trend']:.2f}m, spread={es['spread']:.2f}m) "
                        f"| offset ekf-baro={z_ground - h_ground:+.2f}m "
                        f"| PX4 height {self._baro_px4_source}, gain {self._baro.gain:.2f}")
                    return z_ground
            else:
                stable_start = None
                if now - last_report >= 5.0:
                    last_report = now
                    self.get_logger().warn(
                        f"{tag} reference not usable yet: {problem} "
                        f"({timeout - (now - t0):.0f}s left)")
            time.sleep(0.1)

        self.get_logger().error("=" * 62)
        self.get_logger().error(
            f"{tag} GROUND REFERENCE NEVER BECAME TRUSTWORTHY within the timeout.")
        bs = self._baro.window_stats(win_s)
        if bs:
            self.get_logger().error(
                f"{tag} baro last window: mean={bs['mean']:.2f} std={bs['std']:.3f} "
                f"spread={bs['spread']:.2f}m rate={self._baro.rate_hz():.1f}Hz")
        ts = self._baro.trend_stats(settle_s)
        if ts:
            self.get_logger().error(
                f"{tag} baro trend over {ts['span']:.0f}s: {ts['slope'] * 60.0:+.2f}m/min "
                f"({ts['trend']:.2f}m)")
        if es is not None:
            self.get_logger().error(
                f"{tag} EKF z last window: z={es['mean']:.2f} jitter={es['jitter']:.3f} "
                f"trend={es['trend']:.2f}m spread={es['spread']:.2f}m")
        self.get_logger().error(f"{tag} REFUSING TO FLY on an unverified reference.")
        self.get_logger().error("=" * 62)
        return None

    # ── barometer health during the mission ───────────────────────────────
    def _baro_health_problem(self):
        """None while the barometer is usable, else the abort reason."""
        inv = self._baro.invalid_for()                 # NEW (2026-09-14 NANGUARD)
        if inv > self._baro.stale_s:
            return (f"EKF ALTITUDE NOT FINITE for {inv:.1f}s "
                    f"(limit {self._baro.stale_s:.1f}s)")
        if self._baro_stale_abort_s <= 0.0:
            return None
        s = self._baro.stale_for()
        if s > self._baro_stale_abort_s:
            return (f"BAROMETER STREAM LOST for {s:.1f}s "
                    f"(limit {self._baro_stale_abort_s:.0f}s)")
        return None
