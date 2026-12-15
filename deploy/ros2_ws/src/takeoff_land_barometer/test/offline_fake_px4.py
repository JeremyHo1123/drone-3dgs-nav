#!/usr/bin/env python3
"""A fake PX4 + MAVROS + px4_sensor_reader for OFFLINE mission tests.

Publishes what the flight nodes read (/px4/state, /px4/sensors JSON,
/mavros/altitude, /mavros/rc/in), serves /mavros/cmd/arming,
/mavros/set_mode, /mavros/param/get_parameters, /mavros/param/pull, and
integrates a simple vehicle model driven by /mavros/setpoint_raw/local:

    EKF z   = true z + gps_bias(t)      (drift, jumps — the thing under test)
    baro    = true z + N(0, 0.085) + ground effect
    PX4 z loop: vz = clip(1.0 * (z_sp - z_ekf), +-0.5), 0.3 s lag
    xy: first-order toward the setpoint (tau 1.0 s)
    xy_model="px4" (NEW 2026-09-15 FWDFF): P on position (MPC_XY_P 0.95) +
        the setpoint's velocity feed-forward, first-order velocity (0.55 s),
        3 m/s^2 limit

No real hardware, no MAVROS, no propellers.
"""
import json
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import String
from mavros_msgs.msg import Altitude, PositionTarget, RCIn
from mavros_msgs.srv import CommandBool, ParamPull, SetMode
from rcl_interfaces.msg import ParameterValue, ParameterType
from rcl_interfaces.srv import GetParameters

_BE = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                 history=HistoryPolicy.KEEP_LAST, depth=10,
                 durability=DurabilityPolicy.VOLATILE)


class FakePX4(Node):
    def __init__(self, scenario):
        super().__init__("fake_px4")
        self.sc = scenario
        self.rng = np.random.default_rng(scenario.get("seed", 0))
        self.t0 = time.time()
        # truth
        self.x = self.y = 0.0
        self.z_true = 0.0
        self.vz = 0.0
        self.vx = self.vy = 0.0   # NEW (2026-09-15 FWDFF): xy_model "px4" only
        # NEW (2026-09-15 HANDOFF): scripted pilot, see pilot()
        self.pilot_alt = None     # true altitude the pilot flies to in POSCTL
        self.pilot_rate = 0.5     # m/s
        self.yaw = 0.3
        self.bias0 = scenario.get("ekf_bias0", -6.0)
        self.bias = self.bias0
        self.h0 = 130.0
        # fcu
        self.armed = False
        self.mode = "POSCTL"
        self.connected = True
        self.sp = None
        self.t_sp = 0.0
        self.t_land_start = None
        self.t_ground_since = None
        self.baro_on = True
        self.kill = 1065
        self.log = []          # (t, event)
        self.max_true_alt = 0.0
        self.t_airborne = None  # NEW (2026-09-14): first time z_true > 0.3 m
        self.samples = []      # (t, mode, armed, z_true, z_ekf, sp_z)
        # pubs
        self.p_state = self.create_publisher(String, "/px4/state", 10)
        self.p_sens  = self.create_publisher(String, "/px4/sensors", 10)
        self.p_alt   = self.create_publisher(Altitude, "/mavros/altitude", _BE)
        self.p_rc    = self.create_publisher(RCIn, "/mavros/rc/in", _BE)
        self.create_subscription(PositionTarget, "/mavros/setpoint_raw/local", self._cb_sp, 10)
        self.create_service(CommandBool, "/mavros/cmd/arming", self._srv_arm)
        self.create_service(SetMode, "/mavros/set_mode", self._srv_mode)
        self.create_service(GetParameters, "/mavros/param/get_parameters", self._srv_get)
        self.create_service(ParamPull, "/mavros/param/pull", self._srv_pull)
        self.create_timer(0.02, self._physics)
        self.create_timer(0.1, self._publish)

    # ── services ─────────────────────────────────────────────────────────
    def _srv_arm(self, req, res):
        if req.value:
            if self.kill > 1500:
                res.success = False
            else:
                self.armed = True; res.success = True
                self.log.append((self.T(), "ARM"))
        else:
            if self.z_true < 0.05 or not self.sc.get("reject_air_disarm", True):
                self.armed = False; res.success = True
                self.log.append((self.T(), "DISARM"))
            else:
                res.success = False
        return res

    def _srv_mode(self, req, res):
        self.mode = req.custom_mode
        self.log.append((self.T(), f"MODE {req.custom_mode}"))
        if req.custom_mode == "AUTO.LAND":
            self.t_land_start = self.T()
        res.mode_sent = True
        return res

    def _srv_get(self, req, res):
        vals = {"COM_RC_OVERRIDE": 2, "COM_OBL_RC_ACT": 4}
        # NEW (2026-09-14 PX4HGT): PX4 height source parameters. Default = GPS
        # height reference (the 2026-09-14 daytime flights); scenario key
        # px4_params replaces them ({} = not mirrored -> PARAMETER_NOT_SET).
        vals.update(self.sc.get("px4_params",
                                {"EKF2_HGT_REF": 1, "EKF2_GPS_CTRL": 7, "EKF2_BARO_CTRL": 1}))
        for n in req.names:
            pv = ParameterValue()
            if n in vals:
                pv.type = ParameterType.PARAMETER_INTEGER; pv.integer_value = vals[n]
            res.values.append(pv)
        return res

    def _srv_pull(self, req, res):
        res.success = True; res.param_received = 2
        return res

    def _cb_sp(self, msg):
        self.sp = msg; self.t_sp = self.T()

    def pilot(self, arm=None, mode=None, alt=None, rate=None):
        """NEW (2026-09-15 HANDOFF): what a pilot does with the RC.
        arm=True arms (refused while the kill switch is on); mode switches
        the flight mode — OFFBOARD is REFUSED unless a setpoint arrived in
        the last 0.5 s (PX4 offboardCheck); alt = true altitude flown in
        POSCTL at `rate` m/s."""
        t = self.T()
        if arm is True and not self.armed:
            if self.kill > 1500:
                self.log.append((t, "PILOT ARM REFUSED (kill)"))
            else:
                self.armed = True
                self.log.append((t, "PILOT ARM"))
        if alt is not None:
            self.pilot_alt = float(alt)
        if rate is not None:
            self.pilot_rate = float(rate)
        if mode is not None and mode != self.mode:
            if mode == "OFFBOARD" and (self.sp is None or t - self.t_sp > 0.5):
                self.log.append((t, "PILOT OFFBOARD REFUSED (no setpoint stream)"))
            else:
                self.mode = mode
                self.log.append((t, f"PILOT MODE {mode}"))

    def T(self):
        return time.time() - self.t0

    # ── physics 50 Hz ─────────────────────────────────────────────────────
    def _physics(self):
        dt = 0.02
        t = self.T()
        sc = self.sc
        # scripted EKF bias
        self.bias = self.bias0 + sc.get("ekf_drift_rate", 0.0) * t \
            + sc.get("ekf_wander_amp", 0.0) * math.sin(2 * math.pi * t / sc.get("ekf_wander_period", 30.0))
        for tj, dj in sc.get("ekf_jumps", []):
            if t >= tj:
                self.bias += dj
        # NEW (2026-09-14 PX4HGT): EKF height following the BAROMETER
        # (EKF2_HGT_REF 0 + EKF2_GPS_CTRL 5): the EKF z carries the barometer's
        # error through a first-order lag instead of a GPS bias.
        if sc.get("ekf_follows_baro"):
            berr = sc.get("baro_drift_rate", 0.0) * t + self._baro_transient(t)
            lag = max(0.05, sc.get("ekf_baro_lag_s", 3.0))
            self._ebias = getattr(self, "_ebias", 0.0)
            self._ebias += (berr - self._ebias) * dt / lag
            self.bias = self.bias0 + self._ebias
        if sc.get("baro_off_at") is not None and t >= sc["baro_off_at"]:
            self.baro_on = False
        if sc.get("kill_at") is not None and t >= sc["kill_at"]:
            self.kill = 1933
        z_ekf = self.z_true + self.bias
        in_offb = self.armed and self.mode == "OFFBOARD" and self.sp is not None and (t - self.t_sp) < 0.5
        if in_offb:
            zsp = float(self.sp.position.z)
            vz_cmd = max(-0.5, min(0.5, 1.0 * (zsp - z_ekf)))
            if self.z_true <= 0.0 and vz_cmd < 0.05:
                vz_cmd = 0.0
            if sc.get("xy_model") == "px4":
                self._xy_px4(dt)
            else:
                self.x += (float(self.sp.position.x) - self.x) * dt / 1.0
                self.y += (float(self.sp.position.y) - self.y) * dt / 1.0
            self.yaw = float(self.sp.yaw)
        elif self.armed and self.mode == "POSCTL" and self.pilot_alt is not None:
            # NEW (2026-09-15 HANDOFF): the pilot flies POSITION mode to pilot_alt
            vz_cmd = max(-self.pilot_rate, min(self.pilot_rate, 1.0 * (self.pilot_alt - self.z_true)))
        elif self.armed and self.mode == "AUTO.LAND":
            vz_cmd = -0.5 if self.z_true > 0.0 else 0.0
        else:
            vz_cmd = 0.0
        if sc.get("xy_model") == "px4" and not in_offb:
            k = max(0.0, 1.0 - dt / sc.get("xy_vel_tau", 0.55))
            self.vx *= k
            self.vy *= k
            self.x += self.vx * dt
            self.y += self.vy * dt
        self.vz += (vz_cmd - self.vz) * dt / 0.3
        self.z_true = max(0.0, self.z_true + self.vz * dt)
        if self.z_true <= 0.0:
            self.vz = min(0.0, self.vz)
        self.max_true_alt = max(self.max_true_alt, self.z_true)
        if self.t_airborne is None and self.z_true > 0.3:
            self.t_airborne = t
        # land detector
        if self.armed and self.mode == "AUTO.LAND" and self.z_true <= 0.01:
            if self.t_ground_since is None:
                self.t_ground_since = t
            elif t - self.t_ground_since > 1.0:
                self.armed = False
                self.log.append((t, "AUTO-DISARM (landed)"))
        else:
            self.t_ground_since = None
        # kill: motors off, disarm after 5 s
        if self.kill > 1500 and self.armed:
            self.vz = 0.0; self.z_true = max(0.0, self.z_true - 0.6 * dt)   # falls
            if not hasattr(self, "_kill_t"):
                self._kill_t = t
            elif t - self._kill_t > 5.0:
                self.armed = False; self.log.append((t, "KILL-DISARM"))
        if int(t * 50) % 10 == 0:
            # 2026-09-15 FWDFF: x, y, sp_x, sp_y appended (indices 6-9)
            self.samples.append((t, self.mode, self.armed, self.z_true, z_ekf,
                                 float(self.sp.position.z) if self.sp else float("nan"),
                                 self.x, self.y,
                                 float(self.sp.position.x) if self.sp else float("nan"),
                                 float(self.sp.position.y) if self.sp else float("nan")))

    def _xy_px4(self, dt):
        """NEW (2026-09-15 FWDFF): PX4-like horizontal position loop.
        vel_sp = MPC_XY_P * (pos_sp - pos) + the setpoint's velocity when its
        IGNORE_VX/VY bits are clear (PX4 v1.17 PositionControl adds the
        feed-forward the same way), limited to MPC_XY_VEL_MAX; the velocity
        follows vel_sp with a first-order lag (~1 / MPC_XY_VEL_P_ACC) under
        the MPC_ACC_HOR limit. Position-only setpoints therefore trail
        speed / MPC_XY_P behind a moving setpoint, like ULog 110-117."""
        sc = self.sc
        kp = sc.get("xy_p", 0.95)
        vsx = kp * (float(self.sp.position.x) - self.x)
        vsy = kp * (float(self.sp.position.y) - self.y)
        m = int(self.sp.type_mask)
        if not (m & PositionTarget.IGNORE_VX) and not (m & PositionTarget.IGNORE_VY):
            vsx += float(self.sp.velocity.x)
            vsy += float(self.sp.velocity.y)
        vn = math.hypot(vsx, vsy)
        vmax = sc.get("xy_vel_max", 1.5)
        if vn > vmax:
            vsx, vsy = vsx * vmax / vn, vsy * vmax / vn
        tau = sc.get("xy_vel_tau", 0.55)
        ax, ay = (vsx - self.vx) / tau, (vsy - self.vy) / tau
        an = math.hypot(ax, ay)
        amax = sc.get("xy_acc_max", 3.0)
        if an > amax:
            ax, ay = ax * amax / an, ay * amax / an
        self.vx += ax * dt
        self.vy += ay * dt
        self.x += self.vx * dt
        self.y += self.vy * dt

    def _baro_transient(self, t):
        """NEW (2026-09-14): the barometer reads HIGH for a while after the
        take-off, like ULog 100-102 (1.5-2.9 m for 10-25 s). Scenario key
        baro_transient = dict(delay, rise, hold, fall, amp), seconds relative
        to the moment the drone first rose above 0.3 m."""
        tr = self.sc.get("baro_transient")
        if not tr or self.t_airborne is None:
            return 0.0
        s = t - self.t_airborne - tr.get("delay", 5.0)
        rise, hold = tr.get("rise", 2.0), tr.get("hold", 12.0)
        fall, amp = tr.get("fall", 6.0), tr.get("amp", 2.5)
        if s <= 0.0:
            return 0.0
        if s < rise:
            return amp * s / rise
        if s < rise + hold:
            return amp
        if s < rise + hold + fall:
            return amp * (1.0 - (s - rise - hold) / fall)
        return 0.0

    # ── publish 10 Hz ─────────────────────────────────────────────────────
    def _publish(self):
        t = self.T()
        z_ekf = self.z_true + self.bias
        st = {"connected": True, "armed": self.armed, "mode": self.mode, "guided": True, "manual": False}
        self.p_state.publish(String(data=json.dumps(st)))
        baro = None
        if self.baro_on:
            ge = -0.3 * max(0.0, 1.0 - self.z_true / 0.8) if self.armed else 0.0
            baro = self.h0 + self.z_true + ge + self.rng.normal(0, 0.085) \
                + self.sc.get("baro_drift_rate", 0.0) * t + self._baro_transient(t)
        # 2026-09-14: /px4/sensors carries the barometric altitude too
        # ("baro_alt_m", like the updated px4_sensor_reader).
        sens = {"connected": True, "mode": self.mode, "armed": self.armed,
                "local_x": self.x + self.rng.normal(0, 0.02), "local_y": self.y + self.rng.normal(0, 0.02),
                "local_z": z_ekf + self.rng.normal(0, self.sc.get("ekf_noise", 0.03)),
                "yaw": self.yaw, "vel_x": self.vx, "vel_y": self.vy, "vel_z": self.vz,
                "gps_quality": {"fix_type": 3, "satellites": 20, "hdop": 0.6, "vdop": 0.9, "h_acc_m": 0.5},
                "baro_alt_m": baro,
                "battery": {"voltage_V": 23.0, "percentage_display": 80.0}, "battery_pct": 80.0}
        self.p_sens.publish(String(data=json.dumps(sens)))
        if baro is not None:
            m = Altitude()
            m.monotonic = baro
            m.amsl = m.monotonic; m.local = z_ekf; m.relative = self.z_true
            self.p_alt.publish(m)
        rc = RCIn(); rc.channels = [1500] * 4 + [1499] + [1000] * 5 + [self.kill] + [1000] * 5
        self.p_rc.publish(rc)


class PilotScript:
    """NEW (2026-09-15 HANDOFF): the pilot's side of a MANUAL take-off, for
    the offline missions of vfh_flight_baro_manual_node and
    fm_inference_baro_manual_node. step(node) is called from the test's spin
    loop:
      wait      at T > 2 s: try OFFBOARD before the node streams (PX4 must
                refuse); when the node's handoff phase is FOLLOW: arm and
                climb to `alt` in POSCTL
      climb     steady at the altitude (+-0.05 m, |vz| < 0.05) for 1 s:
                switch to OFFBOARD (kill=True: engage the kill switch instead)
      switched  retry_alt: 6 s later back to POSCTL, climb to retry_alt and
                switch again; takeover_after_s: that long after the node's
                leg phase (leg_phase) began, back to POSCTL (RC takeover)
    t_switch = fake times of the OFFBOARD switches; notes = what happened."""

    def __init__(self, fake, alt, retry_alt=None, takeover_after_s=None,
                 kill=False, leg_phase="FORWARD"):
        self.fake = fake
        self.alt = float(alt)
        self.retry_alt = retry_alt
        self.takeover_after_s = takeover_after_s
        self.kill = bool(kill)
        self.leg_phase = leg_phase
        self.state = "wait"
        self.early_tried = False
        self.retried = False
        self.steady = None
        self.t_state = None
        self.t_leg = None
        self.t_switch = []
        self.notes = []

    def _note(self, text):
        self.notes.append((round(self.fake.T(), 1), text))

    def step(self, node):
        f = self.fake
        now = f.T()
        ho = getattr(node, "_ho_phase", None)
        phase = getattr(node, "_phase_name", None)
        if self.state == "wait":
            if not self.early_tried and now > 2.0:
                self.early_tried = True
                f.pilot(mode="OFFBOARD")
                if f.mode == "OFFBOARD":           # must not happen
                    self._note("OFFBOARD accepted before the stream (unexpected)")
                    f.pilot(mode="POSCTL")
            if ho == "FOLLOW":
                f.pilot(arm=True, alt=self.alt)
                self._note(f"armed, climbing to {self.alt:.1f} m")
                self.state, self.steady = "climb", None
        elif self.state == "climb":
            if abs(f.z_true - f.pilot_alt) < 0.05 and abs(f.vz) < 0.05:
                self.steady = self.steady or now
                if now - self.steady >= 1.0:
                    if self.kill:
                        f.kill = 1933
                        self._note("kill switch engaged while flying by hand")
                        self.state = "killed"
                    else:
                        f.pilot(mode="OFFBOARD")
                        self.t_switch.append(now)
                        self._note(f"switched to OFFBOARD at {f.z_true:.2f} m")
                        self.state, self.t_state = "switched", now
            else:
                self.steady = None
        elif self.state == "switched":
            if (self.retry_alt is not None and not self.retried
                    and now - self.t_state >= 6.0):
                self.retried = True
                self._note(f"back to POSCTL, handoff phase was {ho}")
                f.pilot(mode="POSCTL", alt=self.retry_alt)
                self.state, self.steady = "climb", None
            elif self.takeover_after_s is not None and phase == self.leg_phase:
                self.t_leg = self.t_leg or now
                if now - self.t_leg >= self.takeover_after_s:
                    f.pilot(mode="POSCTL")
                    self._note(f"RC takeover {self.takeover_after_s:.0f} s into {phase}")
                    self.state = "took_over"

    def z_after_switch(self, window_s=4.0):
        """Largest |true altitude - true altitude at the last OFFBOARD switch|
        within window_s after it (None without a switch)."""
        if not self.t_switch:
            return None
        t0 = self.t_switch[-1]
        s = [x for x in self.fake.samples if t0 <= x[0] <= t0 + window_s]
        if not s:
            return None
        return max(abs(x[3] - s[0][3]) for x in s)
