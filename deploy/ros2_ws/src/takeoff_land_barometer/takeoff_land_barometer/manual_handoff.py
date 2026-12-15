#!/usr/bin/env python3
"""
manual_handoff.py — the pilot takes off, the program takes over in OFFBOARD
=========================================================================
NEW (2026-09-15, drone_ws_jeremy only). Used by
    vfh_avoidance_barometer/vfh_flight_baro_manual_node.py
    fm_deploy_barometer/fm_inference_baro_manual_node.py

WHY
    When the automatic take-off cannot be trusted to reach the intended
    height, the PILOT takes off in POSITION mode, hovers at a chosen height
    and flips the RC mode switch to OFFBOARD. The program never arms and
    never requests OFFBOARD. It takes over only after PX4 is in OFFBOARD and
    the drone holds still inside the allowed altitude band, flies its
    mission at THAT altitude, and lands with the host's normal controlled
    descent + AUTO.LAND.

WHAT PX4 v1.17.0 DOES AT THE SWITCH (source, checked 2026-09-15)
    offboardCheck.cpp 44-65      OFFBOARD is refused unless a setpoint stream
                                 is alive (COM_OF_LOSS_T) and, for position
                                 setpoints, the local position is valid.
    MulticopterPositionControl   in OFFBOARD the latest trajectory setpoint is
    .cpp 438 ff.                 used immediately, with no ramp. So this code
                                 streams the drone's CURRENT pose while it
                                 waits: flipping the switch commands "stay
                                 here". (The automatic programs stream the
                                 GROUND height before they arm — switched
                                 into OFFBOARD in the air they would descend.)
    Commander.cpp 2939-2963 +    with COM_RC_OVERRIDE (3 on this drone) stick
    ManualControl.cpp 117-122    movement in OFFBOARD returns PX4 to POSITION:
                                 sticks centred and still at the switch.

SEQUENCE (the host runs its pre-flight first — connection, COM_RC_OVERRIDE,
pose, GPS gate, perception, ground reference — on the ground, DISARMED;
_ho_refuse_if_armed() ends the program when the drone is armed then)
    FOLLOW    setpoint = current EKF pose, every tick; a hint every 5 s.
              handoff_timeout_s spent in FOLLOW without a handoff -> exit.
    HOLD      PX4 reports OFFBOARD -> the setpoint freezes at that pose and,
              for handoff_settle_s without a break, all of these must hold:
              armed, FCU connected, kill switch released, altitude above the
              ground reference in [handoff_min_alt, handoff_max_alt],
              |vz| <= handoff_max_vz, horizontal speed <= handoff_max_speed,
              within handoff_max_drift (xy and z) of the frozen point.
              -> ACCEPTED: the host sets _in_offboard_mission and flies.
              Otherwise the drone keeps holding the frozen point and the
              reason is printed; switching back to POSITION returns to
              FOLLOW. HOLD never times out. Nothing aborts before acceptance
              except the kill switch: the host's _kill_watch is on during the
              wait, the wait returns None and the host runs its kill handler.
    The barometric correction gain is forced to 0 before FOLLOW
    (_ho_force_zero_gain), so the published z is exactly the EKF z the drone
    is at (BaroZPublisher adds 0) and nothing moves at the switch. With PX4
    on the barometer (EKF2_HGT_REF 0 + EKF2_GPS_CTRL 5, this drone since
    2026-09-14 23:08) the gain is 0 anyway.
    The flight mode comes from the FCU heartbeat (~1 Hz): for up to ~1 s
    after the flip the setpoint still follows the drone, which PX4 flies as
    "no position error" — the drone brakes and holds.
    A non-finite pose is never streamed: FOLLOW keeps the last finite one.
"""
import math
import time

import rclpy


class ManualHandoffMixin:
    """Put it FIRST in the base list and call _ho_init() at the end of the
    host's __init__. The host implements _ho_set_hold(x, y, z, yaw) and
    provides _armed, _mode, _connected, _cmd_hz, _ground_z, _stream_on,
    _kill_now / _kill_latched, the pose (_drone_state, or _pos/_vel/_yaw) and
    BaroHoldMixin's _baro, _baro_alt(), _baro_ekf_vz()."""

    def _ho_init(self, min_alt_default=1.2, tag="[HANDOFF]"):
        p = self.declare_parameter
        p("handoff_min_alt",   float(min_alt_default))  # m above the ground reference
        p("handoff_max_alt",   4.0)     # m
        p("handoff_max_vz",    0.3)     # m/s
        p("handoff_max_speed", 0.5)     # m/s, horizontal
        p("handoff_max_drift", 0.5)     # m from the frozen point while settling
        p("handoff_settle_s",  2.0)     # s every check must hold without a break
        p("handoff_timeout_s", 900.0)   # s in FOLLOW without a handoff -> exit
        g = lambda n: float(self.get_parameter(n).value)  # noqa: E731
        self._ho_tag       = tag
        self._ho_min_alt   = g("handoff_min_alt")
        self._ho_max_alt   = g("handoff_max_alt")
        self._ho_max_vz    = g("handoff_max_vz")
        self._ho_max_speed = g("handoff_max_speed")
        self._ho_max_drift = g("handoff_max_drift")
        self._ho_settle    = g("handoff_settle_s")
        self._ho_timeout   = g("handoff_timeout_s")
        self._ho_phase     = "PREFLIGHT"
        self._ho_entry     = None
        lg = self.get_logger()
        lg.info("=" * 62)
        lg.info(f"{tag} MANUAL TAKE-OFF: the pilot arms and takes off in POSITION, "
                f"hovers {self._ho_min_alt:.1f}-{self._ho_max_alt:.1f} m above the "
                "take-off point and switches to OFFBOARD. This program never arms "
                "and never requests OFFBOARD.")
        lg.info(f"{tag} taken over after {self._ho_settle:.1f} s with |vz| <= "
                f"{self._ho_max_vz:.1f} m/s, speed <= {self._ho_max_speed:.1f} m/s, "
                f"within {self._ho_max_drift:.1f} m of the switch point; the mission "
                "then flies at THAT altitude and lands with AUTO.LAND.")
        lg.info("=" * 62)

    def _ho_params_problem(self):
        """None when the handoff parameters are usable, else the reason."""
        if not 0.5 <= self._ho_min_alt < self._ho_max_alt <= 10.0:
            return (f"handoff_min_alt={self._ho_min_alt} / handoff_max_alt="
                    f"{self._ho_max_alt} (need 0.5 <= min < max <= 10 m)")
        for name, v in (("handoff_max_vz", self._ho_max_vz),
                        ("handoff_max_speed", self._ho_max_speed),
                        ("handoff_max_drift", self._ho_max_drift)):
            if not 0.0 < v <= 2.0:
                return f"{name}={v} (need 0 < value <= 2)"
        if not 0.5 <= self._ho_settle <= 10.0:
            return f"handoff_settle_s={self._ho_settle} (need 0.5-10 s)"
        if self._ho_timeout <= 0.0:
            return f"handoff_timeout_s={self._ho_timeout} (need > 0)"
        return None

    def _ho_refuse_if_armed(self, when):
        """True when the drone is disarmed. The program must start on the
        ground with the motors off (the ground reference is taken then)."""
        if not self._armed:
            return True
        lg = self.get_logger()
        lg.error("=" * 62)
        lg.error(f"{self._ho_tag} the drone is ARMED {when} — REFUSING. Start this "
                 "program with the drone on the ground and DISARMED; arm only after "
                 "the >>> WAIT PILOT banner.")
        lg.error("=" * 62)
        return False

    # ── host adapters ─────────────────────────────────────────────────────
    def _ho_pose(self):
        """(x, y, z, yaw) of the current EKF pose (ENU)."""
        ds = getattr(self, "_drone_state", None)
        if ds is not None:
            p = ds.global_pos
            return float(p[0]), float(p[1]), float(p[2]), float(ds.yaw)
        return (float(self._pos[0]), float(self._pos[1]), float(self._pos[2]),
                float(self._yaw))

    def _ho_hspeed(self):
        ds = getattr(self, "_drone_state", None)
        v = ds.global_vel if ds is not None else self._vel
        return math.hypot(float(v[0]), float(v[1]))

    def _ho_set_hold(self, x, y, z, yaw):
        raise NotImplementedError("the host node must implement _ho_set_hold()")

    def _ho_force_zero_gain(self):
        est = getattr(self, "_baro", None)
        if est is None:
            return
        g = est.set_gain(0.0)
        self.get_logger().info(
            f"{self._ho_tag} barometric correction gain forced to {g:.2f}: the "
            "pilot picks the height and the setpoint must not move at the switch")

    def _ho_alt(self):
        """Altitude above the ground reference (m)."""
        a = float("nan")
        est = getattr(self, "_baro", None)
        if est is None or getattr(est, "ready", True):
            try:
                a = float(self._baro_alt())
            except Exception:
                a = float("nan")
        if not math.isfinite(a):
            a = self._ho_pose()[2] - float(self._ground_z)
        return a

    def _ho_problem(self, frozen):
        """None when the handoff can be accepted now, else the reason."""
        if not self._armed:
            return "not armed"
        if not self._connected:
            return "FCU link lost"
        if getattr(self, "_kill_now", False):
            return "kill switch engaged"
        alt = self._ho_alt()
        if not math.isfinite(alt):
            return "altitude not valid"
        if not self._ho_min_alt <= alt <= self._ho_max_alt:
            return (f"altitude {alt:.2f} m is outside {self._ho_min_alt:.1f}-"
                    f"{self._ho_max_alt:.1f} m")
        try:
            vz = abs(float(self._baro_ekf_vz()))
        except Exception:
            vz = float("nan")
        if not math.isfinite(vz):
            return "vertical speed not valid"
        if vz > self._ho_max_vz:
            return f"vertical speed {vz:.2f} m/s > {self._ho_max_vz:.1f} m/s"
        hs = self._ho_hspeed()
        if not math.isfinite(hs) or hs > self._ho_max_speed:
            return f"horizontal speed {hs:.2f} m/s > {self._ho_max_speed:.1f} m/s"
        x, y, z, _ = self._ho_pose()
        dxy = math.hypot(x - frozen[0], y - frozen[1])
        if dxy > self._ho_max_drift:
            return f"{dxy:.2f} m away from the switch point"
        dz = abs(z - frozen[2])
        if dz > self._ho_max_drift:
            return f"{dz:.2f} m above/below the switch point"
        return None

    def _ho_wait_for_pilot(self):
        """FOLLOW / HOLD until the handoff is accepted. Returns the frozen
        (x, y, z, yaw), or None: kill switch latched (phase KILL — the host
        runs its kill handler), handoff_timeout_s in FOLLOW (TIMEOUT), no
        finite pose for 10 s (NO POSE), or ROS shutting down."""
        tag = self._ho_tag
        lg = self.get_logger()
        dt = max(0.02, 1.0 / max(1, int(self._cmd_hz)))

        # the stream starts only from a finite pose
        t0 = time.time()
        hold = self._ho_pose()
        while not all(math.isfinite(v) for v in hold):
            if getattr(self, "_kill_latched", False):
                self._ho_phase = "KILL"
                return None
            if not rclpy.ok():
                return None
            if time.time() - t0 > 10.0:
                self._ho_phase = "NO POSE"
                lg.error(f"{tag} the position estimate is not finite — nothing "
                         "streamed, exiting")
                return None
            time.sleep(0.1)
            hold = self._ho_pose()
        self._ho_set_hold(*hold)
        self._stream_on = True
        self._ho_phase = "FOLLOW"
        lg.info(f"{tag} streaming the drone's own pose — PX4 accepts OFFBOARD "
                "from now on")

        frozen = None
        t_ok = None
        last_msg = 0.0
        last_reason = None
        follow_s = 0.0
        t_prev = time.time()
        while rclpy.ok():
            now = time.time()
            step, t_prev = now - t_prev, now
            if getattr(self, "_kill_latched", False):
                self._ho_phase = "KILL"
                return None
            pose = self._ho_pose()
            finite = all(math.isfinite(v) for v in pose)
            if self._mode != "OFFBOARD":
                if frozen is not None:
                    lg.warn(f"{tag} PX4 left OFFBOARD ({self._mode or '?'}) before "
                            "the handoff was accepted — following the drone again")
                    frozen, t_ok, last_reason = None, None, None
                self._ho_phase = "FOLLOW"
                if finite:
                    hold = pose
                    self._ho_set_hold(*hold)
                follow_s += step
                if follow_s > self._ho_timeout:
                    self._ho_phase = "TIMEOUT"
                    lg.error(f"{tag} no handoff within {self._ho_timeout:.0f} s — "
                             "exiting (this program never flew the drone)")
                    return None
                if now - last_msg >= 5.0:
                    last_msg = now
                    lg.info(f"{tag} waiting for the pilot: "
                            f"{'ARMED' if self._armed else 'disarmed'}, mode "
                            f"{self._mode or '?'}, alt {self._ho_alt():.2f} m — switch "
                            f"to OFFBOARD at {self._ho_min_alt:.1f}-"
                            f"{self._ho_max_alt:.1f} m with the sticks centred "
                            f"({self._ho_timeout - follow_s:.0f} s left)")
            else:
                if frozen is None:
                    frozen = pose if finite else hold
                    self._ho_set_hold(*frozen)
                    self._ho_phase = "HOLD"
                    t_ok, last_reason = None, None
                    lg.warn(f"{tag} PX4 is in OFFBOARD -> holding "
                            f"({frozen[0]:.2f},{frozen[1]:.2f}) at "
                            f"{self._ho_alt():.2f} m, checking for "
                            f"{self._ho_settle:.1f} s. Sticks centred, do not "
                            "touch them.")
                reason = (self._ho_problem(frozen) if finite
                          else "position estimate not finite")
                if reason is None:
                    t_ok = t_ok or now
                    if now - t_ok >= self._ho_settle:
                        self._ho_phase = "ACCEPTED"
                        self._ho_entry = frozen
                        lg.warn(f"{tag} HANDOFF ACCEPTED at ({frozen[0]:.2f},"
                                f"{frozen[1]:.2f}) alt {self._ho_alt():.2f} m, yaw "
                                f"{math.degrees(frozen[3]):.0f} deg ENU — the program "
                                "flies from here. Switch to POSITION to take over.")
                        return frozen
                else:
                    t_ok = None
                    if reason != last_reason or now - last_msg >= 3.0:
                        last_msg, last_reason = now, reason
                        lg.warn(f"{tag} NOT taking over: {reason}. Holding the "
                                "switch point; switch back to POSITION to fly by "
                                "hand.")
            time.sleep(dt)
        return None
