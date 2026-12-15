#!/usr/bin/env python3
"""Offline tests of takeoff_land_barometer/manual_handoff.py (NEW 2026-09-15
HANDOFF): a stub host node with injected state; _ho_wait_for_pilot() runs in
a thread. No MAVROS, nothing spins, nothing arms.

    source /opt/ros/humble/setup.bash && source ~/drone_ws_jeremy/install/setup.bash
    /usr/bin/python3 offline_test_manual_handoff.py
"""
import math
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import rclpy                                                            # noqa: E402
from rclpy.node import Node                                             # noqa: E402
from takeoff_land_barometer.manual_handoff import ManualHandoffMixin    # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + ("  " + detail if detail else ""))


class FakeBaro:
    def __init__(self):
        self.gain = 0.3

    def set_gain(self, g):
        self.gain = max(0.0, float(g))
        return self.gain


class Host(ManualHandoffMixin, Node):
    GROUND = -6.0

    def __init__(self):
        super().__init__("manual_handoff_test")
        self._armed = False
        self._mode = "POSCTL"
        self._connected = True
        self._cmd_hz = 50
        self._ground_z = self.GROUND
        self._stream_on = False
        self._kill_now = False
        self._kill_latched = False
        self._pos = [1.0, 2.0, self.GROUND]
        self._vel = [0.0, 0.0, 0.0]
        self._yaw = 0.3
        self._baro = FakeBaro()
        self.holds = []
        self._ho_init(1.2)

    def _baro_alt(self):
        return self._pos[2] - self._ground_z

    def _baro_ekf_vz(self):
        return self._vel[2]

    def _ho_set_hold(self, x, y, z, yaw):
        self.holds.append((x, y, z, yaw))

    def fly_to(self, alt):
        """The pilot in POSITION mode: the drone is now at alt."""
        self._pos[2] = self.GROUND + alt


class Waiter:
    def __init__(self, host):
        self.host = host
        self.result = "running"
        self.t_end = None
        self.t0 = time.time()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        self.result = self.host._ho_wait_for_pilot()
        self.t_end = time.time()

    def join(self, timeout):
        self.th.join(timeout)
        return not self.th.is_alive()


def wait_for(cond, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def main():
    # ── H1. parameter defaults and validation ─────────────────────────────
    rclpy.init()
    h = Host()
    got = (h._ho_min_alt, h._ho_max_alt, h._ho_max_vz, h._ho_max_speed,
           h._ho_max_drift, h._ho_settle, h._ho_timeout)
    check("H1: defaults 1.2 / 4.0 m, 0.3 / 0.5 m/s, 0.5 m, 2 s, 900 s",
          got == (1.2, 4.0, 0.3, 0.5, 0.5, 2.0, 900.0), str(got))
    check("H1: defaults accepted", h._ho_params_problem() is None, str(h._ho_params_problem()))
    h._ho_min_alt = 4.5
    check("H1: handoff_min_alt >= handoff_max_alt rejected", h._ho_params_problem() is not None)
    h._ho_min_alt = 0.3
    check("H1: handoff_min_alt < 0.5 rejected", h._ho_params_problem() is not None)
    h._ho_min_alt = 1.2
    h._ho_max_vz = 0.0
    check("H1: handoff_max_vz 0 rejected", h._ho_params_problem() is not None)
    h._ho_max_vz = 0.3
    h._ho_settle = 0.2
    check("H1: handoff_settle_s 0.2 rejected", h._ho_params_problem() is not None)
    h._ho_settle = 2.0
    check("H1: phase PREFLIGHT, stream off before the wait",
          h._ho_phase == "PREFLIGHT" and h._stream_on is False and not h.holds)

    # ── H2. gain, refusal when armed ──────────────────────────────────────
    h._ho_force_zero_gain()
    check("H2: barometric correction gain 0.3 -> 0", h._baro.gain == 0.0)
    check("H2: disarmed -> start allowed", h._ho_refuse_if_armed("at start") is True)
    h._armed = True
    check("H2: armed -> start refused", h._ho_refuse_if_armed("at start") is False)
    h.destroy_node()
    rclpy.shutdown()

    rclpy.init(args=["--ros-args", "-p", "handoff_settle_s:=1.0",
                     "-p", "handoff_timeout_s:=3.0"])

    # ── H3. FOLLOW, then OFFBOARD on the ground while disarmed -> HOLD ────
    h = Host()
    w = Waiter(h)
    check("H3: stream on, phase FOLLOW", wait_for(lambda: h._stream_on and h._ho_phase == "FOLLOW", 1.0))
    h._pos[0] = 1.5
    time.sleep(0.1)
    last = h.holds[-1] if h.holds else None
    check("H3: FOLLOW setpoint = the current pose",
          last is not None and abs(last[0] - 1.5) < 1e-9 and abs(last[2] - Host.GROUND) < 1e-9
          and abs(last[3] - 0.3) < 1e-9, str(last))
    h._mode = "OFFBOARD"
    check("H3: PX4 in OFFBOARD -> HOLD", wait_for(lambda: h._ho_phase == "HOLD", 1.0))
    frozen = h.holds[-1]
    h._pos[0] = 1.8
    time.sleep(1.5)
    check("H3: setpoint frozen while HOLD (the pose moved 0.3 m, the setpoint did not)",
          h.holds[-1] == frozen and abs(frozen[0] - 1.5) < 1e-9, str(h.holds[-1]))
    check("H3: disarmed -> not taken over", w.result == "running" and h._ho_phase == "HOLD")

    # ── H4. back to POSITION -> FOLLOW; armed but too low -> not taken over
    h._mode = "POSCTL"
    check("H4: POSITION again -> FOLLOW, setpoint follows the drone again",
          wait_for(lambda: h._ho_phase == "FOLLOW" and abs(h.holds[-1][0] - 1.8) < 1e-9, 1.0))
    h._armed = True
    h.fly_to(0.8)
    time.sleep(0.1)
    h._mode = "OFFBOARD"
    time.sleep(1.8)
    check("H4: altitude 0.8 m (< 1.2) -> not taken over", w.result == "running" and h._ho_phase == "HOLD")

    # ── H5. 1.6 m but still climbing -> only accepted once still ──────────
    h._mode = "POSCTL"
    wait_for(lambda: h._ho_phase == "FOLLOW", 1.0)
    h.fly_to(1.6)
    h._vel[2] = 0.5
    time.sleep(0.1)
    h._mode = "OFFBOARD"
    time.sleep(1.6)
    check("H5: |vz| 0.5 > 0.3 -> not taken over", w.result == "running")
    t_still = time.time()
    h._vel[2] = 0.0
    ok = w.join(3.0)
    dur = (w.t_end or time.time()) - t_still
    check("H5: still -> ACCEPTED after handoff_settle_s (1 s)",
          ok and w.result is not None and w.result != "running" and h._ho_phase == "ACCEPTED"
          and 0.95 <= dur <= 1.5, f"{dur:.2f} s")
    check("H5: returns the pose at the switch, stored as _ho_entry",
          isinstance(w.result, tuple) and abs(w.result[2] - (Host.GROUND + 1.6)) < 1e-9
          and abs(w.result[0] - 1.8) < 1e-9 and h._ho_entry == w.result, str(w.result))
    h.destroy_node()

    # ── H6. drift, speed, link, kill switch -> not taken over ─────────────
    h = Host()
    h._armed = True
    h.fly_to(2.0)
    w = Waiter(h)
    wait_for(lambda: h._ho_phase == "FOLLOW", 1.0)
    time.sleep(0.1)
    h._mode = "OFFBOARD"
    wait_for(lambda: h._ho_phase == "HOLD", 1.0)
    h._pos[0] += 0.7
    time.sleep(1.6)
    check("H6: 0.7 m from the switch point (> 0.5) -> not taken over", w.result == "running")
    h._pos[0] -= 0.7
    h._vel[0] = 0.8
    time.sleep(1.6)
    check("H6: horizontal speed 0.8 m/s (> 0.5) -> not taken over", w.result == "running")
    h._vel[0] = 0.0
    h._pos[2] += 0.7
    time.sleep(1.6)
    check("H6: 0.7 m above the switch point -> not taken over", w.result == "running")
    h._pos[2] -= 0.7
    h._connected = False
    time.sleep(1.6)
    check("H6: FCU link lost -> not taken over", w.result == "running")
    h._connected = True
    h._kill_now = True
    time.sleep(1.6)
    check("H6: kill switch engaged -> not taken over", w.result == "running")

    # ── H7. kill latched -> the wait returns None ─────────────────────────
    h._kill_latched = True
    ok = w.join(1.0)
    check("H7: kill switch latched -> returns None, phase KILL",
          ok and w.result is None and h._ho_phase == "KILL")
    h.destroy_node()

    # ── H8. the timeout counts FOLLOW time only ───────────────────────────
    h = Host()
    w = Waiter(h)
    ok = w.join(4.5)
    dur = (w.t_end or time.time()) - w.t0
    check("H8: 3 s in FOLLOW -> returns None, phase TIMEOUT",
          ok and w.result is None and h._ho_phase == "TIMEOUT" and 2.9 <= dur <= 4.0, f"{dur:.2f} s")
    h.destroy_node()
    h = Host()
    w = Waiter(h)
    wait_for(lambda: h._ho_phase == "FOLLOW", 1.0)
    h._mode = "OFFBOARD"
    time.sleep(4.5)
    check("H8: HOLD (OFFBOARD, not taken over) never times out",
          w.result == "running" and h._ho_phase == "HOLD")
    h._kill_latched = True
    w.join(1.0)
    h.destroy_node()

    # ── H9. a non-finite pose is never streamed ───────────────────────────
    h = Host()
    w = Waiter(h)
    wait_for(lambda: h._ho_phase == "FOLLOW", 1.0)
    time.sleep(0.1)
    last = h.holds[-1]
    h._pos[2] = float("nan")
    time.sleep(0.3)
    check("H9: NaN z in FOLLOW -> the last finite setpoint is kept",
          all(all(math.isfinite(v) for v in s) for s in h.holds) and h.holds[-1] == last)
    h._mode = "OFFBOARD"
    wait_for(lambda: h._ho_phase == "HOLD", 1.0)
    time.sleep(1.5)
    check("H9: NaN pose at the switch -> frozen at the last finite pose, not taken over",
          h.holds[-1] == last and w.result == "running")
    h._kill_latched = True
    w.join(1.0)
    h.destroy_node()
    rclpy.shutdown()

    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
