#!/usr/bin/env python3
"""Run ONE offline mission scenario: fake PX4 + a real flight node class in
the same process. Prints a JSON summary line at the end (prefix RESULT).

usage: run_mission.py <scenario-name>
"""
import json
import math
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/drone_ws_jeremy/src/takeoff_land_barometer"))
sys.path.insert(0, os.path.expanduser("~/drone_ws_jeremy/src/forward_move_barometer"))

import rclpy                                   # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from offline_fake_px4 import FakePX4                   # noqa: E402

_PX4_BARO = {"EKF2_HGT_REF": 0, "EKF2_GPS_CTRL": 5, "EKF2_BARO_CTRL": 1}   # NEW (2026-09-15)

SCENARIOS = {
    # takeoff_land_barometer, slow EKF drift + wander (old gate would refuse: spread 0.4 m/5 s? no —
    # wander 0.25 m amp / 30 s period gives ~0.1 m per 5 s; the drift is what matters in flight)
    "tl_nominal": dict(node="tl", ekf_drift_rate=-0.025, ekf_wander_amp=0.15, params=dict(
        target_alt=2.0, hover_time=10.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5)),
    # EKF jumps +1.5 m during hover and -1.5 m later
    "tl_jump": dict(node="tl", ekf_jumps=[(36.0, +1.5), (42.0, -2.5)], params=dict(
        target_alt=2.0, hover_time=20.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5)),
    # barometer stream dies during hover -> expect sanity abort AUTO.LAND
    "tl_baro_lost": dict(node="tl", baro_off_at=50.0, params=dict(
        target_alt=2.0, hover_time=20.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5)),
    # kill switch during takeoff (inherited path must still work)
    "tl_kill": dict(node="tl", kill_at=40.0, params=dict(
        target_alt=2.0, hover_time=10.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5)),
    # forward_move_barometer nominal with drift
    "fm_nominal": dict(node="fwd", ekf_drift_rate=+0.02, params=dict(
        target_alt=2.0, hover_time=5.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5,
        forward_distance=1.5, forward_speed=0.3, forward_hold_time=2.0)),
    # EKF z far from zero and jittery-but-slow: barometer package must accept, gate on baro
    "tl_bigoffset": dict(node="tl", ekf_bias0=-45.0, ekf_wander_amp=0.2, ekf_wander_period=40.0, params=dict(
        target_alt=1.5, hover_time=6.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5)),
    # ── NEW (2026-09-14): ground-gate changes (takeoff_land/ground_gate.py) ──
    # noisy AND drifting EKF z: the raw peak-to-peak is often above the 0.5 m
    # limit, detrended jitter ~0.06 m and trend ~0.30 m pass -> must fly
    "tl_noisy_drift": dict(node="tl", ekf_noise=0.06, ekf_drift_rate=0.06, params=dict(
        target_alt=2.0, hover_time=8.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5)),
    # barometer still settling (-0.03 m/s, like the Pixhawk warm-up): the
    # settle check must refuse, never arm
    "tl_baro_warmup": dict(node="tl", baro_drift_rate=-0.03, params=dict(
        target_alt=2.0, hover_time=8.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5)),
    # ORIGINAL takeoff_land (EKF altitude), z = -45 m on a quiet ground: the old
    # |z| <= 1.0 check refused; with a barometer it is not used -> must fly
    "orig_bigoffset": dict(node="orig", ekf_bias0=-45.0, params=dict(
        target_alt=2.0, hover_time=6.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=1.5,
        max_ground_z=1.0)),
    # ORIGINAL takeoff_land, EKF z following a GPS wander (1.2 m / 60 s) while
    # the barometer is still: must refuse, never arm
    "orig_wander": dict(node="orig", ekf_wander_amp=1.2, ekf_wander_period=60.0, params=dict(
        target_alt=2.0, hover_time=6.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=1.5)),
    # ── NEW (2026-09-14 BAROSLOW): what the 2026-09-14 flights showed ──────
    # the barometer reads 2.5 m HIGH for 12 s during the hover (ULog 100-102:
    # 1.5-2.9 m for 10-25 s). First version: the loop pushed the drone to the
    # ground. Revision: the dip is bounded by gain*(1-exp(-t/tau)), ~0.6 m.
    "tl_baro_transient": dict(node="tl", baro_transient=dict(delay=8.0, rise=2.0, hold=12.0, fall=6.0, amp=2.5),
        params=dict(target_alt=2.0, hover_time=30.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5)),
    # the error starts DURING THE CLIMB (1.5 s after lift-off), like the real
    # flights: the first version had no altitude check there
    "tl_baro_transient_climb": dict(node="tl", baro_transient=dict(delay=1.5, rise=2.0, hold=15.0, fall=6.0, amp=2.5),
        params=dict(target_alt=2.0, hover_time=25.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5)),
    # same with baro_gain 1.0 (the replay's best average) for comparison
    "tl_baro_transient_g1": dict(node="tl", baro_transient=dict(delay=8.0, rise=2.0, hold=12.0, fall=6.0, amp=2.5),
        params=dict(target_alt=2.0, hover_time=30.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5,
                    baro_gain=1.0)),
    # tl_nominal's slow GPS drift with baro_gain 1.0 (tl_nominal runs the default)
    "tl_nominal_g1": dict(node="tl", ekf_drift_rate=-0.025, ekf_wander_amp=0.15, params=dict(
        target_alt=2.0, hover_time=10.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5, baro_gain=1.0)),
    # ── NEW (2026-09-14 PX4HGT): PX4 height source read through MAVROS ──────
    # PX4 on the barometer (EKF2_HGT_REF 0 + EKF2_GPS_CTRL 5, like 2026-09-14
    # 23:08): the EKF z itself carries a +1.5 m barometer error after the climb
    # (3 s EKF lag). Expect px4_height_source BARO and gain 0.0; the dip that
    # remains is PX4's own reaction to the barometer error, not the program's.
    "tl_px4_baro": dict(node="tl", px4_params={"EKF2_HGT_REF": 0, "EKF2_GPS_CTRL": 5, "EKF2_BARO_CTRL": 1},
        ekf_follows_baro=True, ekf_baro_lag_s=3.0,
        baro_transient=dict(delay=1.5, rise=2.0, hold=15.0, fall=6.0, amp=1.5),
        params=dict(target_alt=2.5, hover_time=25.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5)),
    # MAVROS never mirrors the height parameters: expect UNKNOWN, gain 0.0,
    # and a completed flight (EKF-following, like takeoff_land)
    "tl_px4_unknown": dict(node="tl", px4_params={}, ekf_drift_rate=-0.01, params=dict(
        target_alt=2.0, hover_time=8.0, max_pos_error=1.0, max_vz=1.0, max_alt_error=0.5,
        baro_px4_check_timeout_s=6.0)),
    # ── NEW (2026-09-15 FWDFF): forward-leg tracking with a PX4-like xy loop ──
    # ULog 110-117: position-only setpoints trail forward_speed / MPC_XY_P
    # behind; 0.6 m/s aborted within 1 s at max_pos_error 0.5. The same 8 m
    # leg without (old) and with the speed ramp + velocity feed-forward, PX4
    # on the barometer (0 / 5) like those flights.
    "fwd_03_old": dict(node="fwd", xy_model="px4", px4_params=_PX4_BARO, params=dict(
        target_alt=2.0, hover_time=3.0, max_pos_error=0.5, max_vz=1.0, max_alt_error=0.5,
        forward_distance=8.0, forward_speed=0.3, forward_hold_time=2.0,
        forward_ramp_s=0.0, forward_velocity_ff=False)),
    "fwd_03_ff": dict(node="fwd", xy_model="px4", px4_params=_PX4_BARO, params=dict(
        target_alt=2.0, hover_time=3.0, max_pos_error=0.5, max_vz=1.0, max_alt_error=0.5,
        forward_distance=8.0, forward_speed=0.3, forward_hold_time=2.0,
        forward_ramp_s=1.5, forward_velocity_ff=True)),
    "fwd_06_old": dict(node="fwd", xy_model="px4", px4_params=_PX4_BARO, params=dict(
        target_alt=2.0, hover_time=3.0, max_pos_error=0.5, max_vz=1.0, max_alt_error=0.5,
        forward_distance=8.0, forward_speed=0.6, forward_hold_time=2.0,
        forward_ramp_s=0.0, forward_velocity_ff=False)),
    "fwd_06_ff": dict(node="fwd", xy_model="px4", px4_params=_PX4_BARO, params=dict(
        target_alt=2.0, hover_time=3.0, max_pos_error=0.5, max_vz=1.0, max_alt_error=0.5,
        forward_distance=8.0, forward_speed=0.6, forward_hold_time=2.0,
        forward_ramp_s=1.5, forward_velocity_ff=True)),
}


def main():
    name = sys.argv[1]
    sc = SCENARIOS[name]
    params = dict(gps_stable_dur=2.0, gps_wait_timeout=30.0, connect_timeout=30.0,
                  status_period_s=5.0, color_output=False, cmd_hz=50)
    params.update(sc["params"])
    argv = ["--ros-args"]
    for k, v in params.items():
        argv += ["-p", f"{k}:={str(v).lower() if isinstance(v, bool) else v}"]
    rclpy.init(args=argv)
    fake = FakePX4(sc)
    if sc["node"] == "tl":
        from takeoff_land_barometer.takeoff_land_baro_node import TakeoffLandBaroNode
        node = TakeoffLandBaroNode()
    elif sc["node"] == "orig":   # NEW (2026-09-14): EKF-altitude takeoff_land
        from takeoff_land.takeoff_land_node import TakeoffLandNode
        node = TakeoffLandNode()
    else:
        from forward_move_barometer.forward_move_baro_node import ForwardMoveBaroNode
        node = ForwardMoveBaroNode()

    phases = []
    orig_announce = node._announce_phase
    def _ann(name, detail="", warn=False):
        phases.append((fake.T(), name))
        return orig_announce(name, detail, warn)
    node._announce_phase = _ann
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(fake); ex.add_node(node)
    th = threading.Thread(target=node.run_sequence, daemon=True)
    th.start()
    t0 = time.time()
    while rclpy.ok() and th.is_alive() and time.time() - t0 < 240.0:
        ex.spin_once(timeout_sec=0.05)
    # drain a little
    t1 = time.time()
    while rclpy.ok() and time.time() - t1 < 0.5:
        ex.spin_once(timeout_sec=0.05)

    # summarise
    samples = fake.samples
    t_h = next((t for t, n in phases if n == "HOVER"), None)
    t_l = next((t for t, n in phases if n in ("LANDING", "ABORT", "FORWARD")), None)
    hover = [s for s in samples if t_h is not None and t_l is not None and t_h + 1.0 <= s[0] <= t_l]
    alt_target = params["target_alt"]
    hov_err = max((abs(s[3] - alt_target) for s in hover), default=float("nan"))
    ekf_span = (max(s[4] for s in hover) - min(s[4] for s in hover)) if hover else float("nan")
    # NEW (2026-09-14): lowest / worst TRUE altitude from first reaching the
    # target band until the landing / abort phase (the 2026-09-14 dips)
    t_reach = next((s[0] for s in samples if s[3] >= alt_target - 0.3), None)
    air = [s for s in samples if t_reach is not None and t_l is not None and t_reach <= s[0] <= t_l]
    t_1m = next((s[0] for s in samples if s[3] >= 1.0), None)
    t_end_air = t_l if t_l is not None else (samples[-1][0] if samples else None)
    air1 = [s for s in samples if t_1m is not None and t_end_air is not None and t_1m <= s[0] <= t_end_air]
    # NEW (2026-09-15 FWDFF): forward-leg tracking = distance between the true
    # position and the setpoint the node published, FORWARD phase (incl. HOLD)
    t_f = next((t for t, n in phases if n == "FORWARD"), None)
    t_f_end = next((t for t, n in phases if t_f is not None and t > t_f and n in ("LANDING", "ABORT")), None)
    fwd = [s for s in samples if t_f is not None and len(s) >= 10 and s[0] >= t_f
           and (t_f_end is None or s[0] <= t_f_end) and not math.isnan(s[8])]
    fwd_err = sorted(math.hypot(s[6] - s[8], s[7] - s[9]) for s in fwd)
    out = {
        "scenario": name,
        "phase": node._phase_name,
        "mission": node._mission,
        "armed_end": fake.armed,
        "mode_end": fake.mode,
        "events": fake.log,
        "max_true_alt": round(fake.max_true_alt, 3),
        "hover_max_alt_err": round(hov_err, 3),
        "ekf_z_span_in_hover": round(ekf_span, 3),
        "z_true_end": round(fake.z_true, 3),
        "ground_z_ekf": round(node._ground_z, 3),
        "baro_ready": getattr(getattr(node, "_baro", None), "ready", None),
        "mode_switches": getattr(getattr(node, "_baro", None), "n_mode_switch", None),
        "rewritten": getattr(node._pub_sp, "n_rewritten", None),
        "kill_latched": node._kill_latched,
        "stream_on": node._stream_on,
        "trail_end_xy": [round(fake.x, 2), round(fake.y, 2)],
        "phases": [(round(t, 1), n) for t, n in phases],
        "hover_window": [round(t_h, 1) if t_h else None, round(t_l, 1) if t_l else None],
        "hover_true_alt_min_max": [round(min(s[3] for s in hover), 3), round(max(s[3] for s in hover), 3)] if hover else None,
        "air_min_true_alt": round(min(s[3] for s in air), 3) if air else None,      # NEW (2026-09-14)
        "air_max_abs_err": round(max(abs(s[3] - alt_target) for s in air), 3) if air else None,
        "min_true_alt_after_1m": round(min(s[3] for s in air1), 3) if air1 else None,   # NEW
        "abort_reason": getattr(node, "_abort_reason", None) or getattr(node, "_sanity_reason", None),
        "baro_gain_used": getattr(getattr(node, "_baro", None), "gain", None),   # NEW (2026-09-14 PX4HGT)
        "px4_height_source": getattr(node, "_baro_px4_source", None),            # NEW
        "fwd_track_err_max": round(fwd_err[-1], 3) if fwd_err else None,         # NEW (2026-09-15 FWDFF)
        "fwd_track_err_med": round(fwd_err[len(fwd_err) // 2], 3) if fwd_err else None,
        "fwd_true_dist": (round(math.hypot(fwd[-1][6] - fwd[0][6], fwd[-1][7] - fwd[0][7]), 2)
                          if fwd else None),
    }
    print("RESULT " + json.dumps(out))
    try:
        node.destroy_node(); fake.destroy_node()
    except Exception:
        pass
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
