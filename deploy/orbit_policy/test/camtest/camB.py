#!/usr/bin/env python3
"""
camB.py — 測試 B（2026-10-06 相機影像中斷排查）：真正的 OrbitFlightNode（真 v2 policy、影子模式）
＋ 假 PX4（offline_fake_px4_orbit.py）＋ 腳本化飛手 ＋ **真的 Gemini 2 影像**。

不改 ~/drone_ws_jeremy 的任何檔案：直接 import 離線測試工具 offline_run_orbit_mission.py，在本檔裡
  1. 假 PX4 不發假影像（camera_on = False），飛行程式改收真相機的 /camera/color/image_raw 與 camera_info
  2. 影子模式拉長（shadow_time_s），整體時限拉長（原工具寫死 240 s）
  3. 紀錄寫到輸出資料夾（不寫進工作區的 test/mission_logs）
  4. 另外記下飛行程式「自己」每收到一張影像的時間（node_frames.csv），和獨立監看程式比對
沒有 MAVROS、沒有真 PX4：不可能讓飛機解鎖。

用法（Jetson；ROS_DOMAIN_ID、ROS_LOCALHOST_ONLY 要和相機驅動相同；見 testB.sh）：
  env/bin/python camB.py <輸出資料夾> [影子秒數 540] [總時限秒數 780]
"""
import datetime
import os
import sys
import threading
import time

OUT = os.path.abspath(sys.argv[1])
SHADOW_S = float(sys.argv[2]) if len(sys.argv) > 2 else 540.0
LIMIT_S = float(sys.argv[3]) if len(sys.argv) > 3 else SHADOW_S + 240.0
GAP_S = 0.5                                  # 和飛行程式 image_stale_s 相同
os.makedirs(OUT, exist_ok=True)

TEST_DIR = os.path.expanduser("~/drone_ws_jeremy/orbit_policy/test")
sys.path.insert(0, TEST_DIR)
sys.argv = sys.argv[:1]
import offline_run_orbit_mission as M          # noqa: E402  也會把 takeoff_land* 的 src 加進 sys.path
import rclpy                                    # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402


def hms(t):
    return datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S.%f")[:-3]


def say(msg):
    print(f"[camB {hms(time.time())}] {msg}", flush=True)


# 1. 假 PX4 不發假影像
_orig_fake_init = M.FakePX4Orbit.__init__


def _fake_init(self, sc):
    _orig_fake_init(self, sc)
    self.camera_on = False


M.FakePX4Orbit.__init__ = _fake_init

# 4. 記下飛行程式自己收到每張影像的時間（建立節點之前改類別，訂閱綁到的就是這個版本）
_arrivals = []
_orig_cb_image = M.OrbitFlightNode._cb_image


def _cb_image(self, msg):
    _arrivals.append((time.time(), msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9))
    _orig_cb_image(self, msg)


M.OrbitFlightNode._cb_image = _cb_image


def main():
    sc = dict(M.SCENARIOS["real_shadow"])
    params = dict(gps_stable_dur=1.0, gps_wait_timeout=30.0, connect_timeout=30.0,
                  status_period_s=5.0, color_output=False, cmd_hz=50,
                  baro_settle_window_s=5.0, ekf_window_s=3.0, ground_gate_timeout_s=60.0,
                  policy_mode="shadow", warmup_steps=40, shadow_time_s=SHADOW_S,
                  handoff_settle_s=2.0, hover_time=2.0, end_hover_s=3.0,
                  log_dir=os.path.join(OUT, "orbit_logs"))
    argv = ["--ros-args"]
    for k, v in params.items():
        argv += ["-p", f"{k}:={str(v).lower() if isinstance(v, bool) else v}"]
    rclpy.init(args=argv)
    fake = M.FakePX4Orbit(dict(start_xy=M.START_XY, start_yaw=M.START_YAW))
    node = M.OrbitFlightNode()
    node._ekf_pre_wait = 2.0
    pilot = M.Pilot(fake, sc)
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(fake)
    ex.add_node(node)
    th = threading.Thread(target=node.run_sequence, daemon=True)
    th.start()
    say(f"started: shadow {SHADOW_S:.0f} s, limit {LIMIT_S:.0f} s, fake camera OFF (real Gemini 2)")
    t0 = time.time()
    t_status = 0.0
    n_seen = 0
    gap_start = None
    gaps = []
    max_gap = 0.0
    last_phase = None
    try:
        while rclpy.ok() and th.is_alive() and time.time() - t0 < LIMIT_S:
            ex.spin_once(timeout_sec=0.02)
            pilot.step(node)
            now = time.time()
            last = _arrivals[-1][0] if _arrivals else None
            if last is not None:
                age = now - last
                if age > GAP_S and gap_start is None:
                    gap_start = last
                    say(f"NODE IMAGE GAP started: no image since {hms(last)} "
                        f"(phase {node._phase_name}, mission {getattr(node, '_mission', None)})")
                elif age <= GAP_S and gap_start is not None:
                    g = last - gap_start
                    gaps.append((gap_start, last))
                    say(f"NODE IMAGE GAP ended: {g:.2f} s ({hms(gap_start)} -> {hms(last)})")
                    gap_start = None
            phase = (node._phase_name, getattr(node, "_mission", None), getattr(node, "_ho_phase", None))
            if phase != last_phase:
                say(f"phase {phase[0]} | mission {phase[1]} | handoff {phase[2]} | fake mode {fake.mode} "
                    f"armed {fake.armed} z {fake.z:.2f}")
                last_phase = phase
            if now - t_status >= 10.0:
                t_status = now
                n = len(_arrivals)
                rate = (n - n_seen) / 10.0 if n_seen else 0.0
                n_seen = n
                if len(_arrivals) > 1:
                    max_gap = max(max_gap, max(b[0] - a[0] for a, b in zip(_arrivals[-400:], _arrivals[-399:])))
                steps = getattr(getattr(node, "_policy", None), "n_act", None)
                say(f"status: images {n} ({rate:.1f} Hz last 10 s), since last "
                    f"{(now - last) if last else float('inf'):.2f} s, max gap so far {max_gap:.2f} s, "
                    f"policy steps {steps}, phase {node._phase_name}")
    except KeyboardInterrupt:
        say("Ctrl-C")
    finally:
        if gap_start is not None:
            say(f"STILL IN A GAP at the end: no image since {hms(gap_start)}")
        say(f"node thread alive: {th.is_alive()}; elapsed {time.time() - t0:.0f} s")
        steps = sorted(getattr(node, "_stats", {}).get("step_ms", []))
        if steps:
            say(f"policy steps {len(steps)}: median {steps[len(steps) // 2]:.1f} ms, max {steps[-1]:.1f} ms")
        with open(os.path.join(OUT, "node_frames.csv"), "w") as f:
            f.write("arrival_epoch,stamp_epoch\n")
            for a, s in _arrivals:
                f.write(f"{a:.6f},{s:.6f}\n")
        say(f"node received {len(_arrivals)} images; gaps > {GAP_S} s: {len(gaps)}")
        for a, b in gaps:
            say(f"  gap {b - a:.2f} s: {hms(a)} -> {hms(b)}")
        # 節點結束時通常已 rclpy.shutdown()；沒結束（時限到）就自己收
        if th.is_alive():
            say("time limit reached while the node is still running -> shutting down")
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception as e:                  # noqa: BLE001
            say(f"shutdown: {e!r}")


if __name__ == "__main__":
    main()
