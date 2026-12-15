#!/usr/bin/env python3
"""跑一個 orbit_flight_node 的離線任務（2026-09-23）：假 PX4（offline_fake_px4_orbit.py）+ 腳本化
飛手 + 真正的 OrbitFlightNode（只把 policy 換成 offline_stub_policy.py 的手寫控制器），同一個行程。
沒有硬體、沒有 MAVROS、不會解鎖任何東西。印出 RESULT json、每項檢查，最後 RESULT_OK / RESULT_FAIL。

用法（系統 Python + ROS 2；桌機 Jazzy、Jetson Humble 都可以）：
    DRONE_WS_JEREMY=~/drone_ws_jeremy ROS_DOMAIN_ID=91 python3 offline_run_orbit_mission.py active_ok
DRONE_WS_JEREMY：takeoff_land、takeoff_land_barometer 的來源（<ws>/src/<套件>）。
"""
import json
import math
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ORBIT_DIR = os.path.dirname(HERE)
WS = os.path.expanduser(os.environ.get("DRONE_WS_JEREMY", "~/drone_ws_jeremy"))
for pkg in ("takeoff_land", "takeoff_land_barometer"):
    sys.path.insert(0, os.path.join(WS, "src", pkg))
sys.path.insert(0, ORBIT_DIR)
sys.path.insert(0, HERE)

import rclpy                                            # noqa: E402
from rclpy.executors import MultiThreadedExecutor       # noqa: E402

from offline_fake_px4_orbit import FakePX4Orbit         # noqa: E402
from offline_stub_policy import StubOrbitPolicy         # noqa: E402
from orbit_flight_node import OrbitFlightNode           # noqa: E402

START_XY, START_YAW = (3.0, -1.0), 0.8

# 每個情境：mode（shadow/active）、stub 行為、飛手（高度、偏差、重試）、ORBIT 開始後 at 秒的事件、預期
SCENARIOS = {
    # ── 正常
    "shadow_ok":       dict(mode="shadow"),
    "active_ok":       dict(mode="active"),
    "active_ok_ccw":   dict(mode="active", params=dict(instruction=1)),
    # ── 飛手接手（最重要）：撥 POSITION、撥 Land、kill、任務中動作
    "active_takeover": dict(mode="active", event=("pilot_mode", "POSCTL", 5.0)),
    "active_land_sw":  dict(mode="active", event=("pilot_mode", "AUTO.LAND", 5.0)),
    "active_kill":     dict(mode="active", event=("kill", None, 5.0)),
    "shadow_takeover": dict(mode="shadow", event=("pilot_mode", "POSCTL", 5.0)),
    "kill_wait":       dict(mode="active", kill_in_wait=True),
    # ── policy 本身出問題 → 煞停、懸停、降落
    "active_stall":    dict(mode="active", behaviour="stall"),
    "active_wrong":    dict(mode="active", behaviour="wrong_way"),
    "active_hang":     dict(mode="active", behaviour="hang"),
    "active_nan":      dict(mode="active", behaviour="nan"),
    "active_slow":     dict(mode="active", behaviour="slow"),
    "active_cam_lost": dict(mode="active", event=("camera_off", None, 5.0)),
    # ── 超出安全範圍 → 先換位置 setpoint 再 AUTO.LAND
    "active_drift":    dict(mode="active", behaviour="drift_out"),
    "active_sink":     dict(mode="active", behaviour="sink"),
    "active_tilt":     dict(mode="active", behaviour="tilt"),
    "active_pose_lost": dict(mode="active", event=("pose_off", None, 5.0)),
    # ── 連線、上鎖
    "active_link":     dict(mode="active", event=("link_loss", None, 5.0)),
    "active_disarm":   dict(mode="active", event=("disarm", None, 5.0)),
    # ── 接手條件
    "handoff_yaw":     dict(mode="shadow", pilot_dyaw=30.0, retry=True),
    "handoff_offset":  dict(mode="shadow", pilot_dxy=(1.2, 0.0), retry=True),
    # ── 半自動接手（2026-10-01 ASSIST）：撥 OFFBOARD 後程式自己把高度調到 0.75 m（取代 SHADOWBAND 的
    #    handoff_high／handoff_low／handoff_act_high：高度不對不再拒絕，而是程式移過去）
    "assist_ground":   dict(mode="shadow", ground_switch=True),            # 地上解鎖就撥 OFFBOARD → 程式起飛
    "assist_ground_act": dict(mode="active", ground_switch=True),
    "assist_high":     dict(mode="shadow", pilot_alt=1.5),                 # 空中太高 → 程式往下
    "assist_low":      dict(mode="shadow", pilot_alt=0.40),                # 空中太低 → 程式往上
    "assist_act_high": dict(mode="active", pilot_alt=1.1),
    "assist_takeover": dict(mode="shadow", ground_switch=True, assist_event=("pilot_mode", "POSCTL"),
                            params=dict(handoff_timeout_s=8.0)),          # 爬升中撥 POSITION
    "assist_kill":     dict(mode="shadow", ground_switch=True, assist_event=("kill", None)),
    "assist_noliftoff": dict(mode="shadow", ground_switch=True, fake=dict(no_lift=True), after_disarm="POSCTL",
                             params=dict(handoff_timeout_s=8.0)),         # 飛不起來（沒裝槳）
    "assist_off":      dict(mode="shadow", pilot_alt=1.5, retry=True, params=dict(assist_handoff=False)),  # 舊做法
    # ── 解鎖時重記起點（2026-10-01 ANCHOR）：解鎖前估計值往北漂 1 m（0.05 m/s × 20 s），飛機沒動
    "anchor_drift":    dict(mode="shadow", ground_switch=True, arm_delay=20.0, drift=(0.0, 0.05)),
    "anchor_drift_old": dict(mode="shadow", ground_switch=True, arm_delay=20.0, drift=(0.0, 0.05), giveup_s=8.0,
                             params=dict(start_anchor="preflight", handoff_timeout_s=30.0)),  # 舊做法 → 拒絕
    # （handoff_timeout_s 只算 PX4 不在 OFFBOARD 的時間；解鎖前的 20 s 也算在內，所以要 > 20）
    "anchor_rotated":  dict(mode="shadow", ground_switch=True, arm_delay=7.0, rotate_deg=20.0,
                            after_disarm="POSCTL", params=dict(handoff_timeout_s=8.0)),     # 解鎖前被轉 20°
    "prflt_disarm":    dict(mode="shadow", ground_switch=True, prflt_wait=True),  # 解鎖後 10 s 沒撥 → PX4 自己上鎖
    # 解鎖前氣壓計（EKF z）往上漂 0.6 m，飛機沒動：地面基準在解鎖時重記 → 仍飛到真正離地 0.75 m
    "anchor_baro":     dict(mode="shadow", ground_switch=True, arm_delay=5.5, bias_step=0.6),
    # ── PREFLIGHT 拒絕
    "pre_armed":       dict(mode="shadow", fake=dict(armed_at_start=True), preflight_refuse=True),
    "pre_bad_cam":     dict(mode="shadow", fake=dict(cam_fx=462.956), preflight_refuse=True),
    "pre_bgr_cam":     dict(mode="shadow", fake=dict(cam_encoding="bgr8")),
    "pre_bad_param":   dict(mode="active", params=dict(handoff_max_alt=1.5), preflight_refuse=True),
    "pre_active_shadow_band": dict(mode="active", params=dict(handoff_min_alt=0.9, handoff_max_alt=1.35),
                                   preflight_refuse=True),   # SHADOWBAND：實飛不得用影子帶
    "pre_slow":        dict(mode="active", behaviour="slow", stub=dict(slow_step=0), preflight_refuse=True),
    # ── 程式自己解鎖（2026-10-19 AUTOARM）：auto=True → auto_arm:=true、假 PX4 接受節點的解鎖（cmd_arm）。
    #    rc_mode = 模式開關一開始的位置（1499 Offboard、1933 Position）；init_mode = PX4 一開始的模式
    #    （開關在 OFFBOARD 時 PX4 未解鎖就顯示 OFFBOARD）；時間都從程式進入 ARMING 開始算
    "auto_shadow_ok":  dict(mode="shadow", auto=True, fake=dict(rc_mode=1933), flip_after=6.0),  # 準備好再撥
    "auto_switch_on":  dict(mode="shadow", auto=True, fake=dict(rc_mode=1499, init_mode="OFFBOARD")),  # 一直放 OFFBOARD
    "auto_active_ok":  dict(mode="active", auto=True, fake=dict(rc_mode=1499, init_mode="POSCTL")),  # 程式要求 OFFBOARD
    "auto_takeover_climb": dict(mode="shadow", auto=True, fake=dict(rc_mode=1499, init_mode="OFFBOARD"),
                                aa_switch=1933),          # 爬升中撥 POSITION → 程式結束
    "auto_land_sw_climb": dict(mode="shadow", auto=True, fake=dict(rc_mode=1499, init_mode="OFFBOARD"),
                               aa_switch=1065),           # 爬升中撥 Land → 程式結束、PX4 降落
    "auto_thr_move":   dict(mode="shadow", auto=True, fake=dict(rc_mode=1499, init_mode="OFFBOARD", rc_thr=920),
                            thr_after_arm=(1.5, 1353)),   # 油門在最低就解鎖了，解鎖後才推到中間 → PX4 切 POSITION
    "auto_kill_wait":  dict(mode="shadow", auto=True, fake=dict(rc_mode=1933), kill_at=2.0),
    "auto_noliftoff":  dict(mode="shadow", auto=True, fake=dict(rc_mode=1499, init_mode="OFFBOARD", no_lift=True)),
    "auto_rotated":    dict(mode="shadow", auto=True, fake=dict(rc_mode=1933), rotate_at=1.0, rotate_deg=20.0,
                            flip_after=7.0),              # 等待中飛機被轉 20° → 不解鎖
    "auto_arm_denied": dict(mode="shadow", auto=True, fake=dict(rc_mode=1499, init_mode="OFFBOARD", deny_arm=True)),
    "auto_offboard_denied": dict(mode="shadow", auto=True,
                                 fake=dict(rc_mode=1499, init_mode="POSCTL", deny_offboard=True)),
    "auto_timeout":    dict(mode="shadow", auto=True, fake=dict(rc_mode=1933), params=dict(auto_arm_timeout_s=30.0)),
    "auto_require_thr": dict(mode="shadow", auto=True, fake=dict(rc_mode=1499, init_mode="OFFBOARD", rc_thr=920),
                             thr_mid_at=7.0, params=dict(auto_arm_require_throttle_mid=True)),
    "auto_active_takeover": dict(mode="active", auto=True, fake=dict(rc_mode=1499, init_mode="OFFBOARD"),
                                 event=("switch", 1933, 5.0)),
    "auto_active_kill": dict(mode="active", auto=True, fake=dict(rc_mode=1499, init_mode="OFFBOARD"),
                             event=("kill", None, 5.0)),
    "pre_auto_bad_slot": dict(mode="shadow", auto=True, fake=dict(px4_params={"COM_FLTMODE4": 2}),
                              preflight_refuse=True),     # 開關 OFFBOARD 那一格在 PX4 是 Position → 拒絕
    "pre_auto_no_assist": dict(mode="shadow", auto=True, params=dict(assist_handoff=False), preflight_refuse=True),
    # ── 真正的 policy（torch、GPU、CLIP 背景執行緒；Jetson 上用 orbit_policy/env 的 Python 跑）。
    #    假相機只有漸層圖，policy 在 active 會怎麼飛無法預期：只檢查安全機制與 20 Hz
    "real_shadow":     dict(mode="shadow", real=True),
    "real_active":     dict(mode="active", real=True),
}


class StubNode(OrbitFlightNode):
    """真正的 OrbitFlightNode，只換 policy（不載入 torch）與影像前處理。"""

    def __init__(self, stub_kwargs):
        self._stub_kwargs = stub_kwargs
        super().__init__()
        self._ekf_pre_wait = 2.0            # baro_altitude 的地面等待前置時間（預設 10 s）

    def _make_policy(self):
        return StubOrbitPolicy(**self._stub_kwargs)

    def _prepare_image(self, rgb):
        return rgb


class Pilot:
    """飛手與事件腳本。step(node) 在測試的 spin 迴圈裡呼叫。"""

    def __init__(self, fake, sc):
        self.f = fake
        self.sc = sc
        self.state = "wait"
        self.early_tried = False
        # 2026-10-01 ASSIST：影子與實飛的接手帶都是 0.55～0.95 m，飛手預設高度 = 帶中間
        self.ok_alt = 0.75
        self.alt = sc.get("pilot_alt", self.ok_alt)
        # FOLLOW 之後幾秒才解鎖（真實飛手看到 WAIT PILOT 後才解鎖；解鎖時重記起點用解鎖前 2～4 s 的位姿）
        self.arm_delay = sc.get("arm_delay", 3.5)
        self.t_follow = None
        self.rotated = False
        self.prflt_state = None
        self.t_prflt = None
        self.giveup_done = False
        self.after_disarm_done = False
        self.bias_done = False
        self.reasons_seen = set()          # 程式說過的每一種拒絕原因（_ho_last_reason 只留最後一個）
        self.z_orbit = None              # ORBIT／SHADOW 開始時的真實高度
        dx, dy = sc.get("pilot_dxy", (0.0, 0.0))
        self.target = [START_XY[0] + dx, START_XY[1] + dy, self.alt,
                       START_YAW + math.radians(sc.get("pilot_dyaw", 0.0))]
        self.retried = False
        self.steady = None
        self.t_state = None
        self.t_orbit = None
        self.event_done = False
        self.t_event = None
        self.t_switch = []
        self.notes = []
        # NEW (2026-10-19 AUTOARM)
        self.t_ready = None              # 程式進入 ARMING 的時間
        self.t_flip = None
        self.t_arm = None
        self.t_thr_mid = None
        self.flip_done = self.kill_done = self.thr_done = self.thr_mid_done = False

    def note(self, s):
        self.notes.append((round(self.f.T(), 1), s))

    def step_auto(self, node):
        """AUTOARM 情境的飛手：只動模式開關、油門、kill；從不用 SwD 解鎖。"""
        f, sc = self.f, self.sc
        now = f.T()
        ho = getattr(node, "_ho_phase", None)
        r = getattr(node, "_ho_last_reason", None)
        if r:
            self.reasons_seen.add(r)
        if self.t_ready is None:
            if ho == "ARMING":
                self.t_ready = now
                self.note("program in ARMING (streaming)")
            return
        el = now - self.t_ready
        if sc.get("kill_at") is not None and not self.kill_done and el >= sc["kill_at"]:
            self.kill_done, self.t_event = True, now
            f.kill = 1933
            self.note("kill switch engaged while the program waits")
        if sc.get("rotate_deg") and not self.rotated and el >= sc.get("rotate_at", 1.0):
            self.rotated = True
            f.yaw += math.radians(sc["rotate_deg"])
            self.note(f"drone rotated {sc['rotate_deg']:.0f} deg by hand on the ground")
        if sc.get("thr_mid_at") is not None and not self.thr_mid_done and el >= sc["thr_mid_at"]:
            self.thr_mid_done, self.t_thr_mid = True, now
            f.pilot(throttle=1353)
            self.note("throttle to the middle (1353 us)")
        if sc.get("flip_after") is not None and not self.flip_done and el >= sc["flip_after"]:
            self.flip_done, self.t_flip = True, now
            f.pilot(switch=1499)
            self.note("mode switch to OFFBOARD")
        if f.armed and self.t_arm is None:
            self.t_arm = now
            self.note(f"armed (mode {f.mode})")
        if self.t_arm is not None:
            ta = sc.get("thr_after_arm")
            if ta and not self.thr_done and now - self.t_arm >= ta[0]:
                self.thr_done, self.t_event = True, now
                f.pilot(throttle=ta[1])
                self.note(f"throttle moved to {ta[1]} us after the arm")
            if sc.get("aa_switch") and not self.event_done and ho == "ASSIST" and f.z > 0.3:
                self.event_done, self.t_event = True, now
                f.pilot(switch=sc["aa_switch"])
                self.note(f"mode switch to {sc['aa_switch']} us during the take-off at {f.z:.2f} m")
        if getattr(node, "_mission", None) in ("ORBIT", "SHADOW"):
            self.t_orbit = self.t_orbit or now
            if self.z_orbit is None:
                self.z_orbit = f.z
        ev = sc.get("event")
        if ev and self.t_orbit is not None and not self.event_done and now - self.t_orbit >= ev[2]:
            self.event_done, self.t_event = True, now
            kind, arg, _ = ev
            if kind == "switch":
                f.pilot(switch=arg)
            elif kind == "kill":
                f.kill = 1933
            self.note(f"event {kind} {arg or ''} {ev[2]:.0f} s into {node._mission}")

    def step(self, node):
        if self.sc.get("auto"):
            return self.step_auto(node)
        f = self.f
        now = f.T()
        ho = getattr(node, "_ho_phase", None)
        r = getattr(node, "_ho_last_reason", None)
        if r:
            self.reasons_seen.add(r)
        sc = self.sc
        if self.state == "wait":
            if not self.early_tried and now > 2.0:
                self.early_tried = True
                f.pilot(mode="OFFBOARD")          # 串流前：PX4 必須拒絕
            if ho == "FOLLOW":
                self.t_follow = now
                if sc.get("drift"):
                    f.drift_v = tuple(sc["drift"])
                    self.note(f"position estimate starts drifting {sc['drift']} m/s (drone on the ground)")
                self.state = "pre_arm"
        elif self.state == "pre_arm":
            if sc.get("bias_step") and not self.bias_done and now - self.t_follow >= 0.5:
                self.bias_done = True
                f.bias += sc["bias_step"]
                self.note(f"barometer/EKF height jumps {sc['bias_step']:+.2f} m (drone on the ground)")
            if sc.get("rotate_deg") and not self.rotated and now - self.t_follow >= 1.0:
                self.rotated = True
                f.yaw += math.radians(sc["rotate_deg"])
                self.note(f"drone rotated {sc['rotate_deg']:.0f} deg by hand on the ground")
            if now - self.t_follow >= self.arm_delay:
                if f.drift_v is not None:
                    f.drift_v = None
                    self.note(f"estimate drifted ({f.ox:.2f},{f.oy:.2f}) m before the arm")
                if sc.get("ground_switch"):
                    f.pilot(arm=True)
                    if sc.get("prflt_wait") and self.prflt_state is None:
                        self.prflt_state = "waiting"
                        self.note("armed; waiting on the ground without switching")
                        self.state = "prflt"
                    else:
                        f.pilot(mode="OFFBOARD")
                        self.t_switch.append(now)
                        self.note("armed and switched to OFFBOARD on the ground")
                        self.state, self.t_state = "switched", now
                else:
                    f.pilot(arm=True, target=self.target)
                    self.note(f"armed, climbing to {self.alt:.2f} m")
                    self.state, self.steady = "climb", None
        elif self.state == "prflt":
            if self.prflt_state == "waiting" and not f.armed:
                self.prflt_state, self.t_prflt = "disarmed", now
                self.note("PX4 disarmed by itself (no take-off)")
            if self.prflt_state == "disarmed" and now - self.t_prflt >= 3.5:
                f.pilot(arm=True)
                f.pilot(mode="OFFBOARD")
                self.t_switch.append(now)
                self.note("armed again and switched to OFFBOARD on the ground")
                self.state, self.t_state = "switched", now
        elif self.state == "climb":
            steady = (abs(f.z - self.target[2]) < 0.03 and math.hypot(f.vx, f.vy) < 0.05
                      and abs(f.vz) < 0.05 and abs(math.atan2(math.sin(f.yaw - self.target[3]),
                                                              math.cos(f.yaw - self.target[3]))) < 0.02)
            if steady:
                self.steady = self.steady or now
                if now - self.steady >= 1.0:
                    if self.sc.get("kill_in_wait"):
                        f.kill = 1933
                        self.note("kill switch engaged while flying by hand")
                        self.state = "done"
                    else:
                        f.pilot(mode="OFFBOARD")
                        self.t_switch.append(now)
                        self.note(f"switched to OFFBOARD at {f.z:.2f} m")
                        self.state, self.t_state = "switched", now
            else:
                self.steady = None
        elif self.state == "switched":
            if sc.get("after_disarm") and not self.after_disarm_done and not f.armed:
                self.after_disarm_done = True
                f.pilot(mode=sc["after_disarm"])
                self.note(f"drone disarmed -> pilot switches to {sc['after_disarm']}")
                return
            if (sc.get("giveup_s") and not self.giveup_done and node._ho_entry is None
                    and now - self.t_state >= sc["giveup_s"]):
                self.giveup_done = True
                f.pilot(mode="POSCTL", target=[f.x, f.y, f.z, f.yaw])
                self.note(f"no handoff after {sc['giveup_s']:.0f} s -> pilot back to POSCTL, hovering")
                return
            ae = sc.get("assist_event")
            if ae and not self.event_done and ho == "ASSIST" and f.z > 0.3:
                self.event_done = True
                self.t_event = now
                kind, arg = ae
                if kind == "pilot_mode":
                    f.pilot(mode=arg, target=[f.x, f.y, f.z, f.yaw])
                elif kind == "kill":
                    f.kill = 1933
                self.note(f"event {kind} {arg or ''} during the assist at {f.z:.2f} m")
                return
            if self.sc.get("retry") and not self.retried and now - self.t_state >= 6.0:
                self.retried = True
                self.note(f"back to POSCTL (handoff phase {ho}), correcting and switching again")
                self.target = [START_XY[0], START_XY[1], self.ok_alt, START_YAW]
                f.pilot(mode="POSCTL", target=self.target)
                self.state, self.steady = "climb", None
                return
            if getattr(node, "_mission", None) in ("ORBIT", "SHADOW"):
                self.t_orbit = self.t_orbit or now
                if self.z_orbit is None:
                    self.z_orbit = f.z
            ev = self.sc.get("event")
            if ev and self.t_orbit is not None and not self.event_done and now - self.t_orbit >= ev[2]:
                self.event_done = True
                self.t_event = now
                kind, arg, _ = ev
                if kind == "pilot_mode":
                    f.pilot(mode=arg)
                elif kind == "kill":
                    f.kill = 1933
                elif kind == "camera_off":
                    f.camera_on = False
                elif kind == "pose_off":
                    f.pose_on = False
                elif kind == "link_loss":
                    f.connected = False
                elif kind == "disarm":
                    f.armed = False
                    f.log.append((now, "FCU DISARMED (scripted)"))
                self.note(f"event {kind} {arg or ''} {ev[2]:.0f} s into {node._mission}")


def _sp_after(fake, t0):
    return [(t, k) for t, k in fake.sp_log if t > t0]


def auto_checks(name, sc, node, fake, pilot):
    """AUTOARM 情境的檢查（2026-10-19）。"""
    ev = [e for _, e in fake.log]
    arm_req = [t for t, e in fake.log if e == "ARM REQUEST"]
    armed_cmd = [t for t, e in fake.log if e.startswith("ARMED BY COMMAND")]
    off_req = [t for t, e in fake.log if e == "MODE OFFBOARD"]
    res = node._orbit_result[0] if node._orbit_result else None
    att = [t for t, k in fake.sp_log if k == "att"]
    att_s = sorted(t for t, k in fake.stamp_log if k == "att")
    pos_between = [t for t, k in fake.stamp_log if k == "pos" and att_s and att_s[0] < t < att_s[-1]]
    runs = list(getattr(node, "_assist_log", []))
    te = pilot.t_event
    c = {
        "no position setpoint between two attitude setpoints (sent order)": not pos_between,
        "never armed with the RC switch": not any(e == "PILOT ARM" for e in ev),
        "armed at most once": len(armed_cmd) <= 1,
    }
    if armed_cmd:
        ta = armed_cmd[0]
        c["no ARM request after the arm"] = all(t <= ta + 0.01 for t in arm_req)
        c["OFFBOARD requested only before the arm"] = all(t < ta for t in off_req)
    if sc.get("preflight_refuse"):
        c.update({"nothing streamed": not fake.sp_log,
                  "stopped in PREFLIGHT": node._ho_phase == "PREFLIGHT",
                  "no ARM request": not arm_req,
                  "drone never flew": fake.t_airborne is None})
        return c
    if name not in ("auto_kill_wait", "auto_active_kill"):
        c["no hard ground impact"] = fake.max_impact < 1.0
    never = lambda: {"no ARM request": not arm_req, "never armed": not armed_cmd,  # noqa: E731
                     "never airborne": fake.t_airborne is None}
    if name == "auto_kill_wait":
        c.update(never())
        c.update({"kill latched": node._kill_latched, "phase ABORT": node._phase_name == "ABORT"})
        return c
    if name == "auto_rotated":
        c.update(never())
        c.update({"refused at the start point check (ANCHOR)": node._ho_phase == "ANCHOR",
                  "rotation detected": "rotated" in (node._anchor_problem or "")})
        return c
    if name == "auto_timeout":
        c.update(never())
        c["gave up waiting (TIMEOUT)"] = node._ho_phase == "TIMEOUT"
        return c
    if name == "auto_offboard_denied":
        c.update(never())
        c.update({"OFFBOARD requested (PX4 was in POSCTL)": len(off_req) >= 2,
                  "gave up (NO OFFBOARD)": node._ho_phase == "NO OFFBOARD"})
        return c
    if name == "auto_arm_denied":
        c.update({"3 ARM requests": len(arm_req) == 3, "never armed": not armed_cmd,
                  "gave up (ARM DENIED)": node._ho_phase == "ARM DENIED",
                  "setpoints stopped after giving up": bool(arm_req) and not _sp_after(fake, arm_req[-1] + 1.5)})
        return c
    c["exactly one ARM request"] = len(arm_req) == 1 and len(armed_cmd) == 1
    if name == "auto_noliftoff":
        c.update({"never airborne": fake.t_airborne is None,
                  "lift-off failure detected": any(r["result"] == "failed" and "lift-off" in r["why"] for r in runs),
                  "PX4 disarmed by itself (no take-off)": any(e.startswith("AUTO-DISARM (no take-off") for e in ev),
                  "program saw the disarm and stopped (DISARMED)": node._ho_phase == "DISARMED",
                  "phase ABORT": node._phase_name == "ABORT"})
        return c
    if name in ("auto_takeover_climb", "auto_land_sw_climb", "auto_thr_move"):
        c.update({"handoff never accepted": node._ho_entry is None,
                  "program stopped at the takeover (TAKEOVER)": node._ho_phase == "TAKEOVER",
                  "RC override flag set": bool(node._rc_override),
                  "phase ABORT": node._phase_name == "ABORT",
                  "all setpoints stopped within 0.5 s": te is not None and not _sp_after(fake, te + 0.5),
                  "no mode request after the takeover": te is not None and not any(
                      t > te and e.startswith("MODE ") for t, e in fake.log)})
        if name == "auto_land_sw_climb":
            c["landed by PX4 and disarmed"] = fake.mode == "AUTO.LAND" and not fake.armed
        else:
            c["pilot still flying (armed, POSCTL)"] = fake.armed and fake.mode == "POSCTL"
        if name == "auto_thr_move":
            c["warned at the arm: throttle not in the middle"] = any(
                "NOT in the middle" in e[1] for e in node._aa_log)
            c["PX4 took the throttle move as a takeover"] = "PILOT TOOK OVER USING STICKS" in ev
        return c
    kind = sc.get("event", (None,))[0]
    if kind == "switch":
        c.update({"RC override detected": bool(node._rc_override),
                  "phase ABORT": node._phase_name == "ABORT",
                  "all setpoints stopped within 0.5 s": not _sp_after(fake, te + 0.5),
                  "no mode request after the takeover": not any(t > te and e.startswith("MODE ") for t, e in fake.log),
                  "pilot still flying (armed, POSCTL)": fake.armed and fake.mode == "POSCTL"})
        return c
    if kind == "kill":
        c.update({"kill latched": node._kill_latched,
                  "setpoints stopped within 0.5 s": not _sp_after(fake, te + 0.5),
                  "AUTO.LAND requested": "MODE AUTO.LAND" in ev,
                  "disarmed at the end": not fake.armed})
        return c
    # 正常飛完
    ok_runs = [r for r in runs if r["result"] == "reached"]
    alt_h = node._ho_entry[2] - node._ground_z if node._ho_entry else float("nan")
    t_arm = armed_cmd[0] if armed_cmd else float("nan")
    c.update({
        "phase DONE": node._phase_name == "DONE",
        "landed with AUTO.LAND and disarmed": fake.mode == "AUTO.LAND" and not fake.armed,
        "no offboard-loss failsafe": not any(e.startswith("FAILSAFE") for e in ev),
        "took off from the ground (program)": bool(ok_runs) and ok_runs[-1]["from_ground"],
        f"handoff altitude 0.75 +- 0.12 m (got {alt_h:.2f})": abs(alt_h - 0.75) <= 0.12,
        "start point re-taken just before the arm": bool((node._anchor_info or {}).get("applied")),
        "armed after >= 4.4 s of streaming": pilot.t_ready is not None and t_arm - pilot.t_ready >= 4.4,
    })
    expect = {"auto_shadow_ok": "SHADOW DONE", "auto_switch_on": "SHADOW DONE", "auto_active_ok": "COMPLETE",
              "auto_require_thr": "SHADOW DONE"}
    if name in expect:
        c[f"result {expect[name]}"] = res == expect[name]
    if name == "auto_shadow_ok":
        c["armed only after the switch was flipped"] = pilot.t_flip is not None and t_arm > pilot.t_flip
        c["no OFFBOARD request (the switch put PX4 in OFFBOARD)"] = not off_req
    if name == "auto_switch_on":
        c["armed within 7 s of ARMING (no waiting for the pilot)"] = t_arm - pilot.t_ready < 7.0
        c["no OFFBOARD request (PX4 already in OFFBOARD)"] = not off_req
    if name == "auto_active_ok":
        c["OFFBOARD requested once (PX4 was in POSCTL)"] = len(off_req) == 1
        c["attitude setpoints ~20 Hz"] = len(att) >= 2 and 17.0 <= (len(att) - 1) / max(1e-3, att[-1] - att[0]) <= 21.0
        p = node._progress.progress if node._progress else 0.0
        c["turned >= 360 deg"] = math.degrees(p) >= 360.0
    if name == "auto_require_thr":
        c["armed only after the throttle was centred"] = pilot.t_thr_mid is not None and t_arm > pilot.t_thr_mid
    return c


def checks_for(name, sc, node, fake, pilot):
    if sc.get("auto"):
        return auto_checks(name, sc, node, fake, pilot)
    ev = [e for _, e in fake.log]
    res = node._orbit_result[0] if node._orbit_result else None
    att = [t for t, k in fake.sp_log if k == "att"]
    # 交錯檢查用節點送出的時間（header.stamp）：兩個 topic 的收到順序可能對調，那不是節點的錯
    att_s = sorted(t for t, k in fake.stamp_log if k == "att")
    pos_between = [t for t, k in fake.stamp_log if k == "pos" and att_s and att_s[0] < t < att_s[-1]]
    c = {
        "node never requested ARM": "ARM REQUEST" not in ev,
        "node never requested OFFBOARD": "MODE OFFBOARD" not in ev,
        "no position setpoint between two attitude setpoints (sent order)": not pos_between,
    }
    if sc.get("preflight_refuse"):
        c.update({
            "nothing streamed": not fake.sp_log,
            "stopped before WAIT PILOT": node._ho_phase == "PREFLIGHT",
            "drone never flew": fake.t_airborne is None,
        })
        return c
    c["PX4 refused OFFBOARD before the stream"] = "PILOT OFFBOARD REFUSED (no setpoint stream)" in ev
    if not sc.get("event") or sc["event"][0] not in ("kill", "disarm"):
        c["no hard ground impact"] = fake.max_impact < 1.0
    if name == "kill_wait":
        c.update({"kill latched before the handoff": node._kill_latched and node._ho_entry is None,
                  "phase ABORT": node._phase_name == "ABORT",
                  "disarmed at the end": not fake.armed})
        return c

    # ── 2026-10-01 ASSIST／ANCHOR：不會接手的情境
    runs = list(getattr(node, "_assist_log", []))
    no_mode = not any(e.startswith("MODE ") for e in ev)
    seen = sorted(pilot.reasons_seen)
    said = lambda word: any(word in r for r in seen)  # noqa: E731
    if name == "assist_takeover":
        c.update({"handoff never accepted": node._ho_entry is None,
                  "assist interrupted (PX4 left OFFBOARD)": any(r["result"] == "interrupted" for r in runs),
                  "node requested no mode change": no_mode,
                  "pilot still flying (armed, POSCTL)": fake.armed and fake.mode == "POSCTL",
                  "node gave up waiting (TIMEOUT)": node._ho_phase == "TIMEOUT"})
        return c
    if name == "assist_kill":
        c.update({"kill latched": node._kill_latched,
                  "handoff never accepted": node._ho_entry is None,
                  "setpoints stopped within 0.5 s": not _sp_after(fake, pilot.t_event + 0.5),
                  "AUTO.LAND requested": "MODE AUTO.LAND" in ev,
                  "phase ABORT": node._phase_name == "ABORT",
                  "disarmed at the end": not fake.armed})
        return c
    if name == "assist_noliftoff":
        c.update({"handoff never accepted": node._ho_entry is None,
                  "never airborne": fake.t_airborne is None,
                  "lift-off failure detected": any(r["result"] == "failed" and "lift-off" in r["why"] for r in runs),
                  "PX4 disarmed by itself (no take-off)": any(e.startswith("AUTO-DISARM (no take-off") for e in ev),
                  "node requested no mode change": no_mode,
                  "node gave up waiting (TIMEOUT)": node._ho_phase == "TIMEOUT"})
        return c
    if name == "anchor_drift_old":
        c.update({"handoff never accepted": node._ho_entry is None,
                  "start point not re-taken (start_anchor preflight)": node._anchor_info is None,
                  f"refused: too far from the start point (reasons {seen})": said("from the start point"),
                  "node requested no mode change": no_mode})
        return c
    if name == "anchor_rotated":
        c.update({"handoff never accepted": node._ho_entry is None,
                  "never airborne": fake.t_airborne is None,
                  "rotation detected at the arm": "rotated" in (node._anchor_problem or ""),
                  f"refusal names the rotation (reasons {seen})": said("rotated"),
                  "no assist started": not runs,
                  "node requested no mode change": no_mode})
        return c

    mode = sc["mode"]
    kind = sc.get("event", (None,))[0]
    if sc.get("real"):
        steps = sorted(node._stats["step_ms"])
        med = steps[len(steps) // 2] if steps else float("inf")
        c.update({
            "landed and disarmed at the end": not fake.armed and fake.z < 0.05,
            "no offboard-loss failsafe": not any(e.startswith("FAILSAFE") for e in ev),
        })
        if mode == "shadow":
            c["result SHADOW DONE"] = res == "SHADOW DONE"
            c["policy steps logged >= 250"] = len(steps) >= 250
            c[f"policy step median < 45 ms (got {med:.1f})"] = med < 45.0
        else:
            # 假相機只有漸層圖：policy 可能很快就被安全範圍中止（那正是要驗證的）。只在它飛得夠久時看頻率
            c["policy flew (attitude setpoints sent)"] = len(att) >= 1
            if len(att) >= 40:
                c["attitude setpoints ~20 Hz"] = 17.0 <= (len(att) - 1) / max(1e-3, att[-1] - att[0]) <= 21.0
            sp = [k for t, k in sorted(fake.stamp_log)]
            c["last setpoint is a position setpoint (brake before AUTO.LAND)"] = bool(sp) and sp[-1] == "pos"
            if res == "ABORTED":
                c["abort reason recorded"] = bool(node._brake_reason)
        return c
    te = pilot.t_event
    if mode == "shadow":
        c["no attitude setpoint ever"] = not att
    if kind in ("pilot_mode",):
        after = _sp_after(fake, te + 0.5)
        c.update({
            "RC override detected": bool(node._rc_override),
            "phase ABORT": node._phase_name == "ABORT",
            "all setpoints stopped within 0.5 s": not after,
            "node requested no mode change": not any(e.startswith("MODE ") for e in ev),
        })
        if sc["event"][1] == "POSCTL":
            c["pilot still flying (armed, POSCTL)"] = fake.armed and fake.mode == "POSCTL"
        else:
            c["landed by PX4 and disarmed"] = fake.mode == "AUTO.LAND" and not fake.armed
        return c
    if kind == "kill":
        c.update({"kill latched": node._kill_latched,
                  "setpoints stopped within 0.5 s": not _sp_after(fake, te + 0.5),
                  "AUTO.LAND requested": "MODE AUTO.LAND" in ev,
                  "disarmed at the end": not fake.armed})
        return c
    if kind == "disarm":
        c.update({"disarm detected": bool(node._disarm_abort),
                  "setpoints stopped within 0.5 s": not _sp_after(fake, te + 0.5),
                  "node requested no mode change": not any(e.startswith("MODE ") for e in ev)})
        return c
    if kind == "link_loss":
        c.update({"link loss detected": bool(node._link_lost),
                  "setpoints stopped within 0.5 s": not _sp_after(fake, te + 0.5)})
        return c

    sanity = {"active_drift": "from the box centre", "active_sink": "altitude",
              "active_tilt": "tilt", "active_pose_lost": "MAVROS pose"}
    if name in sanity:
        sp = [k for t, k in sorted(fake.stamp_log)]
        c.update({
            "phase ABORT (sanity)": node._phase_name == "ABORT",
            f"reason mentions '{sanity[name]}'": sanity[name] in (node._brake_reason or ""),
            "last setpoint before AUTO.LAND is a position setpoint": bool(sp) and sp[-1] == "pos",
            "AUTO.LAND requested": "MODE AUTO.LAND" in ev,
            "no offboard-loss failsafe": not any(e.startswith("FAILSAFE") for e in ev),
            "landed and disarmed": not fake.armed and fake.z < 0.05,
        })
        return c

    c.update({
        "phase DONE": node._phase_name == "DONE",
        "landed with AUTO.LAND and disarmed": fake.mode == "AUTO.LAND" and not fake.armed,
        "no offboard-loss failsafe": not any(e.startswith("FAILSAFE") for e in ev),
    })
    expect = {"shadow_ok": "SHADOW DONE", "active_ok": "COMPLETE", "active_ok_ccw": "COMPLETE",
              "active_stall": "STALLED", "active_wrong": "WRONG WAY", "active_hang": "BRAKED",
              "active_nan": "BRAKED", "active_slow": "BRAKED", "active_cam_lost": "BRAKED",
              "handoff_yaw": "SHADOW DONE", "handoff_offset": "SHADOW DONE", "pre_bgr_cam": "SHADOW DONE",
              "assist_ground": "SHADOW DONE", "assist_ground_act": "COMPLETE", "assist_high": "SHADOW DONE",
              "assist_low": "SHADOW DONE", "assist_act_high": "COMPLETE", "assist_off": "SHADOW DONE",
              "anchor_drift": "SHADOW DONE", "prflt_disarm": "SHADOW DONE", "anchor_baro": "SHADOW DONE"}
    if name in expect:
        c[f"result {expect[name]}"] = res == expect[name]
    # 2026-10-01 ASSIST：程式把高度調到 0.75 m 後在第一次切換就接手
    if name in ("assist_ground", "assist_ground_act", "assist_high", "assist_low", "assist_act_high",
                "anchor_drift", "prflt_disarm", "anchor_baro"):
        ok_runs = [r for r in runs if r["result"] == "reached"]
        c["accepted on the first switch"] = len(pilot.t_switch) == 1 and node._ho_entry is not None
        c["assist reached the target"] = bool(ok_runs)
        ground = name in ("assist_ground", "assist_ground_act", "anchor_drift", "prflt_disarm", "anchor_baro")
        c["took off from the ground (program)" if ground else "moved in the air (not a take-off)"] = (
            bool(ok_runs) and ok_runs[-1]["from_ground"] == ground)
        alt_h = node._ho_entry[2] - node._ground_z if node._ho_entry else float("nan")
        c[f"handoff altitude 0.75 +- 0.12 m (got {alt_h:.2f})"] = abs(alt_h - 0.75) <= 0.12
        c["assist stayed below its ceiling (max(0.95, start) + 0.3 m)"] = bool(ok_runs) and all(
            r["max_alt"] <= max(0.95, r["start_alt"]) + 0.3 for r in ok_runs)
    if name == "assist_off":
        c["first switch refused, second accepted"] = len(pilot.t_switch) == 2 and node._ho_entry is not None
        c["no assist (assist_handoff false)"] = not runs
    if name == "anchor_drift":
        a = node._anchor_info or {}
        c[f"start point re-taken at the arm (shift {a.get('shift_m')} m)"] = (
            bool(a.get("applied")) and 0.7 <= float(a.get("shift_m", 0.0)) <= 1.3)
    if name == "anchor_baro":
        a = node._anchor_info or {}
        c[f"ground reference re-taken at the arm (dz {a.get('ground_dz_m')} m)"] = (
            a.get("ground_z") is not None and 0.5 <= float(a.get("ground_dz_m", 0.0)) <= 0.7)
        zt = pilot.z_orbit if pilot.z_orbit is not None else float("nan")
        c[f"TRUE height at the start of SHADOW 0.75 +- 0.12 m (got {zt:.2f})"] = abs(zt - 0.75) <= 0.12
    if name == "prflt_disarm":
        c["PX4 disarmed once before the flight (no take-off)"] = sum(
            e.startswith("AUTO-DISARM (no take-off") for e in ev) == 1
    if mode == "active":
        # active_slow：policy 故意從第 40 步起變慢，只看變慢之前的 2 s
        a2 = att[:40] if name == "active_slow" else att
        c["attitude setpoints ~20 Hz"] = len(a2) >= 2 and 17.0 <= (len(a2) - 1) / max(1e-3, a2[-1] - a2[0]) <= 21.0
        c["position setpoints resume after the orbit"] = any(k == "pos" for t, k in fake.sp_log if att and t > att[-1])
    if name in ("active_ok", "active_ok_ccw"):
        p = node._progress.progress if node._progress else 0.0
        c["turned >= 360 deg"] = math.degrees(p) >= 360.0
        orb = [s for s in fake.samples if s[9] == "rate"]
        cx, cy = node._center
        rs = [math.hypot(s[3] - cx, s[4] - cy) for s in orb]
        zs = [s[5] for s in orb]
        # stub 是手寫控制器，圓不準；這裡只確認它一直在安全範圍內（2.5 ± 1.2 m）
        c["true radius inside 1.3-3.7 m during the orbit"] = bool(rs) and 1.3 <= min(rs) and max(rs) <= 3.7
        c["true altitude > 0.4 m during the orbit"] = bool(zs) and min(zs) > 0.4
    if name == "active_hang":
        gaps = [b - a for a, b in zip(att, att[1:])]
        first_pos = [t for t, k in fake.sp_log if k == "pos" and t > att[-1]]
        c["watchdog braked within 0.4 s of the last command"] = bool(first_pos) and first_pos[0] - att[-1] <= 0.4
        c["reason: no policy command"] = "no policy command" in (node._brake_reason or "")
        c["max attitude gap < 0.3 s before the hang"] = bool(gaps) and max(gaps[:30]) < 0.3
    if name == "active_cam_lost":
        c["reason: camera stale"] = "camera image stale" in (node._brake_reason or "")
    if name.startswith("handoff_"):
        c["first switch refused, second accepted"] = len(pilot.t_switch) == 2 and node._ho_entry is not None
    if name == "shadow_ok":
        orb = [s for s in fake.samples if s[1] == "OFFBOARD"]
        ex, ey = node._ho_entry[0], node._ho_entry[1]
        c["stayed within 0.3 m of the handoff point"] = bool(orb) and max(
            math.hypot(s[3] - ex, s[4] - ey) for s in orb) < 0.3
        c["policy ran >= 250 steps"] = node._policy.n_act >= 250
    return c


def main():
    name = sys.argv[1]
    sc = dict(SCENARIOS[name])
    params = dict(gps_stable_dur=1.0, gps_wait_timeout=30.0, connect_timeout=30.0,
                  status_period_s=5.0, color_output=False, cmd_hz=50,
                  baro_settle_window_s=5.0, ekf_window_s=3.0, ground_gate_timeout_s=60.0,
                  policy_mode=sc["mode"], warmup_steps=20, shadow_time_s=15.0,
                  handoff_settle_s=2.0, hover_time=2.0, end_hover_s=3.0,
                  log_dir=os.path.join(HERE, "mission_logs", name),
                  auto_arm=bool(sc.get("auto")))   # 2026-10-19 AUTOARM：舊情境照舊（飛手解鎖）
    params.update(sc.get("params", {}))
    argv = ["--ros-args"]
    for k, v in params.items():
        argv += ["-p", f"{k}:={str(v).lower() if isinstance(v, bool) else v}"]
    rclpy.init(args=argv)
    fk = dict(sc.get("fake", {}))
    if sc.get("auto"):
        fk.setdefault("cmd_arm", True)              # 假 PX4 照 PX4 規則接受節點的解鎖
    fake = FakePX4Orbit(dict(start_xy=START_XY, start_yaw=START_YAW, **fk))
    stub = dict(instruction=int(params.get("instruction", 0)), behaviour=sc.get("behaviour", "orbit"),
                **sc.get("stub", {}))
    if sc.get("real"):
        node = OrbitFlightNode()            # 真正的 _make_policy（orbit_runtime、bundle/）
        node._ekf_pre_wait = 2.0
    else:
        node = StubNode(stub)
    pilot = Pilot(fake, sc)
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(fake)
    ex.add_node(node)
    th = threading.Thread(target=node.run_sequence, daemon=True)
    th.start()
    t0 = time.time()
    track = []
    t_last = 0.0
    while rclpy.ok() and th.is_alive() and time.time() - t0 < 240.0:
        ex.spin_once(timeout_sec=0.02)
        pilot.step(node)
        if time.time() - t_last > 1.0:
            t_last = time.time()
            track.append((round(fake.T(), 1), round(fake.x, 2), round(fake.y, 2), round(fake.z, 2),
                          round(math.degrees(fake.yaw)), fake.mode, fake.ctrl, node._phase_name,
                          node._ho_phase))
    # 節點結束後讓假 PX4 再跑一下（AUTO.LAND 落地、上鎖）。節點結束時會 rclpy.shutdown()，
    # 之後假 PX4 的計時器不再執行，物理改由這裡手動推進（failsafe、落地偵測都在 _physics 裡）
    t1 = time.time()
    while time.time() - t1 < 12.0:
        if rclpy.ok():
            try:
                ex.spin_once(timeout_sec=0.02)
            except Exception:
                pass
        else:
            fake._physics()
            time.sleep(0.02)
        if time.time() - t1 > 1.0 and (not fake.armed or fake.mode == "POSCTL"):
            break
    c = checks_for(name, sc, node, fake, pilot)
    ok = all(c.values())
    steps = sorted(node._stats["step_ms"])
    out = dict(scenario=name, ok=ok,
               step_ms_median=round(steps[len(steps) // 2], 1) if steps else None,
               step_ms_max=round(steps[-1], 1) if steps else None, phase=node._phase_name, handoff=node._ho_phase,
               result=node._orbit_result, brake_reason=node._brake_reason,
               progress_deg=round(math.degrees(node._progress.progress), 1) if node._progress else None,
               n_att=sum(1 for _, k in fake.sp_log if k == "att"),
               n_pos=sum(1 for _, k in fake.sp_log if k == "pos"),
               armed_end=fake.armed, mode_end=fake.mode, z_end=round(fake.z, 2),
               max_impact=round(fake.max_impact, 2), events=fake.log, pilot=pilot.notes,
               elapsed_s=round(time.time() - t0, 1))
    print("RESULT " + json.dumps(out))
    print("TRACK " + json.dumps(track[-40:]))
    for k, v in c.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("RESULT_OK" if ok else "RESULT_FAIL")
    try:
        if rclpy.ok():
            rclpy.shutdown()
    except Exception:
        pass
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    main()
