#!/usr/bin/env python3
"""
rate_sign_test.py — 拆槳測試：繞箱子 policy 的旋轉指令送到 PX4 後，方向（正負號）和推力對不對
==========================================================================================
2026-10-19 新增（RATETEST）。只放在 ~/drone_ws_jeremy/orbit_policy/，沒有改任何既有程式。

為什麼要測：policy 送的是機體角速度（FLU：前、左、上）＋推力，經 MAVROS 的
/mavros/setpoint_raw/attitude（AttitudeTarget，type_mask 128）送到 PX4。PX4 用 FRD（前、右、下），
這個換算由 MAVROS 做。換錯一個正負號，飛機一接手就往錯的方向傾斜。

這支程式送的訊息和 orbit_flight_node.py 的 _att_msg() 相同（frame_id base_link、
type_mask IGNORE_ATTITUDE、orientation.w 1、20 Hz），依序送幾段已知的小指令，同時讀 PX4 的回報：
    ATTITUDE_TARGET（原始 MAVLink，/uas1/mavlink_source）：PX4 內部的角速度目標，FRD
    VFR_HUD（同上）：油門 % = 100 × PX4 的推力目標大小
當場判斷：
    送 FLU +x 0.30（往右滾）  → PX4 roll  應該 +0.30
    送 FLU +y 0.30（低頭）    → PX4 pitch 應該 −0.30
    送 FLU +z 0.30（往左轉）  → PX4 yaw   應該 −0.30
    推力 0.15 → 0.30         → 油門應該 15 % → 30 %
依據（PX4 v1.17.0 原始碼；參數取自 2026-10-19 00:21 從飛控讀出的全部參數）：
    mavlink_receiver.cpp handle_message_set_attitude_target：收到的角速度原樣變成 vehicle_rates_setpoint，
        只在 OFFBOARD；多旋翼推力填進 thrust_body[2] = −推力
    streams/ATTITUDE_TARGET.hpp：姿態目標停止更新 0.5 s 後，改依 vehicle_rates_setpoint 送出
        （所以進 OFFBOARD 後前 0.5 s 收不到；推力欄位是舊的姿態目標，不用它）
    streams/VFR_HUD.hpp：解鎖時油門 = 100 × 推力目標大小（MC_BAT_SCALE_EN 0：推力沒有乘電壓補償）
    land_detector/MulticopterLandDetector.cpp：角速度模式（沒有高度控制）推力 > MPC_MANTHR_MIN + 0.01
        （這台 0.09）就不算落地，PX4 會印 Takeoff detected、以為飛機起飛了。推力回到 0 之後，
        約 LNDMC_TRIG_TIME × 2/3（0.67 s；H-Flow 有裝但離地高度無效時 3 倍，2 s）才又算「可能落地」
    commander/Commander.cpp disarm()：PX4 以為在空中時，程式要求上鎖、飛手撥 SwD 都會被拒絕
        （Disarming denied: not landed）。「起飛」過的話，判定落地後 COM_DISARM_LAND（2 s）自己上鎖；
        沒起飛過，是解鎖後 COM_SPOOLUP_TIME + COM_DISARM_PRFLT（1 + 10 = 11 s）自己上鎖
2026-10-19 01:44 Jetson 唯讀實測（MAVROS 2.16）：本檔的 ATTITUDE_TARGET 解碼與 MAVROS 自己的
/mavros/setpoint_raw/target_attitude 一致（推力差 0、姿態差 2e-5）；MAVROS 收資料時的換算是 (+1, −1, −1)。

安全：
  - 一定要拆槳。啟動要加 --props-off，否則拒絕執行
  - 程式不解鎖、不切模式（和繞箱子程式相同）：飛手解鎖、撥 OFFBOARD；程式只在測完後要求「上鎖」
  - 推力最多 0.30（懸停 0.65，裝著槳也飛不起來）；角速度最多 ±0.30 rad/s
  - 收不到 PX4 的回報（VFR_HUD）就不開始，不讓馬達白轉
  - 飛手撥離 OFFBOARD、動搖桿（COM_RC_OVERRIDE 3）、Kill、被上鎖、MAVROS 斷線 → 先送 3 筆全 0
    （PX4 還在 OFFBOARD 時，斷流後 COM_OF_LOSS_T 1 s 內會沿用最後一筆），再停止送指令並結束
  - PX4 只在 OFFBOARD 時採用這些指令（mavlink_receiver.cpp），撥離 OFFBOARD 那一刻起就不會再用
  - 測試中（約 5 秒）撥 SwD 上鎖會被 PX4 拒絕（見上面 land detector）。要中止：SwG 撥 Position 或 Land，
    或 Kill（SwF；拆槳時隨時可以用）
  - 測完先送 1 秒推力 0，等 PX4 判定落地，再要求上鎖；被拒絕就每 0.6 秒再試，最多 6 秒
  - 解鎖後 3 秒內撥 OFFBOARD（PX4 解鎖後 11 秒沒起飛會自己上鎖）

用法（Jetson，兩個 tmux 視窗，兩個終端機都先做 USAGE.md 第 2 節 B 的設定）：
    視窗 1：ros2 launch takeoff_land mavros_only.launch.py
            要先開，等它連上飛控（約 10 秒後 px4_sensor_reader 開始印資料）再開視窗 2：
            它啟動時會清掉 /dev/shm 裡 Fast DDS 的檔案
    視窗 2：/usr/bin/python3 ~/drone_ws_jeremy/orbit_policy/rate_sign_test.py --props-off
    飛手：看到「>>> 可以解鎖」→ SwD 解鎖（油門最低）→ 3 秒內 SwG 撥 Offboard → 約 5 秒測試 → 程式要求上鎖
    結束後：SwD 撥回未解鎖、SwG 撥回 Position；視窗 1 按 Ctrl-C 關掉 MAVROS
結果：終端機印每一段的判斷與總結；紀錄在 orbit_policy/logs/ratetest_<時間>.csv 與 .json
結束代碼：0 PASS、1 FAIL、2 拒絕執行、3 中途中止、4 資料不足或逾時
"""
import argparse
import csv
import json
import math
import os
import struct
import sys
import time
from datetime import datetime

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from mavros_msgs.msg import AttitudeTarget, Mavlink, RCIn, State, StatusText
from mavros_msgs.srv import CommandBool

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

HERE = os.path.dirname(os.path.realpath(__file__))
BE = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST,
                depth=50, durability=DurabilityPolicy.VOLATILE)

MAX_RATE = 0.30          # rad/s，角速度上限（policy 的上限是 0.5）
MIN_RATE = 0.10          # 太小分不出正負號
BASE_THRUST = 0.15       # 測試時的推力（懸停 0.65）
STEP_THRUST = 0.30       # 推力那一段；也是本程式送出的推力上限
STREAM_HZ = 20.0         # 和繞箱子程式相同
SKIP_S = 0.25            # 每段開頭略過的時間（指令來回的延遲）
SETTLE_S = 1.0           # 測完先送推力 0 這麼久再要求上鎖（PX4 約 0.67 s 才算「可能落地」）
DISARM_RETRY_S = 0.6     # 上鎖被拒絕後，隔多久再試
DISARM_REPLY_S = 2.0     # 上鎖服務多久沒回覆就重送
DISARM_TIMEOUT_S = 6.0   # 上鎖最多試多久
STATE_LAG_S = 1.2        # /mavros/state 每秒更新一次：中途停止時，停止前這段時間內才結束的段落不判斷
RAW_MIN_HUD = 3          # 開始前 2 秒內至少要收到幾筆 VFR_HUD（確認 /uas1/mavlink_source 有資料）
MSG_SERVO_OUTPUT_RAW = 36
MSG_VFR_HUD = 74
MSG_ATTITUDE_TARGET = 83
JUDGED = ("level", "roll+", "pitch+", "yaw+", "thrust")


def build_sequence(rate):
    """(名稱, 秒數, FLU 角速度, 推力)，共 5.35 s。
    level 比較長：進 OFFBOARD 後 PX4 要 0.5 s 才改送角速度回報（ATTITUDE_TARGET.hpp）。
    settle：推力 0，等 PX4 判定落地，之後才要求上鎖（見檔頭 land detector）。"""
    z = (0.0, 0.0, 0.0)
    return [
        ("level", 0.8, z, BASE_THRUST),
        ("roll+", 0.7, (rate, 0.0, 0.0), BASE_THRUST),
        ("gap1", 0.25, z, BASE_THRUST),
        ("pitch+", 0.7, (0.0, rate, 0.0), BASE_THRUST),
        ("gap2", 0.25, z, BASE_THRUST),
        ("yaw+", 0.7, (0.0, 0.0, rate), BASE_THRUST),
        ("gap3", 0.25, z, BASE_THRUST),
        ("thrust", 0.7, z, STEP_THRUST),
        ("settle", SETTLE_S, z, 0.0),
    ]


SEG_TEXT = {"level": "水平（全 0）", "roll+": "往右滾", "pitch+": "低頭", "yaw+": "往左轉",
            "thrust": "推力加大", "settle": "推力 0，等 PX4 判定落地"}


def payload(m):
    """mavros_msgs/Mavlink → 原始 payload bytes（MAVLink 2 會去掉結尾的 0，呼叫端自己補）。"""
    return b"".join(struct.pack("<Q", w) for w in m.payload64)[:m.len]


def decode_attitude_target(m):
    """ATTITUDE_TARGET #83：uint32 time_boot_ms、float q[4]、float roll/pitch/yaw rate、float thrust、
    uint8 type_mask，共 37 bytes。回傳 PX4 的 FRD 角速度 (roll, pitch, yaw)。"""
    b = payload(m).ljust(37, b"\0")
    v = struct.unpack("<I4f4fB", b[:37])
    return v[5], v[6], v[7]


def decode_vfr_hud_throttle(m):
    """VFR_HUD #74：float airspeed、groundspeed、alt、climb、int16 heading、uint16 throttle（%），共 20 bytes。"""
    b = payload(m).ljust(20, b"\0")
    return struct.unpack("<ffffhH", b[:20])[5]


def decode_servo_1_4(m):
    """SERVO_OUTPUT_RAW #36：uint32 time_usec、uint16 servo1..8、uint8 port…，取馬達 1–4。"""
    b = payload(m).ljust(21, b"\0")
    return struct.unpack("<I8HB", b[:21])[1:5]


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def _clean(o):
    """JSON 不能存 NaN：改成 null。"""
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


class RateSignTest(Node):
    def __init__(self, args):
        super().__init__("rate_sign_test")
        self.args = args
        self.rate = args.rate
        self.seq = build_sequence(self.rate)
        self.pub = self.create_publisher(AttitudeTarget, "/mavros/setpoint_raw/attitude", 10)
        self.create_subscription(State, "/mavros/state", self._cb_state, BE)
        self.create_subscription(RCIn, "/mavros/rc/in", self._cb_rc, BE)
        self.create_subscription(Mavlink, "/uas1/mavlink_source", self._cb_raw, BE)
        self.create_subscription(StatusText, "/mavros/statustext/recv", self._cb_text, BE)
        self.cli_arm = self.create_client(CommandBool, "/mavros/cmd/arming")

        self.state = None
        self.state_t = 0.0
        self.kill_pwm = None
        self.kill_t = 0.0
        self.att = []            # (t, (roll, pitch, yaw) FRD)
        self.thr = []            # (t, throttle %)
        self.servo = []          # (t, (m1..m4))
        self.fcu_text = []       # [t, severity, text]：PX4 的文字訊息
        self.rows = []           # CSV
        self.phase = "CONNECT"
        self.cmd = ((0.0, 0.0, 0.0), 0.0)
        self.streaming = False
        self.t0 = time.monotonic()
        self.t_phase = self.t0
        self.t_run = None
        self.seg_times = []      # (name, start, end)
        self.result = None       # (exit code, message)
        self.stop_phase = None   # 在哪個階段停下來
        self.t_stop = None
        self.disarm_future = None
        self.disarm_sent_t = 0.0
        self.disarm_next_t = 0.0
        self.disarm_log = []     # [DISARM 開始後幾秒, 事件, MAV_RESULT]
        self.disarmed_ok = False
        self.end_armed = False   # 程式結束時 PX4 還沒確認上鎖
        self._no_service_note = False
        self._last_wait_note = 0.0
        self._armed_wait_since = None
        self.create_timer(1.0 / STREAM_HZ, self._tick)

    # ── 收資料 ────────────────────────────────────────────────────────
    def _cb_state(self, m):
        self.state = m
        self.state_t = time.monotonic()

    def _cb_rc(self, m):
        ch = self.args.kill_channel
        if len(m.channels) >= ch:
            self.kill_pwm = int(m.channels[ch - 1])
            self.kill_t = time.monotonic()

    def _cb_raw(self, m):
        if m.sysid != 1:
            return
        t = time.monotonic()
        if m.msgid == MSG_ATTITUDE_TARGET:
            self.att.append((t, decode_attitude_target(m)))
        elif m.msgid == MSG_VFR_HUD:
            self.thr.append((t, decode_vfr_hud_throttle(m)))
        elif m.msgid == MSG_SERVO_OUTPUT_RAW:
            self.servo.append((t, decode_servo_1_4(m)))

    def _cb_text(self, m):
        txt = m.text.strip()
        self.fcu_text.append([round(time.monotonic() - self.t0, 3), int(m.severity), txt])
        if self.phase in ("WAIT", "RUN", "DISARM"):
            print(f"    PX4：{txt}")

    # ── 送指令 ────────────────────────────────────────────────────────
    def _publish(self):
        (wx, wy, wz), thr = self.cmd
        m = AttitudeTarget()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "base_link"
        m.type_mask = AttitudeTarget.IGNORE_ATTITUDE      # 128：只用角速度＋推力（同 orbit_flight_node）
        m.orientation.w = 1.0
        m.body_rate.x = float(max(-MAX_RATE, min(MAX_RATE, wx)))
        m.body_rate.y = float(max(-MAX_RATE, min(MAX_RATE, wy)))
        m.body_rate.z = float(max(-MAX_RATE, min(MAX_RATE, wz)))
        m.thrust = float(max(0.0, min(STEP_THRUST, thr)))
        self.pub.publish(m)

    def _stop(self, code, msg):
        """停止送指令並記下結果。測試指令送到一半就先送 3 筆全 0（PX4 斷流後 1 s 內沿用最後一筆）。"""
        if self.result is not None:
            return
        if self.streaming and self.phase == "RUN":
            self.cmd = ((0.0, 0.0, 0.0), 0.0)
            for _ in range(3):
                self._publish()
        self.streaming = False
        self.stop_phase = self.phase
        self.t_stop = time.monotonic()
        self.result = (code, msg)
        self.phase = "DONE"

    # ── 主迴圈（20 Hz）────────────────────────────────────────────────
    def _tick(self):
        now = time.monotonic()
        st = self.state
        state_fresh = st is not None and now - self.state_t < 3.0
        connected = state_fresh and st.connected
        mode = st.mode if st is not None else ""
        armed = bool(st.armed) if st is not None else False
        kill_on = (self.kill_pwm is not None and now - self.kill_t < 2.0
                   and self.kill_pwm > self.args.kill_on_pwm)
        seg = ""

        if self.phase == "CONNECT":
            n_hud = sum(1 for t, _ in self.thr if now - t < 2.0)
            if connected and armed:
                self._stop(2, "飛機已經解鎖：這支程式只在未解鎖時開始。先上鎖再重來")
            elif connected and kill_on:
                self._stop(2, f"Kill 開關是開的（CH{self.args.kill_channel} = {self.kill_pwm}）：先關掉再重來")
            elif connected and n_hud >= RAW_MIN_HUD:
                n_att = sum(1 for t, _ in self.att if now - t < 2.0)
                self.phase = "WAIT"
                self.t_phase = now
                self.streaming = True
                self.cmd = ((0.0, 0.0, 0.0), 0.0)
                print(f"    收得到 PX4 的回報（最近 2 秒：VFR_HUD {n_hud} 筆、ATTITUDE_TARGET {n_att} 筆）")
                print(">>> 可以解鎖：SwD 解鎖（油門留在最低），3 秒內 SwG 撥到 Offboard。")
                print(f"    （最多等 {self.args.wait:.0f} 秒；現在送的是全 0 指令，PX4 不在 Offboard 時不會用）")
            elif now - self.t0 > 15.0:
                if not connected:
                    self._stop(2, "15 秒內沒有連上飛控（/mavros/state）。先開 ros2 launch takeoff_land mavros_only.launch.py，"
                                  "等它連上再執行")
                else:
                    self._stop(2, "收不到 PX4 的回報（/uas1/mavlink_source 沒有 VFR_HUD），沒辦法判斷，先不要解鎖。"
                                  "把兩個視窗的輸出給 Claude 看")

        elif self.phase == "WAIT":
            if not state_fresh:
                self._stop(3, "MAVROS 的狀態 3 秒沒更新（斷線？），停止")
            elif kill_on:
                self._stop(3, "Kill 開關被打開，停止")
            elif armed and mode == "OFFBOARD":
                self.phase = "RUN"
                self.t_run = now
                t = now
                for name, dur, _, _ in self.seq:
                    self.seg_times.append((name, t, t + dur))
                    t += dur
                print(f">>> 已解鎖、在 Offboard：開始送測試指令（約 {t - now:.1f} 秒）。不要碰搖桿。")
                print("    PX4 會印 Takeoff detected（推力超過 0.09，PX4 就當作起飛了），這是正常的。"
                      "這段時間撥 SwD 上鎖會被拒絕；要中止就撥 SwG 或 Kill")
            else:
                if armed and self._armed_wait_since is None:
                    self._armed_wait_since = now
                    print("    已解鎖：3 秒內把 SwG 撥到 Offboard（解鎖後 11 秒沒起飛，PX4 會自己上鎖）")
                elif not armed and self._armed_wait_since is not None:
                    self._armed_wait_since = None
                    print("    PX4 已上鎖（飛手上鎖，或解鎖後太久沒進 Offboard、PX4 自己上鎖）。"
                          "要重來：SwG 撥回 Position、SwD 撥回未解鎖，再解鎖、3 秒內撥 Offboard")
                if now - self._last_wait_note > 5.0:
                    self._last_wait_note = now
                    print(f"    等待中：模式 {mode or '?'}、{'已解鎖' if armed else '未解鎖'}"
                          f"（還剩 {max(0.0, self.args.wait - (now - self.t_phase)):.0f} 秒）")
                if now - self.t_phase > self.args.wait:
                    self._stop(4, f"{self.args.wait:.0f} 秒內沒有解鎖並撥 Offboard，結束")

        elif self.phase == "RUN":
            if not state_fresh:
                self._stop(3, "MAVROS 的狀態 3 秒沒更新（斷線？），停止送指令")
            elif kill_on:
                self._stop(3, "Kill 開關被打開，停止送指令")
            elif not armed:
                self._stop(3, "飛機被上鎖了，停止送指令")
            elif mode != "OFFBOARD":
                self._stop(3, f"PX4 已離開 Offboard（現在 {mode}：飛手撥了開關或動了搖桿），停止送指令")
            else:
                cur = None
                for i, (name, a, b) in enumerate(self.seg_times):
                    if a <= now < b:
                        cur = i
                        break
                if cur is None:
                    self.phase = "DISARM"
                    self.t_phase = now
                    self.cmd = ((0.0, 0.0, 0.0), 0.0)
                    self.disarm_next_t = now
                    print(">>> 測試指令送完，要求 PX4 上鎖…")
                else:
                    name, _, rates, thr = self.seq[cur]
                    seg = name
                    if self.cmd != (rates, thr):
                        self.cmd = (rates, thr)
                        if name in SEG_TEXT:
                            wx, wy, wz = rates
                            print(f"    [{name:7s}] {SEG_TEXT[name]}：送 FLU ({wx:+.2f}, {wy:+.2f}, {wz:+.2f}) rad/s，"
                                  f"推力 {thr:.2f}")

        elif self.phase == "DISARM":
            el = now - self.t_phase
            f = self.disarm_future
            if f is not None and f.done():
                self.disarm_future = None
                try:
                    res = f.result()
                except Exception:
                    res = None
                if res is not None and res.success:
                    self.disarm_log.append([round(el, 2), "accepted", int(res.result)])
                    self.disarmed_ok = True
                else:
                    r = int(res.result) if res is not None else -1
                    self.disarm_log.append([round(el, 2), "denied", r])
                    print(f"    PX4 還不讓上鎖（MAV_RESULT {r}：還沒判定落地），{DISARM_RETRY_S:.1f} 秒後再試")
                    self.disarm_next_t = now + DISARM_RETRY_S
            elif f is not None and now - self.disarm_sent_t > DISARM_REPLY_S:
                self.disarm_future = None
                self.disarm_log.append([round(el, 2), "no reply", -1])
                self.disarm_next_t = now

            if self.disarmed_ok or (state_fresh and not armed):
                print("    PX4 已上鎖。")
                self._stop(0, "")
            elif el > DISARM_TIMEOUT_S:
                self.end_armed = True
                print(f"    {DISARM_TIMEOUT_S:.0f} 秒內 PX4 都沒有上鎖：停止送指令。斷流 1 秒後 PX4 會自己降落"
                      "（COM_OBL_RC_ACT 4），判定落地 2 秒後上鎖。等不到就 SwG 撥 Land；"
                      "馬達還在轉就用 Kill（SwF，拆槳時可以直接用）")
                self._stop(0, "")
            elif self.disarm_future is None and now >= self.disarm_next_t:
                if self.cli_arm.service_is_ready():
                    req = CommandBool.Request()
                    req.value = False
                    self.disarm_future = self.cli_arm.call_async(req)
                    self.disarm_sent_t = now
                    self.disarm_log.append([round(el, 2), "sent", 0])
                else:
                    if not self._no_service_note:
                        self._no_service_note = True
                        print("    找不到 /mavros/cmd/arming：請飛手把 SwD 撥回未解鎖（PX4 判定落地 2 秒後也會自己上鎖）")
                    self.disarm_next_t = now + DISARM_RETRY_S

        if self.streaming:
            self._publish()
        (wx, wy, wz), thr = self.cmd
        a = self.att[-1][1] if self.att else (float("nan"),) * 3
        h = self.thr[-1][1] if self.thr else -1
        sv = self.servo[-1][1] if self.servo else (0, 0, 0, 0)
        self.rows.append([f"{now - self.t0:.3f}", self.phase, seg, int(self.streaming), f"{wx:.3f}", f"{wy:.3f}",
                          f"{wz:.3f}", f"{thr:.3f}", mode, int(armed), f"{a[0]:.4f}", f"{a[1]:.4f}", f"{a[2]:.4f}",
                          h, *sv, self.kill_pwm if self.kill_pwm is not None else ""])

    # ── 判斷 ──────────────────────────────────────────────────────────
    def evaluate(self):
        # 中途停止：模式／上鎖每秒才更新一次，停止前 STATE_LAG_S 內才結束的段落可能已經不是測試指令，不判斷
        t_cut = math.inf
        if self.stop_phase == "RUN" and self.t_stop is not None:
            t_cut = self.t_stop - STATE_LAG_S
        segs = {}
        for (name, a, b), (_, _, rates, thrust) in zip(self.seg_times, self.seq):
            win = (a + SKIP_S, b)
            att = [v for t, v in self.att if win[0] <= t <= win[1]]
            thr = [v for t, v in self.thr if win[0] <= t <= win[1]]
            srv = [v for t, v in self.servo if win[0] <= t <= win[1]]
            wx, wy, wz = rates
            segs[name] = {
                "flu_cmd": [wx, wy, wz], "thrust_cmd": thrust,
                "expect_frd": [wx + 0.0, -wy + 0.0, -wz + 0.0], "complete": b <= t_cut,   # + 0.0：不印 −0.00
                "t_start": round(a - self.t0, 3), "t_end": round(b - self.t0, 3),
                "n_att": len(att), "frd_mean": [_mean([v[i] for v in att]) for i in range(3)],
                "n_thr": len(thr), "throttle_mean": _mean(thr),
                "motors_mean": [_mean([v[i] for v in srv]) for i in range(4)],
            }
        verdict = {}
        for name in ("level", "roll+", "pitch+", "yaw+"):
            s = segs.get(name)
            if s is None or not s["complete"]:
                verdict[name] = "沒跑完"
                continue
            if s["n_att"] < 2:
                verdict[name] = "資料不足"
                continue
            ok = True
            for i in range(3):
                exp, got = s["expect_frd"][i], s["frd_mean"][i]
                if exp == 0.0:
                    ok &= abs(got) <= 0.05
                else:
                    ok &= (got * exp > 0) and abs(got - exp) <= 0.3 * abs(exp) + 0.03
            verdict[name] = "對" if ok else "錯"
        lv, st = segs.get("level"), segs.get("thrust")
        if not lv or not st or not lv["complete"] or not st["complete"]:
            verdict["thrust"] = "沒跑完"
        elif lv["n_thr"] < 2 or st["n_thr"] < 2:
            verdict["thrust"] = "資料不足"
        else:
            ok = (abs(lv["throttle_mean"] - 100 * BASE_THRUST) <= 3.0
                  and abs(st["throttle_mean"] - 100 * STEP_THRUST) <= 3.0)
            verdict["thrust"] = "對" if ok else "錯"
        return segs, verdict


def main():
    ap = argparse.ArgumentParser(description="拆槳測試旋轉指令的方向與推力（繞箱子 policy 實飛前）")
    ap.add_argument("--props-off", action="store_true", help="確認螺旋槳已經全部拆掉（必填）")
    ap.add_argument("--rate", type=float, default=MAX_RATE,
                    help=f"每段的角速度 rad/s（{MIN_RATE:.2f}～{MAX_RATE:.2f}）")
    ap.add_argument("--wait", type=float, default=120.0, help="等飛手解鎖並撥 Offboard 的秒數")
    ap.add_argument("--kill-channel", type=int, default=11, help="Kill 開關的通道（RC_MAP_KILL_SW）")
    ap.add_argument("--kill-on-pwm", type=int, default=1500, help="Kill 通道大於這個 PWM = 開")
    ap.add_argument("--log-dir", default=os.path.join(HERE, "logs"))
    args = ap.parse_args()

    if not args.props_off:
        print("拒絕執行：這個測試會讓馬達轉。螺旋槳全部拆掉之後，加上 --props-off 再執行。")
        return 2
    if not MIN_RATE <= args.rate <= MAX_RATE:
        print(f"拒絕執行：--rate 要在 {MIN_RATE:.2f}～{MAX_RATE:.2f} rad/s 之間"
              "（太小分不出正負號，太大超出測試上限）。")
        return 2

    print("=" * 66)
    print("旋轉指令拆槳測試（rate_sign_test.py）：程式不解鎖、不切模式。")
    print(f"送出上限：角速度 ±{MAX_RATE:.2f} rad/s、推力 {STEP_THRUST:.2f}（懸停約 0.65）。")
    print("中止：SwG 撥到 Position 或 Land，或 Kill（SwF）。測試中撥 SwD 上鎖會被 PX4 拒絕。")
    print("=" * 66)

    rclpy.init()
    node = RateSignTest(args)
    try:
        while rclpy.ok() and node.result is None:
            rclpy.spin_once(node, timeout_sec=0.02)
        # 結束後再收 0.3 s 的回報（延遲），不送任何指令
        t_end = time.monotonic() + 0.3
        while rclpy.ok() and time.monotonic() < t_end:
            rclpy.spin_once(node, timeout_sec=0.02)
    except (KeyboardInterrupt, ExternalShutdownException):
        node.streaming = False
        if node.result is None:
            node.stop_phase = node.phase
            node.t_stop = time.monotonic()
            node.result = (3, "按了 Ctrl-C：已停止送指令（PX4 若還在 Offboard，1 秒後會自己降落，判定落地 2 秒後上鎖）")
    code, msg = node.result if node.result else (3, "中斷")

    segs, verdict = node.evaluate() if node.seg_times else ({}, {})
    if msg:
        print(f">>> {msg}")

    if segs:
        print()
        print("段落      送出 FLU (x, y, z)        PX4 收到 FRD (roll, pitch, yaw)   應該是               判斷")
        for name in ("level", "roll+", "pitch+", "yaw+"):
            s = segs[name]
            f = s["flu_cmd"]
            g = s["frd_mean"]
            e = s["expect_frd"]
            print(f"{name:8s}  ({f[0]:+.2f}, {f[1]:+.2f}, {f[2]:+.2f})        "
                  f"({g[0]:+.3f}, {g[1]:+.3f}, {g[2]:+.3f}) n={s['n_att']:<3d}     "
                  f"({e[0]:+.2f}, {e[1]:+.2f}, {e[2]:+.2f})   {verdict.get(name, '')}")
        print(f"推力      {BASE_THRUST:.2f} → {STEP_THRUST:.2f}                  油門 {segs['level']['throttle_mean']:.1f} % → "
              f"{segs['thrust']['throttle_mean']:.1f} %                {100 * BASE_THRUST:.0f} → {100 * STEP_THRUST:.0f} %          "
              f"{verdict.get('thrust', '')}")

    bad = [k for k in JUDGED if verdict.get(k) == "錯"]
    if code == 0:
        if segs and all(verdict.get(k) == "對" for k in JUDGED):
            summary = "PASS：三個旋轉方向和推力都對。可以進行下一步（繞箱子實飛）"
        elif bad:
            code, summary = 1, f"FAIL：{'、'.join(bad)} 不對。不要實飛，把這次的紀錄給 Claude 看"
        else:
            code, summary = 4, ("資料不足：PX4 的回報太少（ATTITUDE_TARGET／VFR_HUD）。"
                                "不要實飛，下載這次的飛行日誌（ULog）給 Claude 確認")
    elif code == 3:
        summary = "測試中途停止，結果不完整（「沒跑完」的段落沒有判斷）"
        if bad:
            summary += f"；已跑完的段落裡 {'、'.join(bad)} 不對，不要實飛，把紀錄給 Claude 看"
    else:
        summary = {2: "沒有開始測試", 4: "沒有完成測試"}.get(code, "結束")
    if node.end_armed:
        summary += "。注意：程式結束時 PX4 還沒確認上鎖，靠近飛機前先看 QGC 或聽馬達"
    print()
    print(f">>> 結果：{summary}")

    os.makedirs(args.log_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = os.path.join(args.log_dir, f"ratetest_{stamp}")
    try:
        with open(base + ".csv", "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow(["t_s", "phase", "segment", "streaming", "cmd_x_flu", "cmd_y_flu", "cmd_z_flu", "cmd_thrust",
                        "mode", "armed", "px4_roll_frd", "px4_pitch_frd", "px4_yaw_frd", "throttle_pct",
                        "m1", "m2", "m3", "m4", "kill_pwm"])
            w.writerows(node.rows)
        with open(base + ".json", "w", encoding="utf-8") as fp:
            json.dump(_clean({"exit_code": code, "summary": summary, "rate": node.rate, "base_thrust": BASE_THRUST,
                              "step_thrust": STEP_THRUST, "settle_s": SETTLE_S, "stop_phase": node.stop_phase,
                              "end_armed": node.end_armed, "segments": segs, "verdict": verdict,
                              "disarm_log": node.disarm_log, "fcu_text": node.fcu_text,
                              "n_attitude_target": len(node.att), "n_vfr_hud": len(node.thr),
                              "n_servo": len(node.servo), "args": vars(args)}),
                      fp, ensure_ascii=False, indent=1)
        print(f"    紀錄：{base}.csv、{base}.json")
    except OSError as e:
        print(f"    紀錄寫不進去：{e}")
    try:
        node.destroy_node()
    except Exception:
        pass
    rclpy.try_shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
