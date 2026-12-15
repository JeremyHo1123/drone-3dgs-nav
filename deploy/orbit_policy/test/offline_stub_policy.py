#!/usr/bin/env python3
"""離線測試用的假 policy：介面與 orbit_runtime.OrbitPolicy 相同（reset／observe／act／vlm_lag／
vlm_error／close、屬性 device／task_name／vlm_async），不需要 torch（2026-09-23）。

它是手寫的繞圈控制器，只用 policy 也看得到的觀測（場景座標的高度、姿態、速度）：
    機體側向速度固定 0.5 m/s、yaw rate 固定 0.2 rad/s → 半徑 0.5 / 0.2 = 2.5 m 的圓，機頭朝內
    （逆時針 = 往機體右邊移動、機頭左轉；順時針相反）
    速度誤差 → 期望傾角 → 角速度（FLU：正 pitch 機頭朝下往前加速、正 roll 往右加速）
    高度 1.0 m（場景）→ 推力，油門 = T_hover × 推力比^(1/p)
behaviour 讓它故意出錯，測試飛行節點的安全機制：
    orbit      正常繞圈
    stall      轉了 stall_deg 度後停住懸停
    wrong_way  反方向繞
    drift_out  2 s 後往後退（遠離箱子）→ 半徑超出
    sink       2 s 後目標高度 0.1 m → 太低
    tilt       2 s 後持續 roll 0.5 rad/s → 傾斜超出
    hang       第 hang_step 步卡住 hang_s 秒（模擬 GPU 卡住）
    nan        第 nan_step 步輸出 NaN
    slow       從第 slow_step 步起每步 0.2 s（超過 max_step_s）；slow_step 0 = 暖機就慢
"""
import math
import time
from dataclasses import dataclass

G = 9.81
TASKS = ["[Task 0] Fly a CLOCKWISE circle around the box while facing it",
         "[Task 1] Fly a COUNTERCLOCKWISE circle around the box while facing it"]


@dataclass
class StubCommand:
    body_rate_flu: tuple
    px4_thrust: float
    sim_thrust_frac: float
    raw_action: tuple
    type_mask: int = 128


def euler(q):
    x, y, z, w = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class StubOrbitPolicy:
    def __init__(self, instruction=0, behaviour="orbit", T_hover=0.65, thrust_exponent=1.67,
                 stall_deg=60.0, hang_step=40, hang_s=1.0, nan_step=40, speed=0.5, slow_step=40):
        self.device = "cpu"
        self.task_name = TASKS[instruction]
        self.dir = 1 if "COUNTERCLOCKWISE" in self.task_name else -1
        self.vlm_async = None
        self.behaviour = behaviour
        self.T_hover, self.p = T_hover, thrust_exponent
        self.stall_deg, self.hang_step, self.hang_s, self.nan_step = stall_deg, hang_step, hang_s, nan_step
        self.speed = speed
        self.slow_step = slow_step
        self.progress = 0
        self.vlm_step = 0
        self.n_reset = 0
        self.n_act = 0

    def vlm_lag(self):
        return 0

    def vlm_error(self):
        return None

    def close(self):
        pass

    def reset(self, state, image):
        self.st = state
        self.progress = 0
        self.turned = 0.0
        self.prev_yaw = None
        self.n_reset += 1

    def observe(self, state, image):
        self.st = state

    def act(self):
        self.n_act += 1
        k = self.progress
        self.progress += 1
        el = k * 0.05
        b = self.behaviour
        if b == "hang" and k == self.hang_step:
            time.sleep(self.hang_s)
        if b == "slow" and k >= self.slow_step:
            time.sleep(0.2)
        roll, pitch, yaw = euler(self.st.quat)
        if self.prev_yaw is not None:
            self.turned += math.atan2(math.sin(yaw - self.prev_yaw), math.cos(yaw - self.prev_yaw))
        self.prev_yaw = yaw
        d = -self.dir if b == "wrong_way" else self.dir
        v, omega = self.speed, self.speed / 2.5
        if b == "stall" and abs(math.degrees(self.turned)) >= self.stall_deg:
            v, omega = 0.0, 0.0
        vx, vy, vz = self.st.vel
        v_fwd = math.cos(yaw) * vx + math.sin(yaw) * vy
        v_left = -math.sin(yaw) * vx + math.cos(yaw) * vy
        fwd_des = -0.8 if (b == "drift_out" and el > 2.0) else 0.0
        a_fwd = 1.5 * (fwd_des - v_fwd) + (v * omega if fwd_des == 0.0 else 0.0)
        a_left = 1.5 * (-d * v - v_left)
        pitch_d = math.atan2(a_fwd, G)
        roll_d = -math.atan2(a_left, G)
        p_rate = max(-0.5, min(0.5, 4.0 * (roll_d - roll)))
        q_rate = max(-0.5, min(0.5, 4.0 * (pitch_d - pitch)))
        r_rate = d * omega
        if b == "tilt" and el > 2.0:
            p_rate = 0.5
        z_des = 0.1 if (b == "sink" and el > 2.0) else 1.0
        a_z = 2.0 * (z_des - self.st.z) - 2.0 * vz
        ratio = max(0.0, (G + a_z) / (G * max(0.5, math.cos(roll) * math.cos(pitch))))
        thr = min(1.0, self.T_hover * ratio ** (1.0 / self.p))
        if b == "nan" and k == self.nan_step:
            thr = float("nan")
        return StubCommand(body_rate_flu=(p_rate, q_rate, r_rate), px4_thrust=thr,
                           sim_thrust_frac=0.2438 * ratio, raw_action=(0.0, 0.0, 0.0, 0.0))
