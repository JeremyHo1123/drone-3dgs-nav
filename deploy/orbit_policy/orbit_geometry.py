"""
繞箱子任務的幾何與座標換算（不依賴 torch，飛行節點與離線測試都用）。

座標慣例：
    ENU     MAVROS 的 local 座標（東、北、上），/mavros/local_position/pose、velocity_local
    場景    訓練場景 sunny_baseball_field 的座標，由拍攝時地上的 ArUco tag 定義（z 朝上、地面 z = 0）
    機體    FLU（前、左、上），四元數 (x, y, z, w) 是「機體 → 世界」

訓練時的繞圈（repos/grad_nav/envs/drone_vla_orbit.py）：
    箱子中心（場景）ORBIT_CENTER = (-0.077, 0.575)，半徑 2.5 m，飛控高度 1.0 m，0.5 m/s
    起點方位角 θ（從箱子中心看無人機的方向，場景 x 軸 = 0°、逆時針為正），機頭對準箱子：ψ = θ + 180°
    任務 0「CLOCKWISE」方向 −1（θ 遞減），任務 1「COUNTERCLOCKWISE」方向 +1
    機頭一直對準箱子，所以機頭 yaw 的累計轉角 = 繞過的角度（方向相同）
"""
import collections
import math
from dataclasses import dataclass

ORBIT_CENTER_SCENE = (-0.077, 0.575)
ORBIT_RADIUS = 2.5          # m，訓練值
ORBIT_HEIGHT = 1.0          # m，飛控離地（場景 z）
FC_HEIGHT = 0.313           # m，飛控停在地上時離地（configs/drone/airframe.md）
# 拍攝時 ArUco tag 放在場景原點。從箱子中心看 tag 的方位角：到現場找起點用
TAG_BEARING_DEG = math.degrees(math.atan2(-ORBIT_CENTER_SCENE[1], -ORBIT_CENTER_SCENE[0])) % 360.0  # 277.6


@dataclass
class SceneState:
    z: float
    quat: tuple          # (x, y, z, w)
    vel: tuple           # (vx, vy, vz)


def wrap(a):
    """角度包到 (−π, π]。"""
    return math.atan2(math.sin(a), math.cos(a))


def quat_mul(a, b):  # (x,y,z,w) Hamilton 乘法
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


def heading_xy(q):
    """機體 x 軸（機頭）投影到水平面的方向，已正規化。
    與訓練環境 envs/drone_vla_orbit.py 的 proper_heading_xy() 逐式相同（含分母的 +1e-8）。"""
    x, y, z, w = q
    fx = 1 - 2 * (y * y + z * z)
    fy = 2 * (x * y + w * z)
    n = math.hypot(fx, fy) + 1e-8
    return fx / n, fy / n


def tilt_quat(q):
    """v2 觀測的姿態：去掉 yaw 的四元數 q_yaw(ψ)⁻¹ ⊗ q，統一成 w ≥ 0（2026-09-29）。
    與訓練環境 envs/drone_vla_orbit.py 的 tilt_quat() 逐式相同。
    和世界座標的 yaw 無關：ENU 與場景座標只差一個繞 z 軸的旋轉，所以不論傳入 ENU 還是場景的四元數，
    結果都一樣；q 與 −q 也得到同一個結果（最後統一成 w ≥ 0）。"""
    x, y, z, w = q
    half = 0.5 * math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
    qt = quat_mul((0.0, 0.0, -math.sin(half), math.cos(half)), q)
    return tuple(-c for c in qt) if qt[3] < 0 else qt


def heading_frame_vel(vel, q):
    """v2 觀測的速度：世界速度轉到機頭座標系（前、左、上），只轉 yaw、不轉傾斜（2026-09-29）。
    與訓練環境 envs/drone_vla_orbit.py 的 to_heading_frame(v, proper_heading_xy(q)) 逐式相同。
    和世界座標的 yaw 無關（速度與機頭方向一起轉，相對關係不變）。"""
    hx, hy = heading_xy(q)
    vx, vy, vz = vel
    return (hx * vx + hy * vy, -hy * vx + hx * vy, vz)


def tilt_deg(q):
    """機體 z 軸與世界 z 軸的夾角（度）：cos = 1 − 2(x² + y²)（單位四元數）。"""
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if not n > 0.0:
        return float("nan")
    c = 1.0 - 2.0 * (x * x + y * y) / n
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def scene_state_from_enu(pos_enu, quat_enu, vel_enu, ground_z_enu, yaw_offset, fc_height=FC_HEIGHT):
    """MAVROS（ENU、機體 FLU）→ 場景座標。

    pos_enu / quat_enu / vel_enu：/mavros/local_position/pose 與 /mavros/local_position/velocity_local
    ground_z_enu：起飛前停在地上時的 local z
    yaw_offset：ψ_enu − ψ_scene（同一個機頭方向，在 ENU 與場景座標的 yaw 差），見 yaw_offset_from_start()
    fc_height：飛控（機體原點）停在地上時離地 0.313 m（configs/drone/airframe.md）
    """
    c, s = math.cos(-yaw_offset), math.sin(-yaw_offset)
    qz = (0.0, 0.0, math.sin(-yaw_offset / 2), math.cos(-yaw_offset / 2))
    q = quat_mul(qz, quat_enu)
    vx, vy, vz = vel_enu
    return SceneState(z=pos_enu[2] - ground_z_enu + fc_height, quat=q,
                      vel=(c * vx - s * vy, s * vx + c * vy, vz))


def yaw_offset_from_start(quat_enu, start_deg):
    """把無人機放在繞圈起點（場景方位角 start_deg）、機頭對準箱子時呼叫。
    場景中這個機頭方向的 yaw = start_deg + 180°。"""
    return yaw_offset_from_yaw(yaw_of(quat_enu), start_deg)


def yaw_offset_from_yaw(yaw_enu, start_deg):
    return wrap(yaw_enu - (math.radians(start_deg) + math.pi))


def circle_center_enu(x, y, yaw_enu, radius=ORBIT_RADIUS):
    """無人機在圓上、機頭對準箱子：箱子中心在機頭正前方 radius 公尺。"""
    return x + radius * math.cos(yaw_enu), y + radius * math.sin(yaw_enu)


def circular_mean(angles):
    s = sum(math.sin(a) for a in angles)
    c = sum(math.cos(a) for a in angles)
    return math.atan2(s, c)


def task_direction(task_name):
    """任務名稱 → 繞圈方向（+1 逆時針、−1 順時針），與 DroneVLAOrbitEnv.TASKS 相同。"""
    t = task_name.upper()
    if "COUNTERCLOCKWISE" in t:
        return 1
    if "CLOCKWISE" in t:
        return -1
    raise ValueError(f"cannot tell the orbit direction from the task name: {task_name!r}")


class OrbitProgress:
    """用機頭 yaw 的累計轉角算繞了幾度（機頭一直對準箱子，兩者相同）。

    update(yaw, t) 回傳沿指定方向累計的角度（弧度，反方向為負）。每步 yaw 變化遠小於 π
    （模擬上限 0.5 rad/s × 0.05 s），逐步取差值再包角就不會跳。"""

    def __init__(self, yaw0, direction, t0, keep_s=60.0):
        self.prev = float(yaw0)
        self.dir = int(direction)
        self.acc = 0.0
        self.t0 = float(t0)
        self.keep_s = float(keep_s)
        self.hist = collections.deque()     # (t, progress)
        self.hist.append((self.t0, 0.0))

    def update(self, yaw, t):
        if math.isfinite(yaw):
            self.acc += wrap(yaw - self.prev)
            self.prev = yaw
        p = self.dir * self.acc
        self.hist.append((t, p))
        while self.hist and t - self.hist[0][0] > self.keep_s:
            self.hist.popleft()
        return p

    @property
    def progress(self):
        return self.dir * self.acc

    def gained(self, window_s, t):
        """最近 window_s 秒內前進的角度（弧度）；紀錄還不夠長時回傳 None。"""
        if t - self.t0 < window_s:
            return None
        ref = None
        for tt, pp in self.hist:
            if tt <= t - window_s:
                ref = pp
            else:
                break
        if ref is None:
            ref = self.hist[0][1]
        return self.progress - ref
