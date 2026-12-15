#!/usr/bin/env python3
"""假的 PX4 + MAVROS + px4_sensor_reader + Gemini 2，給 orbit_flight_node 的離線任務測試用（2026-09-23）。

照 ~/drone_ws_jeremy/src/takeoff_land_barometer/test/offline_fake_px4.py 的介面（/px4/state、/px4/sensors
JSON、/mavros/altitude、/mavros/rc/in、arming／set_mode／get_parameters／param pull 服務），另外加上：
    /mavros/local_position/pose、velocity_local（30 Hz，BEST_EFFORT）
    /camera/color/image_raw（15 Hz，rgb8 640×360）與 camera_info（訓練相機內參）
    /mavros/setpoint_raw/attitude（AttitudeTarget）：角速度＋推力模式
機體模型（50 Hz）：
    OFFBOARD 時依「最後收到的 setpoint 種類」決定控制方式（PX4 mavlink_receiver 依訊息設定
    offboard_control_mode，最後一筆為準）：
      位置 → PX4 風格位置迴路（xy P 0.95、速度落後 0.55 s、3 m/s²；z P 1.0 限 0.5 m/s；拉平 0.2 s）
      角速度 → 姿態由機體角速度積分（落後 0.05 s）；推力比 = (油門 / T_hover_true)^p_true；
               加速度 = 機體 z 軸 × g × 推力比 − g − 0.3 v
    POSCTL（飛手）→ 飛向 pilot_target（水平 0.5 m/s、垂直 0.5 m/s、yaw 0.5 rad/s）
    AUTO.LAND → 0.5 m/s 下降、水平煞停；落地 1 s 自動上鎖
    OFFBOARD 超過 COM_OF_LOSS_T 1.0 s 沒有 setpoint → failsafe AUTO.LAND（COM_OBL_RC_ACT 4）
    kill switch → 馬達停（以 0.6 m/s 掉落），5 s 後上鎖
    NEW (2026-10-01 ASSIST／ANCHOR)：
    飛手解鎖後 prflt_disarm_s（10 s，COM_DISARM_PRFLT）內沒離地 → 自動上鎖
    drift_v（director 設定，m/s）：位置估計（MAVROS 位姿、/px4/sensors）相對真值的偏移以這個速度增加，
        模擬 GPS 在地上就飄（2026-10-01 實飛：30–60 s 飄 0.6–1.4 m）。位置迴路追的是估計值，所以真值 = setpoint − 偏移
    sc no_lift：OFFBOARD 位置控制無法離地（模擬沒裝槳、電量不足）
    NEW (2026-10-19 AUTOARM)，照 PX4 v1.17.0 原始碼：
    sc cmd_arm：接受節點送的解鎖（Commander::arm()：OFFBOARD 沒有 setpoint 串流 → 拒絕；POSCTL 油門 > 0.2 → 拒絕；
        kill 開著 → 拒絕）。沒設 cmd_arm 的舊情境照舊一律拒絕並記錄（節點不應該要求解鎖）
    set_mode OFFBOARD：未解鎖時一律接受（UserModeIntention.cpp 54–55 行；未解鎖時失效保護不動作，
        framework.cpp 452 行，所以顯示的模式就是 OFFBOARD）；已解鎖時要有 setpoint 串流。sc deny_offboard = 一律拒絕
    遙控器：CH3 油門 rc_thr（校正 920／1787，TRIM = MIN → PX4 用中點 1353）、CH5 模式開關 rc_mode
        （1065 Land／1499 Offboard／1933 Position，第 1／4／6 格）。pilot(switch=) 照 PX4：開關位置改變才切模式；
        pilot(throttle=) 在已解鎖的 OFFBOARD 中變化超過 0.3（COM_RC_STICK_OV 30%）→ POSCTL「Pilot took over using sticks」
    get_parameters：RC_MAP_*、RC3／RC5 校正、MAN_DEADZONE、COM_FLTMODE1～6（sc px4_params 可覆蓋）
    注意：舊情境用的 pilot(mode=) 仍是「沒有串流就拒絕 OFFBOARD」的舊假設（PX4 v1.17.0 未解鎖時其實會接受）；
        舊流程（飛手在 POSCTL 解鎖再撥）不受這一點影響，沒改
沒有真的硬體、沒有 MAVROS、沒有螺旋槳。
"""
import array
import json
import math
import time

import numpy as np
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import Altitude, AttitudeTarget, PositionTarget, RCIn
from mavros_msgs.srv import CommandBool, ParamPull, SetMode
from rcl_interfaces.msg import ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

_BE = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST,
                 depth=10, durability=DurabilityPolicy.VOLATILE)
G = 9.81


def quat_from_euler(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class FakePX4Orbit(Node):
    def __init__(self, sc):
        super().__init__("fake_px4_orbit")
        self.sc = sc
        self.rng = np.random.default_rng(sc.get("seed", 0))
        self.t0 = time.time()
        # 真值
        self.x, self.y = sc.get("start_xy", (3.0, -1.0))
        self.z = 0.0
        self.vx = self.vy = self.vz = 0.0
        self.roll = self.pitch = 0.0
        self.yaw = sc.get("start_yaw", 0.8)
        self.rates = [0.0, 0.0, 0.0]
        self.bias = sc.get("ekf_bias", -6.0)
        self.h0 = 130.0
        self.Th_true = sc.get("T_hover_true", 0.65)
        self.p_true = sc.get("p_true", 1.67)
        # 飛控
        self.armed = bool(sc.get("armed_at_start", False))
        self.mode = sc.get("init_mode", "POSCTL")
        self.connected = True
        self.kill = 1065
        # NEW (2026-10-19 AUTOARM)：遙控器 CH3 油門、CH5 模式開關（PWM）
        self.rc_thr = int(sc.get("rc_thr", 1353))
        self.rc_mode = int(sc.get("rc_mode", 1499))
        self.sp = None
        self.t_sp = -1e9
        self.att = None
        self.t_att = -1e9
        self.last_type = None
        self.pilot_target = None      # (x, y, alt, yaw)
        self.t_land_ground = None
        self.t_kill = None
        # NEW (2026-10-01)：COM_DISARM_PRFLT、估計值漂移
        self.prflt = float(sc.get("prflt_disarm_s", 10.0))
        self.t_armed = None           # 飛手解鎖的時刻（armed_at_start 不算）
        self.took_off = False
        self.ox = self.oy = 0.0       # 估計值 − 真值（xy）
        self.drift_v = None           # (vx, vy) m/s；None = 不漂
        # 開關（director 用）
        self.pose_on = True
        self.camera_on = True
        # 紀錄
        self.log = []                 # (t, event)
        self.sp_log = []              # (t, "pos"|"att")：收到的時間
        self.stamp_log = []           # (header.stamp, "pos"|"att")：節點送出的時間（跨 topic 順序以這個為準）
        self.samples = []             # (t, mode, armed, x, y, z, roll, pitch, yaw, ctrl)
        self.max_impact = 0.0
        self.t_airborne = None
        self.ctrl = "none"
        # 相機影像：固定的漸層（stub policy 不看影像）
        h, w = 360, 640
        img = np.zeros((h, w, 3), np.uint8)
        img[:, :, 0] = np.linspace(40, 200, w, dtype=np.uint8)[None, :]
        img[:, :, 1] = np.linspace(60, 180, h, dtype=np.uint8)[:, None]
        img[:, :, 2] = 90
        self._img_bytes = array.array("B", img.tobytes())
        # 發布
        self.p_state = self.create_publisher(String, "/px4/state", 10)
        self.p_sens = self.create_publisher(String, "/px4/sensors", 10)
        self.p_alt = self.create_publisher(Altitude, "/mavros/altitude", _BE)
        self.p_rc = self.create_publisher(RCIn, "/mavros/rc/in", _BE)
        self.p_pose = self.create_publisher(PoseStamped, "/mavros/local_position/pose", _BE)
        self.p_vel = self.create_publisher(TwistStamped, "/mavros/local_position/velocity_local", _BE)
        self.p_img = self.create_publisher(Image, "/camera/color/image_raw", _BE)
        self.p_ci = self.create_publisher(CameraInfo, "/camera/color/camera_info", _BE)
        self.create_subscription(PositionTarget, "/mavros/setpoint_raw/local", self._cb_sp, 10)
        self.create_subscription(AttitudeTarget, "/mavros/setpoint_raw/attitude", self._cb_att, 10)
        self.create_service(CommandBool, "/mavros/cmd/arming", self._srv_arm)
        self.create_service(SetMode, "/mavros/set_mode", self._srv_mode)
        self.create_service(GetParameters, "/mavros/param/get_parameters", self._srv_get)
        self.create_service(ParamPull, "/mavros/param/pull", self._srv_pull)
        self.create_timer(0.02, self._physics)
        self.create_timer(1.0 / 30.0, self._publish_fast)
        self.create_timer(0.1, self._publish_slow)
        self.create_timer(1.0 / float(sc.get("cam_hz", 15.0)), self._publish_camera)   # 真機 30 fps

    def T(self):
        return time.time() - self.t0

    # ── 服務 ──────────────────────────────────────────────────────────
    def _srv_arm(self, req, res):
        t = self.T()
        if req.value:
            self.log.append((t, "ARM REQUEST"))
            if not self.sc.get("cmd_arm"):
                res.success = False           # 舊情境：節點不應該要求解鎖；一律拒絕並記錄
                return res
            # NEW (2026-10-19 AUTOARM)：照 PX4 v1.17.0 Commander::arm()（549–636 行）
            if self.armed:
                res.success = True
                return res
            why = None
            if self.kill > 1500:
                why = "kill switch"
            elif self.sc.get("deny_arm"):
                why = "scripted denial"
            elif self.mode == "OFFBOARD" and not self._stream_alive(t):
                why = "Resolve system health failures first (no offboard signal)"
            elif self.mode == "POSCTL" and self._thr_norm() > 0.2:
                why = "throttle above center"
            if why:
                self.log.append((t, f"ARM DENIED ({why})"))
                res.success = False
                return res
            self.armed = True
            self.t_armed, self.took_off = t, False
            self.log.append((t, f"ARMED BY COMMAND in {self.mode}"))
            res.success = True
        else:
            self.log.append((t, "DISARM REQUEST"))
            if self.z < 0.05:
                if self.armed:
                    self.log.append((t, "DISARM"))
                self.armed = False
                res.success = True
            else:
                res.success = False
        return res

    def _srv_mode(self, req, res):
        t = self.T()
        self.log.append((t, f"MODE {req.custom_mode}"))
        # 2026-10-19 AUTOARM：PX4 v1.17.0 未解鎖時一律接受切換（UserModeIntention.cpp 54–55 行）
        if req.custom_mode == "OFFBOARD" and (self.sc.get("deny_offboard")
                                              or (self.armed and not self._stream_alive(t))):
            res.mode_sent = True              # PX4 會拒絕，但 MAVROS 仍回報已送出
            self.log.append((t, "OFFBOARD REFUSED"))
            return res
        self.mode = req.custom_mode
        res.mode_sent = True
        return res

    def _srv_get(self, req, res):
        vals = {"COM_RC_OVERRIDE": 3, "COM_OBL_RC_ACT": 4,
                "EKF2_HGT_REF": 0, "EKF2_GPS_CTRL": 5, "EKF2_BARO_CTRL": 1,
                # NEW (2026-10-19 AUTOARM)：這台 10/19 ULog 191 的值。整數參數用 int、浮點數參數用 float
                "RC_MAP_FLTMODE": 5, "RC_MAP_THROTTLE": 3, "MAN_DEADZONE": 0.1,
                "RC3_MIN": 920.0, "RC3_TRIM": 920.0, "RC3_MAX": 1787.0, "RC3_REV": 1.0,
                "RC5_MIN": 1000.0, "RC5_TRIM": 1500.0, "RC5_MAX": 2000.0, "RC5_REV": 1.0,
                "COM_FLTMODE1": 11, "COM_FLTMODE2": -1, "COM_FLTMODE3": -1,
                "COM_FLTMODE4": 7, "COM_FLTMODE5": -1, "COM_FLTMODE6": 2}
        vals.update(self.sc.get("px4_params", {}))
        for n in req.names:
            pv = ParameterValue()
            if n in vals:
                if isinstance(vals[n], float):
                    pv.type = ParameterType.PARAMETER_DOUBLE
                    pv.double_value = vals[n]
                else:
                    pv.type = ParameterType.PARAMETER_INTEGER
                    pv.integer_value = int(vals[n])
            res.values.append(pv)
        return res

    def _srv_pull(self, req, res):
        res.success = True
        res.param_received = 5
        return res

    # ── setpoint ─────────────────────────────────────────────────────
    def _cb_sp(self, msg):
        t = self.T()
        self.sp, self.t_sp, self.last_type = msg, t, "pos"
        self.sp_log.append((t, "pos"))
        self.stamp_log.append((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, "pos"))

    def _cb_att(self, msg):
        t = self.T()
        self.att, self.t_att, self.last_type = msg, t, "att"
        self.sp_log.append((t, "att"))
        self.stamp_log.append((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, "att"))

    def _stream_alive(self, t, limit=0.5):
        return max(self.t_sp, self.t_att) > t - limit

    # ── 飛手 ──────────────────────────────────────────────────────────
    def _thr_norm(self, pwm=None):
        """油門 −1～+1，照 PX4 rc_update.cpp（RC3_TRIM = MIN → 中點 (920+1787)//2 = 1353）。"""
        v = float(self.rc_thr if pwm is None else pwm)
        mn, tr, mx = 920.0, 1353.0, 1787.0
        if v <= tr:
            return -1.0 if v <= mn else -1.0 + (v - mn) / (tr - mn)
        return 1.0 if v > mx else (v - tr) / (mx - tr)

    @staticmethod
    def _slot_mode(pwm):
        """CH5 PWM → PX4 模式（第 1 格 Land ≤1106、第 4 格 Offboard 1457–1631、第 6 格 Position ≥1807，其他沒設定）。"""
        if pwm <= 1106:
            return "AUTO.LAND"
        if 1457 <= pwm <= 1631:
            return "OFFBOARD"
        if pwm >= 1807:
            return "POSCTL"
        return None

    def pilot(self, arm=None, mode=None, target=None, switch=None, throttle=None):
        t = self.T()
        # NEW (2026-10-19 AUTOARM)：模式開關，照 PX4 v1.17.0：位置改變才送切換（ManualControl.cpp 176 行）；
        # 未解鎖一律接受（UserModeIntention.cpp 54–55 行）；已解鎖時 OFFBOARD 要有 setpoint 串流
        if switch is not None:
            old = self._slot_mode(self.rc_mode)
            self.rc_mode = int(switch)
            new = self._slot_mode(self.rc_mode)
            if new is not None and new != old and new != self.mode:
                if new == "OFFBOARD" and self.armed and not self._stream_alive(t):
                    self.log.append((t, "PILOT SWITCH OFFBOARD REFUSED (armed, no setpoint stream)"))
                else:
                    self.mode = new
                    self.log.append((t, f"PILOT SWITCH {new}"))
        # NEW (2026-10-19 AUTOARM)：油門；已解鎖的 OFFBOARD 中變化 > 0.3（COM_RC_STICK_OV 30%）→ POSCTL
        if throttle is not None:
            d = abs(self._thr_norm(throttle) - self._thr_norm())
            self.rc_thr = int(throttle)
            self.log.append((t, f"PILOT THROTTLE {self.rc_thr}"))
            if self.armed and self.mode == "OFFBOARD" and d > 0.3:
                self.mode = "POSCTL"
                self.log.append((t, "PILOT TOOK OVER USING STICKS"))
        if arm and not self.armed:
            if self.kill > 1500:
                self.log.append((t, "PILOT ARM REFUSED (kill)"))
            elif self.mode not in ("POSCTL", "ALTCTL", "MANUAL", "STABILIZED"):
                # PX4 v1.17.0 Commander.cpp 599–608 行：遙控器開關不能在 OFFBOARD／AUTO 解鎖
                self.log.append((t, f"PILOT ARM REFUSED (switch to manual mode first; mode {self.mode})"))
            else:
                self.armed = True
                self.t_armed, self.took_off = t, False
                self.log.append((t, "PILOT ARM"))
        if target is not None:
            self.pilot_target = tuple(target)
        if mode is not None and mode != self.mode:
            if mode == "OFFBOARD" and not self._stream_alive(t):
                self.log.append((t, "PILOT OFFBOARD REFUSED (no setpoint stream)"))
            else:
                self.mode = mode
                self.log.append((t, f"PILOT MODE {mode}"))

    # ── 物理 50 Hz ────────────────────────────────────────────────────
    def _physics(self):
        dt = 0.02
        t = self.T()
        if self.drift_v is not None:
            self.ox += self.drift_v[0] * dt
            self.oy += self.drift_v[1] * dt
        if self.armed and self.z > 0.1:
            self.took_off = True
        if (self.armed and self.t_armed is not None and not self.took_off
                and t - self.t_armed > self.prflt):
            self.armed = False
            self.t_armed = None
            self.log.append((t, f"AUTO-DISARM (no take-off within {self.prflt:.0f} s of the arm)"))
        if self.mode == "OFFBOARD" and self.armed and not self._stream_alive(t, 1.0):
            self.mode = "AUTO.LAND"
            self.log.append((t, "FAILSAFE OFFBOARD LOSS -> AUTO.LAND"))
        if self.kill > 1500 and self.armed:
            self.t_kill = self.t_kill or t
            self.ctrl = "kill"
            self.vx = self.vy = 0.0
            self.vz = -0.6 if self.z > 0 else 0.0
            self.z = max(0.0, self.z + self.vz * dt)
            if t - self.t_kill > 5.0:
                self.armed = False
                self.log.append((t, "KILL-DISARM"))
            self._record(t)
            return
        if not self.armed:
            self.ctrl = "disarmed"
            if self.z > 0.0:                  # 空中被上鎖：掉落
                self.vz -= G * dt
                self.z += self.vz * dt
                self._ground(t)
            self._record(t)
            return

        ax = ay = az = 0.0
        if self.mode == "OFFBOARD" and self.last_type == "att" and t - self.t_att < 1.0:
            self.ctrl = "rate"
            m = self.att
            cmd = (m.body_rate.x, m.body_rate.y, m.body_rate.z)
            for i in range(3):
                self.rates[i] += (cmd[i] - self.rates[i]) * dt / 0.05
            p, q, r = self.rates
            cph, sph = math.cos(self.roll), math.sin(self.roll)
            cth = math.cos(self.pitch)
            self.roll += (p + (q * sph + r * cph) * math.tan(self.pitch)) * dt
            self.pitch += (q * cph - r * sph) * dt
            self.yaw = wrap(self.yaw + (q * sph + r * cph) / cth * dt)
            thr = max(0.0, min(1.0, float(m.thrust)))
            ratio = (thr / self.Th_true) ** self.p_true
            bz = self._body_z()
            ax = bz[0] * G * ratio - 0.3 * self.vx
            ay = bz[1] * G * ratio - 0.3 * self.vy
            az = bz[2] * G * ratio - G - 0.3 * self.vz
            self.vx += ax * dt
            self.vy += ay * dt
            self.vz += az * dt
        else:
            self._level(dt)
            if self.mode == "OFFBOARD" and self.last_type == "pos" and t - self.t_sp < 1.0:
                self.ctrl = "pos"
                s = self.sp
                # PX4 追的是估計值：真值的目標 = setpoint − 估計偏移
                self._xy_track(float(s.position.x) - self.ox, float(s.position.y) - self.oy, 0.95, 1.5, dt)
                z_ekf = self.z + self.bias
                vz_c = max(-0.5, min(0.5, 1.0 * (float(s.position.z) - z_ekf)))
                if self.sc.get("no_lift") and self.z <= 0.0:
                    vz_c = min(vz_c, 0.0)         # 沒有升力：留在地上
                self.vz += (vz_c - self.vz) * dt / 0.3
                self._yaw_track(float(s.yaw), 1.0, dt)
            elif self.mode == "POSCTL" and self.pilot_target is not None:
                self.ctrl = "pilot"
                px, py, palt, pyaw = self.pilot_target
                self._xy_track(px, py, 1.0, 0.5, dt)
                vz_c = max(-0.5, min(0.5, 1.0 * (palt - self.z)))
                self.vz += (vz_c - self.vz) * dt / 0.3
                self._yaw_track(pyaw, 0.5, dt)
            elif self.mode == "AUTO.LAND":
                self.ctrl = "land"
                self.vx += (0.0 - self.vx) * dt / 0.5
                self.vy += (0.0 - self.vy) * dt / 0.5
                self.vz += ((-0.5 if self.z > 0 else 0.0) - self.vz) * dt / 0.3
            else:
                self.ctrl = "hold"
                self.vx += (0.0 - self.vx) * dt / 0.5
                self.vy += (0.0 - self.vy) * dt / 0.5
                self.vz += (0.0 - self.vz) * dt / 0.3
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.z += self.vz * dt
        self._ground(t)
        if self.t_airborne is None and self.z > 0.3:
            self.t_airborne = t
        if self.mode == "AUTO.LAND" and self.z <= 0.01:
            self.t_land_ground = self.t_land_ground or t
            if t - self.t_land_ground > 1.0:
                self.armed = False
                self.t_armed = None
                self.log.append((t, "AUTO-DISARM (landed)"))
        else:
            self.t_land_ground = None
        self._record(t)

    def _ground(self, t):
        if self.z <= 0.0:
            if self.vz < -1.0:
                self.max_impact = max(self.max_impact, -self.vz)
                self.log.append((t, f"GROUND IMPACT {-self.vz:.2f} m/s"))
            self.z = 0.0
            self.vz = max(0.0, self.vz)
            self.vx = self.vy = 0.0
            self.roll = self.pitch = 0.0

    def _body_z(self):
        cr, sr = math.cos(self.roll), math.sin(self.roll)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        return (cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr)

    def _level(self, dt):
        self.roll += (0.0 - self.roll) * dt / 0.2
        self.pitch += (0.0 - self.pitch) * dt / 0.2
        self.rates = [0.0, 0.0, 0.0]

    def _xy_track(self, tx, ty, kp, vmax, dt):
        vsx, vsy = kp * (tx - self.x), kp * (ty - self.y)
        vn = math.hypot(vsx, vsy)
        if vn > vmax:
            vsx, vsy = vsx * vmax / vn, vsy * vmax / vn
        axx, ayy = (vsx - self.vx) / 0.55, (vsy - self.vy) / 0.55
        an = math.hypot(axx, ayy)
        if an > 3.0:
            axx, ayy = axx * 3.0 / an, ayy * 3.0 / an
        self.vx += axx * dt
        self.vy += ayy * dt

    def _yaw_track(self, target, rate, dt):
        d = wrap(target - self.yaw)
        self.yaw = wrap(self.yaw + max(-rate * dt, min(rate * dt, d)))

    def _record(self, t):
        if int(round(t * 50)) % 5 == 0:
            self.samples.append((t, self.mode, self.armed, self.x, self.y, self.z,
                                 self.roll, self.pitch, self.yaw, self.ctrl))

    # ── 發布 ──────────────────────────────────────────────────────────
    def _publish_fast(self):
        if not self.pose_on or not self.connected:
            return
        now = self.get_clock().now().to_msg()
        ps = PoseStamped()
        ps.header.stamp = now
        ps.header.frame_id = "map"
        ps.pose.position.x = self.x + self.ox + self.rng.normal(0, 0.01)
        ps.pose.position.y = self.y + self.oy + self.rng.normal(0, 0.01)
        ps.pose.position.z = self.z + self.bias + self.rng.normal(0, 0.01)
        q = quat_from_euler(self.roll, self.pitch, self.yaw)
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
        self.p_pose.publish(ps)
        tw = TwistStamped()
        tw.header.stamp = now
        tw.twist.linear.x, tw.twist.linear.y, tw.twist.linear.z = self.vx, self.vy, self.vz
        self.p_vel.publish(tw)

    def _publish_slow(self):
        t = self.T()
        st = {"connected": self.connected, "armed": self.armed, "mode": self.mode,
              "guided": True, "manual": False}
        self.p_state.publish(String(data=json.dumps(st)))
        if not self.connected:
            return
        baro = self.h0 + self.z + self.rng.normal(0, 0.05)
        z_ekf = self.z + self.bias
        sens = {"connected": True, "mode": self.mode, "armed": self.armed,
                "local_x": self.x + self.ox + self.rng.normal(0, 0.01),
                "local_y": self.y + self.oy + self.rng.normal(0, 0.01),
                "local_z": z_ekf + self.rng.normal(0, 0.01), "yaw": self.yaw,
                "vel_x": self.vx, "vel_y": self.vy, "vel_z": self.vz,
                "gps_quality": {"fix_type": 3, "satellites": 20, "hdop": 0.6, "vdop": 0.9, "h_acc_m": 0.5},
                "baro_alt_m": baro, "battery": {"voltage_V": 23.0, "percentage_display": 80.0},
                "battery_pct": 80.0}
        self.p_sens.publish(String(data=json.dumps(sens)))
        m = Altitude()
        m.monotonic = baro
        m.amsl = baro
        m.local = z_ekf
        m.relative = self.z
        self.p_alt.publish(m)
        rc = RCIn()
        rc.channels = [1500, 1500, self.rc_thr, 1500, self.rc_mode] + [1000] * 5 + [self.kill] + [1000] * 5
        self.p_rc.publish(rc)

    def _publish_camera(self):
        if not self.camera_on:
            return
        now = self.get_clock().now().to_msg()
        im = Image()
        im.header.stamp = now
        im.header.frame_id = "camera_color_optical_frame"
        im.height, im.width = 360, 640
        im.encoding = self.sc.get("cam_encoding", "rgb8")
        im.step = 640 * 3
        im.data = self._img_bytes
        self.p_img.publish(im)
        ci = CameraInfo()
        ci.header.stamp = now
        ci.width, ci.height = 640, 360
        fx = self.sc.get("cam_fx", 344.704)
        ci.k = [fx, 0.0, 319.146, 0.0, 344.737, 180.512, 0.0, 0.0, 1.0]
        self.p_ci.publish(ci)
