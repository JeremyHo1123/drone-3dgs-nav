#!/usr/bin/env python3
"""
orbit_flight_node.py — 繞箱子 policy 的飛行程式（程式自己解鎖、起飛、接手；飛手撥 POSITION 隨時接手）
==================================================================================
2026-09-23 新增（~/drone_ws_jeremy/orbit_policy/，來源：本專案 deploy/orbit_policy/）。

流程（飛手 = 拿遙控器的人）：
    地上：無人機放在繞圈起點（離箱子中心 2.5 m、機頭對準箱子），馬達關著啟動本程式
    PREFLIGHT   載入 policy、FCU 連線、COM_RC_OVERRIDE、（auto_arm）遙控器模式開關與油門的 PX4 設定、
                位置、GPS、相機、地面基準、記下起點（位置與機頭方向）、用真實相機暖機量耗時、kill switch 放開
    ARMING      （auto_arm，預設開，2026-10-19 AUTOARM）開始送「停在原地」的位置 setpoint。遙控器模式開關在
                OFFBOARD 那一格、kill 放開、飛機在地上且未解鎖、setpoint 已送 4.5 s（同時收起點樣本）→ 用解鎖前
                2～4 s 重記起點與地面基準 → PX4 不在 OFFBOARD 時要求 OFFBOARD → 解鎖。整個程式只解鎖這一次。
                沒有倒數、不看油門（使用者 2026-10-19 選擇）；
                油門要在解鎖「之前」放中間：解鎖後搖桿一動，PX4 就切 POSITION（COM_RC_OVERRIDE 3）
    WAIT PILOT  （auto_arm:=false，舊做法）飛手解鎖，5 秒內撥到 OFFBOARD（在地上也可以：程式自己起飛，見 ASSIST）；
                或照舊 Position 模式起飛後在任何高度撥 OFFBOARD。機頭對準箱子，搖桿回中
                （2026-10-01 ASSIST；之前要飛手自己懸停在 handoff 高度帶內才撥）
    ASSIST      （assist_handoff，預設開）OFFBOARD 後高度離目標（預設 = handoff 帶中間 0.75 m）超過
                assist_tol：在地上 → 一次給目標高度（同舊 takeoff_land，爬升速度由 PX4 限制）；
                在空中 → 目標以 assist_speed 移動。到達並停穩 assist_settle_s 後才做接手檢查。
                auto_arm:=false 時程式不解鎖、不要求 OFFBOARD
    HANDOFF     程式凍結在切換點，連續 2 秒檢查（高度、速度、機頭偏差、離起點距離、傾斜、
                感測器）都過才接手；沒過就一直原地懸停並顯示原因。auto_arm：撥 POSITION 程式就結束；
                auto_arm:=false：撥回 POSITION 重來
    HOVER       原地懸停 hover_time 秒（位置 setpoint）
    SHADOW      （預設 policy_mode:=shadow）繼續原地懸停，policy 用真實觀測算指令，
                只記錄、發到 /orbit_policy/attitude_cmd，不送給飛控。shadow_time_s 秒後降落
    ORBIT       （policy_mode:=active）policy 的角速度＋推力以 20 Hz 送到
                /mavros/setpoint_raw/attitude；繞滿 orbit_turn_deg（機頭累計轉角）、
                卡住（stall_window_s 內前進 < stall_min_deg）、反方向、逾時 → 煞停
    END HOVER   煞停：改送目前位置的位置 setpoint（PX4 位置控制立刻接手、拉平），懸停 end_hover_s
    LANDING     控制下降到 land_handoff_alt，交給 PX4 AUTO.LAND，等自動上鎖 → DONE

安全機制（除了 AUTOARM 的部分，全部繼承自 ~/drone_ws_jeremy 的 takeoff_land／takeoff_land_barometer，不是複製）：
    - auto_arm：程式只在「模式開關在 OFFBOARD 那一格（PREFLIGHT 用 PX4 參數確認那一格真的是 Offboard）、
      在地上、未解鎖、kill 放開」時要求 OFFBOARD 與解鎖；整個程式只解鎖一次，之後上鎖（落地、PX4 自己上鎖）
      就結束，不再解鎖、不再要求 OFFBOARD。auto_arm:=false：程式從不解鎖、從不要求 OFFBOARD（manual_handoff.py）。
      兩種做法開始時已解鎖都拒絕執行
    - OFFBOARD 以外的模式由飛手完全掌控：任務中 PX4 離開 OFFBOARD（撥 POSITION、撥 Land、
      動搖桿 COM_RC_OVERRIDE）→ 立刻停止所有 setpoint（位置與姿態兩種都停）、不改模式、結束。
      auto_arm 時起飛、爬升、接手檢查期間也一樣（使用者 2026-10-19 選擇；auto_arm:=false 時這段期間
      撥 POSITION 會跟著飛機等飛手再撥回 OFFBOARD）
    - kill switch（ch11）：停止 setpoint、要求 AUTO.LAND、持續要求上鎖、結束（等待期間也有效）
    - 非本程式要求的上鎖、FCU 連線中斷 → 停止 setpoint、結束
    - 超出安全範圍 → AUTO.LAND（見下「繞圈安全範圍」）
本檔新增的部分：
    - ORBIT 期間只送 AttitudeTarget，位置 setpoint 計時器暫停（兩種混送 PX4 會在位置控制與
      角速度控制之間來回切）。policy 指令超過 cmd_stale_s 沒更新 → 計時器自動煞停
    - sanity 中止在 ORBIT 期間：先送位置 setpoint 0.1 s（讓 PX4 從角速度控制回到位置控制、
      拉平），再照原本流程要求 AUTO.LAND（停止串流後 PX4 保持最後一個 setpoint，直到
      COM_OF_LOSS_T 後 failsafe；最後一個是位置 setpoint 才安全）
    - 繞圈安全範圍（→ AUTO.LAND）：高度 orbit_min_alt～orbit_max_alt、離圓周 ≤ orbit_radius_tol、
      傾斜 ≤ orbit_max_tilt_deg、水平速度 ≤ orbit_max_hspeed、|vz| ≤ orbit_max_vz、
      MAVROS 位姿／速度超過 pose_stale_s 沒更新、氣壓計串流（繼承）
    - policy 本身出問題（→ 煞停、懸停、正常降落）：相機影像超過 image_stale_s 沒更新、
      連續 max_overruns 步算超過 max_step_s、指令非有限值、CLIP 背景執行緒出錯

高度：PX4 目前 EKF2_HGT_REF 0 + EKF2_GPS_CTRL 5，EKF 高度就是氣壓計高度；程式端的氣壓計修正
    增益自動為 0（baro_altitude.py PX4HGT），接手時再強制為 0（manual_handoff.py）。
    policy 的高度觀測 = MAVROS local z − 地面基準 + 0.313（飛控離地）。

起點與座標對齊（場景座標由拍攝時的 ArUco tag 定義，和 PX4 的東北方向無關）：
    start_bearing_deg = 起點在箱子哪個方位（場景座標）。預設 277.6 = 從箱子中心朝拍攝時 tag
    所在位置的方向。地面上記下機頭 yaw ψg 與位置，算出 ψ_off = ψg − (θ + 180°)（ENU 與場景的
    yaw 差）與箱子中心（機頭正前方 2.5 m）。機頭方向是否真的對準箱子，程式無法驗證。
    v1 部署包（obs_frame world）：ψ_off 決定 policy 看到的姿態與速度，對不準就和畫面不一致。
    v2 部署包（obs_frame heading，2026-09-29）：policy 觀測與世界 yaw 無關，ψ_off 只用在紀錄；
    但箱子中心仍由機頭方向算（半徑安全範圍用它），而且接手時畫面要對著箱子，所以仍然要對準。
    起點在什麼時候記（start_anchor，2026-10-01 ANCHOR）：PREFLIGHT 記一次；飛手解鎖時再用「解鎖前
    2～4 秒」的位姿重記一次（預設 arming），箱子中心與地面基準（氣壓計高度的 0）跟著重記。原因：飛機停在地上時 GPS（EKF 跟著）
    30–60 秒就飄 0.6–1.4 m，PREFLIGHT 到解鎖之間就足以超過「離起點 0.8 m」（2026-10-01 實飛，
    知識庫 gps-height-drift-diagnosis 案例 6）。解鎖時機頭和 PREFLIGHT 差超過 anchor_max_dyaw_deg、
    或位置差超過 anchor_max_shift_m（飛機被轉動或搬動）→ 不重記、不起飛、拒絕接手。

用法：見同目錄 README.md「飛行程式」。
"""
import collections
import csv
import json
import math
import os
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import AttitudeTarget
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from takeoff_land_barometer.manual_handoff import ManualHandoffMixin
from takeoff_land_barometer.takeoff_land_baro_node import TakeoffLandBaroNode

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from orbit_geometry import (  # noqa: E402
    ORBIT_HEIGHT, ORBIT_RADIUS, FC_HEIGHT, TAG_BEARING_DEG, OrbitProgress, circle_center_enu,
    circular_mean, scene_state_from_enu, task_direction, tilt_deg, wrap, yaw_of,
    yaw_offset_from_yaw)

_TAG = "[ORBIT]"
# NEW (2026-10-01 SHADOWBAND)：接手高度帶自動預設（離地面基準，m）
# 2026-10-01 ASSIST：程式自己爬到帶中間後，影子模式改回和實飛相同（使用者選擇：影子也在 0.75 m，
# policy 看到的高度在訓練範圍內，影子紀錄才有參考價值）
SHADOW_HANDOFF_BAND = (0.55, 0.95)
ACTIVE_HANDOFF_BAND = (0.55, 0.95)
_DT = 0.05                      # s；訓練時的控制週期（sim_dt），policy 只在 20 Hz 下有定義
# 訓練相機（utils/gs_local.py，Gemini 2 出廠標定，640×360）
_TRAIN_CAM = dict(width=640, height=360, fx=344.704, fy=344.737, cx=319.146, cy=180.512)
_SENSOR_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=10,
                         durability=DurabilityPolicy.VOLATILE)
# NEW (2026-10-19 AUTOARM)：程式自己解鎖（見檔頭 ARMING）
_AA_MIN_STREAM_S = 4.5      # setpoint 至少送這麼久（同時收集起點樣本）才解鎖：起點與地面基準一律用解鎖前 2～4 s
                            # 重記（ANCHOR）；也涵蓋 takeoff_land 的 2 s 暖機（PX4 要先收到 setpoint 才能進 OFFBOARD）
_AA_MID_FRAC = 0.8         # 油門「在中間」= PX4 中間區（MAN_DEADZONE）的 80% 以內（留一點餘裕）
_AA_RC_STALE_S = 1.0        # /mavros/rc/in 超過這麼久沒更新 = 沒有遙控器資料
_AA_ARM_CONFIRM_S = 5.0     # PX4 接受解鎖後，等 /px4/state 顯示已解鎖的上限（狀態跟著約 1 Hz 的心跳）
_FLTMODE_NAMES = {-1: "unassigned", 0: "Manual", 1: "Altitude", 2: "Position", 3: "Mission", 4: "Hold",
                  5: "Return", 6: "Acro", 7: "Offboard", 8: "Stabilized", 9: "Position Slow", 10: "Takeoff",
                  11: "Land", 12: "Follow Me", 13: "Precision Land"}      # COM_FLTMODE1～6 的值


def _finite(*vals):
    return all(math.isfinite(float(v)) for v in vals)


def _px4_rc_norm(pwm, mn, trim, mx, rev):
    """遙控器 PWM → −1～+1，照 PX4 v1.17.0 rc_update.cpp 446 行：{min, trim, max} → {−1, 0, +1} 分段線性，
    範圍外夾住（math::interpolateNXY）；RCn_REV < 0 時反向。校正值不合理時回傳 None。"""
    mn, trim, mx, v = float(mn), float(trim), float(mx), float(pwm)
    if not mn < trim < mx:
        return None
    if v <= trim:
        y = -1.0 if v <= mn else -1.0 + (v - mn) / (trim - mn)
    else:
        y = 1.0 if v > mx else (v - trim) / (mx - trim)
    return -y if rev else y


def _px4_mode_slot(norm):
    """模式開關正規化值 → 第幾格（1～6），照 PX4 v1.17.0 rc_update.cpp 564–587 行（轉成整數時無條件捨去）。"""
    n = 6
    half = 1.0 / n
    smin, smax = -1.05, 1.05
    return min(n, int((((norm - smin) * n) + half) / (smax - smin) + half + 1.0))


class OrbitFlightNode(ManualHandoffMixin, TakeoffLandBaroNode):

    STATE_ORBIT = "ORBIT"
    STATE_SHADOW = "SHADOW"

    def __init__(self):
        super().__init__()          # TakeoffLandBaroNode：參數、setpoint 計時器、安全機制、氣壓計
        # 與 vfh_flight_baro_manual_node 相同：WAIT PILOT 之前什麼都不送
        self._stream_on = False
        # NEW (2026-10-01 SHADOWBAND)：接手高度帶預設 -1 = 依 policy_mode 自動選（下面讀完 policy_mode 後決定）
        self._ho_init(min_alt_default=-1.0, tag="[HANDOFF]")
        overrides = getattr(self, "_parameter_overrides", {}) or {}
        if "handoff_max_alt" not in overrides:
            # manual_handoff 的預設 4.0 m 遠超過訓練時的起始高度（上面那行 [HANDOFF] 說明印的是 4.0）
            self.set_parameters([Parameter("handoff_max_alt", value=-1.0)])
            self._ho_max_alt = -1.0

        p = self.declare_parameter
        p("bundle_dir",         os.path.join(_HERE, "bundle_v4"))   # 2026-10-30：預設 v4（v2 在 bundle/）
        p("policy_subprocess",  True)       # policy 在獨立子行程跑（policy_worker.py）；False = 同一行程（除錯用）
        p("instruction",        0)          # 0 = CLOCKWISE、1 = COUNTERCLOCKWISE（bundle meta task_names）
        p("policy_mode",        "shadow")   # shadow：只算不送；active：送給飛控
        p("start_bearing_deg",  round(TAG_BEARING_DEG, 1))
        p("T_hover",            0.65)       # 懸停油門（configs/drone/airframe.md）
        p("thrust_exponent",    1.3)        # 2026-10-30：v4 用 1.3 訓練（v1、v2 是 1.67）；部署包 meta 有記時要一致，不然 orbit_runtime.py 拒絕載入
        p("image_topic",        "/camera/color/image_raw")
        p("camera_info_topic",  "/camera/color/camera_info")
        p("require_camera_info", True)
        p("max_intrinsics_error", 0.03)     # fx/fy/cx/cy 與訓練值的相對差上限
        p("pose_topic",         "/mavros/local_position/pose")
        p("velocity_topic",     "/mavros/local_position/velocity_local")
        p("shadow_time_s",      15.0)
        p("orbit_turn_deg",     360.0)
        p("orbit_timeout_s",    90.0)
        p("stall_window_s",     10.0)
        p("stall_min_deg",      15.0)
        p("wrong_way_deg",      30.0)
        p("end_hover_s",        5.0)
        p("orbit_min_alt",      0.35)       # m，離地面基準（起落架離地）
        p("orbit_max_alt",      1.6)
        p("orbit_radius_tol",   1.2)        # m，離 2.5 m 圓周
        p("orbit_max_tilt_deg", 25.0)
        p("orbit_max_hspeed",   1.5)        # m/s
        p("orbit_max_vz",       0.8)        # m/s
        p("pose_stale_s",       0.5)        # PX4 COM_OF_LOSS_T 是 1.0 s
        p("image_stale_s",      0.5)
        p("cmd_stale_s",        0.3)
        p("max_step_s",         0.15)
        p("max_overruns",       3)
        p("handoff_max_yaw_err_deg", 15.0)  # 接手時機頭與地面起點方向的差
        p("handoff_max_offset_m",    0.8)   # 接手時離地面起點的水平距離
        p("handoff_max_tilt_deg",    10.0)
        p("min_pose_rate_hz",   10.0)
        p("min_image_rate_hz",  10.0)
        p("warmup_steps",       40)
        p("max_warmup_step_ms", 45.0)       # 暖機時一般步的中位數上限（Jetson 子行程實測 34 ms，控制週期 50 ms）
        p("log_dir",            os.path.join(_HERE, "logs"))
        p("save_image_every",   10)         # 每幾步存一張 256×144 影像（0 = 不存）
        # NEW (2026-10-01 ASSIST)：OFFBOARD 後程式自己把高度調到目標再接手（見檔頭 ASSIST）
        p("assist_handoff",     True)
        p("assist_target_alt",  -1.0)       # m，離地面基準；<= 0 = handoff 高度帶中間
        p("assist_speed",       0.3)        # m/s，在空中時目標高度的移動速度（從地上起飛：一次給，PX4 限速 0.5）
        p("assist_tol",         0.10)       # m，離目標多少以內算到達
        p("assist_settle_s",    1.0)        # 到達後要停穩多久才開始接手檢查
        p("assist_ground_alt",  0.20)       # m，低於這個高度視為在地上（起飛）
        p("assist_liftoff_s",   8.0)        # 起飛指令後這麼久還低於 assist_liftoff_alt → 起飛失敗、目標改回地面
        p("assist_liftoff_alt", 0.25)       # m
        p("assist_timeout_s",   30.0)       # 這麼久還沒到達 → 停在原地、印出原因
        p("assist_max_tilt_deg", 20.0)      # 爬升中超過 → AUTO.LAND
        p("assist_max_hspeed",  1.0)        # m/s
        p("assist_max_vz",      0.8)        # m/s
        p("assist_ceiling_margin", 0.3)     # m，高於 max(handoff 高度帶上限, 開始時的高度) 這麼多 → AUTO.LAND
        # NEW (2026-10-01 ANCHOR)：起點在什麼時候記（見檔頭）
        p("start_anchor",       "arming")   # arming：解鎖時用解鎖前 2～4 s 的位姿重記起點與地面基準；preflight：只用 PREFLIGHT 的
        p("anchor_max_dyaw_deg", 10.0)      # 解鎖時機頭和 PREFLIGHT 差超過 → 飛機被轉動過，拒絕
        p("anchor_max_shift_m", 3.0)        # 解鎖時位置和 PREFLIGHT 差超過 → 飛機被搬動過，拒絕（GPS 漂移約 1 m）
        # NEW (2026-10-19 AUTOARM)：程式自己解鎖（見檔頭 ARMING）
        p("auto_arm",           True)       # false = 舊做法：飛手解鎖、撥 OFFBOARD
        p("auto_arm_timeout_s", 600.0)      # s；開關一直不在 OFFBOARD（或其他條件不成立）這麼久 → 結束、不解鎖
        p("auto_arm_require_throttle_mid", False)  # true = 油門也要在中間才解鎖（使用者 2026-10-19 選不要求）

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self._bundle_dir   = str(g("bundle_dir"))
        if not os.path.isabs(self._bundle_dir):      # 例如 bundle_dir:=bundle_v1（相對於本檔所在目錄）
            self._bundle_dir = os.path.join(_HERE, self._bundle_dir)
        self._policy_subproc = bool(g("policy_subprocess"))
        self._instruction  = int(g("instruction"))
        self._policy_mode  = str(g("policy_mode")).strip().lower()
        # NEW (2026-10-01 SHADOWBAND)：接手高度帶 ≤ 0 = 自動。影子模式 0.90～1.35 m（使用者要求，飛手較好控高度）；
        # 實飛模式 0.55～0.95 m（訓練起點 0.39～0.99 m 之內，_orbit_params_problem 只對 active 檢查訓練範圍）
        auto_band = SHADOW_HANDOFF_BAND if self._policy_mode != "active" else ACTIVE_HANDOFF_BAND
        fixed = []
        if self._ho_min_alt <= 0.0:
            self._ho_min_alt = auto_band[0]
            fixed.append(Parameter("handoff_min_alt", value=auto_band[0]))
        if self._ho_max_alt <= 0.0:
            self._ho_max_alt = auto_band[1]
            fixed.append(Parameter("handoff_max_alt", value=auto_band[1]))
        if fixed:
            self.set_parameters(fixed)
        self._start_bearing = float(g("start_bearing_deg"))
        self._T_hover      = float(g("T_hover"))
        self._thrust_exp   = float(g("thrust_exponent"))
        self._image_topic  = str(g("image_topic"))
        self._cinfo_topic  = str(g("camera_info_topic"))
        self._require_cinfo = bool(g("require_camera_info"))
        self._max_intr_err = float(g("max_intrinsics_error"))
        self._shadow_time  = float(g("shadow_time_s"))
        self._turn_deg     = float(g("orbit_turn_deg"))
        self._orbit_timeout = float(g("orbit_timeout_s"))
        self._stall_win    = float(g("stall_window_s"))
        self._stall_min    = float(g("stall_min_deg"))
        self._wrong_way    = float(g("wrong_way_deg"))
        self._end_hover    = float(g("end_hover_s"))
        self._o_min_alt    = float(g("orbit_min_alt"))
        self._o_max_alt    = float(g("orbit_max_alt"))
        self._o_rad_tol    = float(g("orbit_radius_tol"))
        self._o_max_tilt   = float(g("orbit_max_tilt_deg"))
        self._o_max_hspeed = float(g("orbit_max_hspeed"))
        self._o_max_vz     = float(g("orbit_max_vz"))
        self._pose_stale   = float(g("pose_stale_s"))
        self._image_stale  = float(g("image_stale_s"))
        self._cmd_stale_s  = float(g("cmd_stale_s"))
        self._max_step     = float(g("max_step_s"))
        self._max_overruns = int(g("max_overruns"))
        self._ho_max_yaw   = float(g("handoff_max_yaw_err_deg"))
        self._ho_max_off   = float(g("handoff_max_offset_m"))
        self._ho_max_tilt  = float(g("handoff_max_tilt_deg"))
        self._min_pose_hz  = float(g("min_pose_rate_hz"))
        self._min_img_hz   = float(g("min_image_rate_hz"))
        self._warmup_steps = int(g("warmup_steps"))
        self._max_warm_ms  = float(g("max_warmup_step_ms"))
        self._log_dir      = str(g("log_dir"))
        self._img_every    = int(g("save_image_every"))
        # NEW (2026-10-01 ASSIST／ANCHOR)
        self._assist_on    = bool(g("assist_handoff"))
        a_alt = float(g("assist_target_alt"))
        if a_alt <= 0.0:
            a_alt = round(0.5 * (self._ho_min_alt + self._ho_max_alt), 3)
            self.set_parameters([Parameter("assist_target_alt", value=a_alt)])
        self._assist_alt   = a_alt
        self._assist_speed = float(g("assist_speed"))
        self._assist_tol   = float(g("assist_tol"))
        self._assist_settle = float(g("assist_settle_s"))
        self._assist_ground = float(g("assist_ground_alt"))
        self._assist_lo_s  = float(g("assist_liftoff_s"))
        self._assist_lo_alt = float(g("assist_liftoff_alt"))
        self._assist_timeout = float(g("assist_timeout_s"))
        self._assist_max_tilt = float(g("assist_max_tilt_deg"))
        self._assist_max_hs = float(g("assist_max_hspeed"))
        self._assist_max_vz = float(g("assist_max_vz"))
        self._assist_ceil  = float(g("assist_ceiling_margin"))
        self._start_anchor = str(g("start_anchor")).strip().lower()
        self._anchor_max_dyaw = float(g("anchor_max_dyaw_deg"))
        self._anchor_max_shift = float(g("anchor_max_shift_m"))
        # NEW (2026-10-19 AUTOARM)
        self._aa_on        = bool(g("auto_arm"))
        self._aa_timeout   = float(g("auto_arm_timeout_s"))
        self._aa_need_mid  = bool(g("auto_arm_require_throttle_mid"))

        # ── 感測器（MAVROS 直接訂閱：/px4/sensors 只有 10 Hz、只有 yaw）
        self._in_lock = threading.Lock()
        self._pose = None           # (t, (x, y, z), (qx, qy, qz, qw))
        self._twist = None          # (t, (vx, vy, vz))
        self._img_msg = None        # (t, Image)
        self._cinfo = None
        self._pose_times = collections.deque(maxlen=200)
        self._img_times = collections.deque(maxlen=200)
        # 位姿與相機各一個 callback group：大張影像的反序列化不會讓位姿排隊（MultiThreadedExecutor）
        cbg_pose, cbg_cam = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
        self.create_subscription(PoseStamped, str(g("pose_topic")), self._cb_pose, _SENSOR_QOS,
                                 callback_group=cbg_pose)
        self.create_subscription(TwistStamped, str(g("velocity_topic")), self._cb_twist, _SENSOR_QOS,
                                 callback_group=cbg_pose)
        self.create_subscription(Image, self._image_topic, self._cb_image, _SENSOR_QOS,
                                 callback_group=cbg_cam)
        self.create_subscription(CameraInfo, self._cinfo_topic, self._cb_cinfo, _SENSOR_QOS,
                                 callback_group=cbg_cam)

        # ── 輸出
        self._pub_att = self.create_publisher(AttitudeTarget, "/mavros/setpoint_raw/attitude", 10)
        self._pub_dbg = self.create_publisher(AttitudeTarget, "/orbit_policy/attitude_cmd", 10)
        self._pub_state = self.create_publisher(String, "/orbit_policy/state", 10)

        # ── ORBIT 期間的串流狀態（_att_lock 保護）
        self._att_lock = threading.Lock()
        self._orbit_active = False      # True：只送 AttitudeTarget，位置 setpoint 暫停
        self._att_last_pub = 0.0
        self._n_att = 0
        self._brake_reason = None
        self._pending_sanity = None     # 計時器煞停失敗時，交給任務執行緒要求 AUTO.LAND

        # ── 任務狀態
        self._policy = None
        self._dir = None
        self._task_name = None
        self._g_xy = None               # 地面起點（ENU）
        self._g_yaw = None
        self._yaw_off = None
        self._center = None
        self._progress = None
        self._orbit_result = None
        self._csv = None
        self._csv_f = None
        self._log_base = None
        self._images = []
        self._closed = False
        self._stats = collections.defaultdict(list)
        # NEW (2026-10-01 ANCHOR／ASSIST)
        self._pf_xy = None              # PREFLIGHT 記的起點（解鎖時重記之後留著對照）
        self._pf_yaw = None
        self._pf_ground_z = None
        self._anchor_buf = collections.deque(maxlen=400)   # 未解鎖時的位姿 (t, x, y, yaw, tilt)
        self._anchor_problem = None     # 解鎖時發現飛機被轉動／搬動 → 不起飛、拒絕接手
        self._anchor_info = None
        self._prev_armed_seen = False
        self._assist = dict(state="idle")
        self._assist_log = []           # 每次 ASSIST 的摘要（寫進 .json）
        self._ho_last_reason = None     # 最後一次拒絕接手的原因（測試與除錯用）
        # NEW (2026-10-19 AUTOARM)
        self._aa_cal = None             # PREFLIGHT 從 PX4 讀的遙控器設定（模式開關、油門）
        self._aa_modes = {}             # 模式開關第幾格 → COM_FLTMODE 的值
        self._aa_t0 = time.monotonic()  # 起點樣本從這時開始收（_auto_arm 設定，重記後重算）
        self._aa_armed = False          # 本程式已經解鎖過（整個程式只解鎖一次）
        self._aa_log = []               # 解鎖過程的事件 [時間, 說明]（寫進 .json）
        self._aa_thr_warn_t = 0.0
        self.create_timer(1.0, self._aa_throttle_watch)

        lg = self.get_logger()
        lg.info("=" * 62)
        lg.info(f"{_TAG} GRaD-Nav++ orbit policy, mode={self._policy_mode.upper()} "
                f"({'commands go to the flight controller' if self._policy_mode == 'active' else 'commands are only logged'})")
        lg.info(f"{_TAG} start bearing {self._start_bearing:.1f} deg (scene), radius {ORBIT_RADIUS} m. "
                f"HANDOFF BAND {self._ho_min_alt:.2f}-{self._ho_max_alt:.2f} m above the ground reference "
                "(this replaces the band printed by [HANDOFF] above)")
        if self._aa_on:
            lg.warn(f"{_TAG} AUTO-ARM: this program ARMS the drone itself (once), with no countdown, as soon as "
                    "the pre-flight checks pass and the RC mode switch is in OFFBOARD, then takes off. The [HANDOFF] "
                    "'MANUAL TAKE-OFF ... never arms' lines above do not apply. Take over: mode switch to POSITION "
                    "(this program then stops).")
        if self._assist_on:
            lg.info(f"{_TAG} ASSIST: in OFFBOARD (on the ground too) the program "
                    f"moves to {self._assist_alt:.2f} m itself (takes off from the ground), then checks the handoff."
                    + ("" if self._aa_on else " It never arms and never requests OFFBOARD."))
        lg.info(f"{_TAG} start point: {'re-taken at ARMING (pose 2-4 s before the arm; ground reference too)' if self._start_anchor == 'arming' else 'PREFLIGHT only'}")
        lg.info("=" * 62)

    # ── 感測器回呼 ────────────────────────────────────────────────────────
    def _cb_pose(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        now = time.monotonic()
        with self._in_lock:
            self._pose = (now, (p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
            self._pose_times.append(now)

    def _cb_twist(self, msg):
        v = msg.twist.linear
        with self._in_lock:
            self._twist = (time.monotonic(), (v.x, v.y, v.z))

    def _cb_image(self, msg):
        now = time.monotonic()
        with self._in_lock:
            self._img_msg = (now, msg)
            self._img_times.append(now)

    def _cb_cinfo(self, msg):
        self._cinfo = msg

    _rc_t = None                        # NEW (2026-10-19 AUTOARM)：最後一筆 /mavros/rc/in 的時間（monotonic）

    def _cb_rc_in(self, msg):
        """NEW (2026-10-19 AUTOARM)：記下收到的時間（遙控器資料新不新鮮），其餘照原本（kill switch 等）。"""
        self._rc_t = time.monotonic()
        super()._cb_rc_in(msg)

    @staticmethod
    def _rate(times, window_s=2.0):
        if len(times) < 2:
            return 0.0
        now = time.monotonic()
        ts = [t for t in times if now - t <= window_s]
        if len(ts) < 2:
            return 0.0
        return (len(ts) - 1) / max(1e-3, ts[-1] - ts[0])

    def _mav_pose(self):
        """(x, y, z, quat, age) 或 None。"""
        with self._in_lock:
            pz = self._pose
        if pz is None:
            return None
        t, pos, q = pz
        return pos[0], pos[1], pos[2], q, time.monotonic() - t

    def _mav_vel(self):
        with self._in_lock:
            tw = self._twist
        if tw is None:
            return None
        return tw[1], time.monotonic() - tw[0]

    def _decode_image(self, msg):
        """sensor_msgs/Image → (H, W, 3) uint8 RGB，或錯誤字串。"""
        enc = msg.encoding.lower()
        if enc not in ("rgb8", "bgr8"):
            return f"image encoding {msg.encoding!r} (need rgb8 or bgr8)"
        h, w, step = int(msg.height), int(msg.width), int(msg.step)
        if (w, h) != (_TRAIN_CAM["width"], _TRAIN_CAM["height"]):
            return f"image is {w}x{h} (need {_TRAIN_CAM['width']}x{_TRAIN_CAM['height']})"
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if buf.size < h * step or step < w * 3:
            return f"image buffer too small ({buf.size} bytes, step {step})"
        img = buf[:h * step].reshape(h, step)[:, :w * 3].reshape(h, w, 3)
        if enc == "bgr8":
            img = img[:, :, ::-1]
        return np.ascontiguousarray(img)

    # ── policy ──────────────────────────────────────────────────────────
    def _make_policy(self):
        """載入 policy。預設在獨立子行程（policy_worker.py：與 ROS 分開兩把 GIL，見該檔說明）。
        Jetson 第一次把 CLIP 搬上 GPU 偶爾配置失敗（NvMapMemAlloc error 12），重試一次。"""
        last = None
        for attempt in (1, 2):
            try:
                if self._policy_subproc:
                    from policy_worker import PolicyWorker     # 本行程不載入 torch
                    return PolicyWorker(self._bundle_dir, instruction=self._instruction,
                                        T_hover=self._T_hover, thrust_exponent=self._thrust_exp)
                import orbit_runtime                            # torch 只在這裡才載入
                return orbit_runtime.OrbitPolicy(
                    self._bundle_dir, instruction=self._instruction, T_hover=self._T_hover,
                    thrust_exponent=self._thrust_exp, async_vlm=True)
            except Exception as e:                  # noqa: BLE001
                last = e
                self.get_logger().warn(f"{_TAG} loading the policy failed (attempt {attempt}): {e!r}")
                if not self._policy_subproc:
                    try:
                        import gc
                        import torch
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                time.sleep(2.0)
        raise RuntimeError(f"policy could not be loaded: {last!r}")

    def _prepare_image(self, rgb):
        if self._policy_subproc:
            return rgb                  # 子行程自己在 GPU 上做 prepare_camera_image
        import orbit_runtime
        return orbit_runtime.prepare_camera_image(rgb, device=self._policy.device)

    def _inputs_problem(self):
        """policy 的輸入是否都在更新（只看延遲與有限值，不解碼影像）；None = 正常。"""
        mp, mv = self._mav_pose(), self._mav_vel()
        if mp is None or mv is None:
            return "no MAVROS pose/velocity yet"
        if mp[4] > self._pose_stale or mv[1] > self._pose_stale:
            return f"MAVROS pose/velocity stale ({max(mp[4], mv[1]):.2f} s)"
        if not _finite(mp[0], mp[1], mp[2], *mp[3], *mv[0]):
            return "MAVROS pose/velocity not finite"
        with self._in_lock:
            im = self._img_msg
        if im is None:
            return "no camera image yet"
        age = time.monotonic() - im[0]
        if age > self._image_stale:
            return f"camera image stale ({age:.2f} s)"
        return None

    def _policy_inputs(self):
        """(SceneState, image, info) 或錯誤字串。info 帶 ENU 位姿、各感測器的延遲。"""
        mp, mv = self._mav_pose(), self._mav_vel()
        if mp is None or mv is None:
            return "no MAVROS pose/velocity yet"
        x, y, z, q, p_age = mp
        vel, v_age = mv
        if p_age > self._pose_stale or v_age > self._pose_stale:
            return f"MAVROS pose/velocity stale ({max(p_age, v_age):.2f} s)"
        if not _finite(x, y, z, *q, *vel):
            return "MAVROS pose/velocity not finite"
        with self._in_lock:
            im = self._img_msg
        if im is None:
            return "no camera image yet"
        i_age = time.monotonic() - im[0]
        if i_age > self._image_stale:
            return f"camera image stale ({i_age:.2f} s)"
        rgb = self._decode_image(im[1])
        if isinstance(rgb, str):
            return rgb
        st = scene_state_from_enu((x, y, z), q, vel, self._ground_z, self._yaw_off, FC_HEIGHT)
        info = dict(x=x, y=y, z=z, q=q, vel=vel, yaw=yaw_of(q), p_age=p_age, v_age=v_age,
                    i_age=i_age, rgb=rgb)
        return st, self._prepare_image(rgb), info

    # ── 串流：ORBIT 期間只送 AttitudeTarget ─────────────────────────────
    def _halted(self):
        return (not self._stream_on or self._rc_override or self._link_lost
                or self._kill_latched or self._disarm_abort)

    def _publish_setpoint(self):
        """位置 setpoint 計時器（cmd_hz）。ORBIT 期間暫停，改當 policy 指令的看門狗。
        「檢查 _orbit_active → 送位置 setpoint」在 _att_lock 裡一次做完：否則任務執行緒可能在兩者之間
        切進 ORBIT、送出第一筆 AttitudeTarget，這裡再送一筆舊的位置 setpoint（2026-09-23 離線測試抓到）。"""
        with self._att_lock:
            if not self._orbit_active:
                super()._publish_setpoint()
                return
            if self._halted():
                return
            age = time.monotonic() - self._att_last_pub
            if age <= self._cmd_stale_s:
                return
        self._brake_to_hold(f"no policy command for {age:.2f} s (limit {self._cmd_stale_s:.2f} s)",
                            from_timer=True)

    def _publish_att(self, cmd):
        """送一筆 AttitudeTarget；ORBIT 已結束或任何中止旗標成立時不送，回傳 False。"""
        with self._att_lock:
            if not self._orbit_active or self._halted():
                return False
            self._pub_att.publish(self._att_msg(cmd))
            self._att_last_pub = time.monotonic()
            self._n_att += 1
        return True

    def _att_msg(self, cmd):
        m = AttitudeTarget()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "base_link"
        m.type_mask = AttitudeTarget.IGNORE_ATTITUDE      # 128：只用角速度＋推力
        m.orientation.w = 1.0
        m.body_rate.x, m.body_rate.y, m.body_rate.z = (float(v) for v in cmd.body_rate_flu)
        m.thrust = float(cmd.px4_thrust)
        return m

    def _current_pose(self):
        """(x, y, z, yaw)：MAVROS 位姿（新鮮時）或 /px4/sensors；都不可用時 None。"""
        mp = self._mav_pose()
        if mp is not None and mp[4] <= 0.5 and _finite(mp[0], mp[1], mp[2], *mp[3]):
            return mp[0], mp[1], mp[2], yaw_of(mp[3])
        x, y, z, yaw = self._ho_pose()
        if _finite(x, y, z, yaw):
            return x, y, z, yaw
        return None

    def _brake_to_hold(self, reason, from_timer=False):
        """ORBIT → 目前位置的位置 setpoint（PX4 位置控制立刻接手並拉平）。
        回傳 True：已切換（或本來就不在 ORBIT）。沒有可用位姿時改走 AUTO.LAND（回傳 False）；
        從計時器（executor 執行緒）呼叫時不能等 set_mode 服務（同一個 callback group 會卡住），
        改設 _pending_sanity，由任務執行緒的迴圈處理。"""
        with self._att_lock:
            if not self._orbit_active:
                return True
            pose = self._current_pose()
            if pose is not None:
                x, y, z, yaw = pose
                self._home_x, self._home_y, self._home_yaw = x, y, yaw
                self._set_sp(x, y, z, yaw)
                self._brake_z = z
            else:
                # 沒有位姿就不能送位置 setpoint（舊的 setpoint 是接手點，PX4 會飛回去）：全部停止
                self._stream_on = False
            self._orbit_active = False
            self._brake_reason = reason
        if pose is None:
            self.get_logger().error(f"{_TAG} cannot brake ({reason}): no finite pose -> AUTO.LAND")
            if from_timer:
                self._pending_sanity = f"{reason}; no finite pose to hold"
            else:
                TakeoffLandBaroNode._sanity_abort(self, f"{reason}; no finite pose to hold")
            return False
        super()._publish_setpoint()       # 第一筆位置 setpoint 立刻送出，不等計時器
        self.get_logger().warn(
            f"{_TAG} BRAKE: {reason} -> position hold at ({x:.2f},{y:.2f}) "
            f"alt {z - self._ground_z:.2f} m")
        return True

    def _sanity_abort(self, reason):
        """ORBIT 中先換回位置 setpoint 0.1 s 再中止（見檔頭）。"""
        if self._orbit_active and not self._halted():
            if self._brake_to_hold(f"sanity: {reason}"):
                time.sleep(0.1)
            else:
                return                          # _brake_to_hold 已經要求 AUTO.LAND
        super()._sanity_abort(reason)

    def _safe_shutdown(self):
        with self._att_lock:
            self._orbit_active = False
        self._orbit_close()
        super()._safe_shutdown()

    # ── 參數檢查 ────────────────────────────────────────────────────────
    def _orbit_params_problem(self):
        if self._policy_mode not in ("shadow", "active"):
            return f"policy_mode={self._policy_mode!r} (shadow or active)"
        if self._instruction not in (0, 1):
            return f"instruction={self._instruction} (0 = clockwise, 1 = counterclockwise)"
        # 訓練起點：飛控高度 1.0 ± 0.3 m → 離地面基準 0.39～0.99 m
        # NEW (2026-10-01 SHADOWBAND)：只有 active 要在訓練範圍內；影子模式 policy 只算不送，可以超出
        lo = ORBIT_HEIGHT - 0.3 - FC_HEIGHT
        hi = ORBIT_HEIGHT + 0.3 - FC_HEIGHT
        if self._policy_mode == "active" and not (lo <= self._ho_min_alt and self._ho_max_alt <= hi):
            return (f"handoff band {self._ho_min_alt:.2f}-{self._ho_max_alt:.2f} m is outside the "
                    f"trained start band {lo:.2f}-{hi:.2f} m above the ground reference")
        if not 0.0 < self._o_min_alt < self._ho_min_alt <= self._ho_max_alt < self._o_max_alt <= 3.0:
            return (f"orbit_min_alt={self._o_min_alt} / orbit_max_alt={self._o_max_alt} must bracket "
                    f"the handoff band (and max <= 3 m)")
        checks = (("orbit_radius_tol", self._o_rad_tol, 0.2, 2.0),
                  ("orbit_max_tilt_deg", self._o_max_tilt, 5.0, 45.0),
                  ("orbit_max_hspeed", self._o_max_hspeed, 0.3, 3.0),
                  ("orbit_max_vz", self._o_max_vz, 0.2, 2.0),
                  ("pose_stale_s", self._pose_stale, 0.05, 1.0),
                  ("image_stale_s", self._image_stale, 0.1, 2.0),
                  ("cmd_stale_s", self._cmd_stale_s, 0.1, 0.8),
                  ("max_step_s", self._max_step, 0.05, 0.5),
                  ("T_hover", self._T_hover, 0.3, 0.9),
                  ("thrust_exponent", self._thrust_exp, 1.0, 2.5),
                  ("orbit_turn_deg", self._turn_deg, 10.0, 720.0),
                  ("orbit_timeout_s", self._orbit_timeout, 5.0, 600.0),
                  ("shadow_time_s", self._shadow_time, 1.0, 300.0),
                  ("end_hover_s", self._end_hover, 0.0, 30.0),
                  ("handoff_max_yaw_err_deg", self._ho_max_yaw, 2.0, 45.0),
                  ("handoff_max_offset_m", self._ho_max_off, 0.1, 2.0),
                  ("handoff_max_tilt_deg", self._ho_max_tilt, 2.0, 20.0))
        for name, v, lo_, hi_ in checks:
            if not lo_ <= v <= hi_:
                return f"{name}={v} (need {lo_}-{hi_})"
        if not 0 <= self._start_bearing < 360:
            return f"start_bearing_deg={self._start_bearing} (need 0-360)"
        # NEW (2026-10-01 ASSIST／ANCHOR)
        if self._start_anchor not in ("arming", "preflight"):
            return f"start_anchor={self._start_anchor!r} (arming or preflight)"
        checks = (("assist_speed", self._assist_speed, 0.05, 0.5),
                  ("assist_tol", self._assist_tol, 0.03, 0.3),
                  ("assist_settle_s", self._assist_settle, 0.2, 5.0),
                  ("assist_ground_alt", self._assist_ground, 0.05, 0.5),
                  ("assist_liftoff_s", self._assist_lo_s, 2.0, 20.0),
                  ("assist_liftoff_alt", self._assist_lo_alt, 0.1, 0.5),
                  ("assist_timeout_s", self._assist_timeout, 5.0, 120.0),
                  ("assist_max_tilt_deg", self._assist_max_tilt, 5.0, 35.0),
                  ("assist_max_hspeed", self._assist_max_hs, 0.2, 3.0),
                  ("assist_max_vz", self._assist_max_vz, 0.2, 2.0),
                  ("assist_ceiling_margin", self._assist_ceil, 0.1, 1.0),
                  ("anchor_max_dyaw_deg", self._anchor_max_dyaw, 2.0, 45.0),
                  ("anchor_max_shift_m", self._anchor_max_shift, 0.5, 10.0))
        for name, v, lo_, hi_ in checks:
            if not lo_ <= v <= hi_:
                return f"{name}={v} (need {lo_}-{hi_})"
        if not self._ho_min_alt <= self._assist_alt <= self._ho_max_alt:
            return (f"assist_target_alt={self._assist_alt} must be inside the handoff band "
                    f"{self._ho_min_alt:.2f}-{self._ho_max_alt:.2f} m")
        if not self._assist_lo_alt < self._assist_alt:
            return f"assist_liftoff_alt={self._assist_lo_alt} must be below assist_target_alt={self._assist_alt}"
        if self._ho_max_alt + self._assist_ceil > self._o_max_alt:
            return (f"handoff_max_alt + assist_ceiling_margin = {self._ho_max_alt + self._assist_ceil:.2f} m "
                    f"is above orbit_max_alt={self._o_max_alt}")
        # NEW (2026-10-19 AUTOARM)
        if self._aa_on and not self._assist_on:
            return "auto_arm:=true needs assist_handoff:=true (after the arm the program takes off with ASSIST)"
        if self._aa_on and not 30.0 <= self._aa_timeout <= 3600.0:
            return f"auto_arm_timeout_s={self._aa_timeout} (need 30-3600)"
        return None

    # ── 接手條件（manual_handoff 的檢查之外再加的） ─────────────────────
    def _ho_problem(self, frozen):
        if self._armed and self._anchor_problem:     # NEW (2026-10-01 ANCHOR)：解鎖時發現被轉動／搬動
            return self._anchor_problem
        r = super()._ho_problem(frozen)
        if r is not None:
            return r
        mp = self._mav_pose()
        if mp is None or mp[4] > self._pose_stale:
            return "MAVROS pose stale"
        x, y, _, q, _ = mp
        dyaw = math.degrees(wrap(yaw_of(q) - self._g_yaw))
        if abs(dyaw) > self._ho_max_yaw:
            return (f"nose {dyaw:+.0f} deg off the start heading (limit +-{self._ho_max_yaw:.0f}) — "
                    "point it at the box")
        off = math.hypot(x - self._g_xy[0], y - self._g_xy[1])
        if off > self._ho_max_off:
            return (f"{off:.2f} m from the start point on the ground (limit {self._ho_max_off:.2f} m)")
        tl = tilt_deg(q)
        if not tl <= self._ho_max_tilt:
            return f"tilt {tl:.1f} deg > {self._ho_max_tilt:.0f} deg"
        return self._inputs_problem()

    def _ho_set_hold(self, x, y, z, yaw):
        self._set_sp(x, y, z, yaw)

    # ── 解鎖時重記起點（2026-10-01 ANCHOR） ─────────────────────────────
    def _anchor_sample(self):
        """未解鎖時每一圈記一筆位姿 (t, x, y, yaw, tilt, EKF z)，解鎖時用解鎖前 2～4 s 的平均重記起點與地面基準。
        EKF z 用氣壓計模組同一個來源（_baro_ekf_z，/px4/sensors），地面基準才一致。"""
        mp = self._mav_pose()
        if mp is None or mp[4] > self._pose_stale or not _finite(mp[0], mp[1], *mp[3]):
            return
        try:
            ze = float(self._baro_ekf_z())
        except Exception:
            ze = float("nan")
        self._anchor_buf.append((time.monotonic(), mp[0], mp[1], yaw_of(mp[3]), tilt_deg(mp[3]), ze))

    def _anchor_on_arming(self):
        """剛偵測到解鎖：用解鎖前的位姿重記起點、箱子中心與地面基準（飛機一定還在地上）。
        解鎖旗標來自 MAVROS /mavros/state（跟著心跳約 1 Hz），可能晚 1 s 才看到，解鎖後螺旋槳怠速會擾動
        氣壓計，所以取 [偵測時刻 − 4 s, − 2 s]。飛機被轉動或搬動過 → _anchor_problem（不起飛、拒絕接手）；
        樣本不夠或飛機沒靜止 → 沿用目前的起點與地面基準（PREFLIGHT 或上一次解鎖時記的）。"""
        if self._start_anchor != "arming" or self._pf_xy is None:
            return
        now = time.monotonic()
        win = [s for s in self._anchor_buf if now - 4.0 <= s[0] <= now - 2.0]
        self._anchor_buf.clear()
        lg = self.get_logger()
        info = dict(t=round(time.time(), 3), n=len(win), applied=False, problem=None)
        if len(win) < 10:
            info["problem"] = f"only {len(win)} pose samples before the arm"
            lg.warn(f"{_TAG} [ANCHOR] start point not re-taken ({info['problem']}) — keeping the current one")
            self._anchor_info = info
            self._write_meta()
            return
        xs = [s[1] for s in win]
        ys = [s[2] for s in win]
        yaws = [s[3] for s in win]
        ax, ay = float(np.mean(xs)), float(np.mean(ys))
        ayaw = circular_mean(yaws)
        spread_xy = float(max(np.ptp(xs), np.ptp(ys)))
        spread_yaw = max(abs(math.degrees(wrap(a - ayaw))) for a in yaws)
        tilt = max(s[4] for s in win)
        shift = math.hypot(ax - self._pf_xy[0], ay - self._pf_xy[1])
        dyaw = math.degrees(wrap(ayaw - self._pf_yaw))
        info.update(xy=[round(ax, 3), round(ay, 3)], yaw_deg=round(math.degrees(ayaw), 2),
                    shift_m=round(shift, 3), dyaw_deg=round(dyaw, 2), spread_xy=round(spread_xy, 3),
                    spread_yaw_deg=round(spread_yaw, 2), tilt_deg=round(tilt, 1))
        if spread_xy > 0.3 or spread_yaw > 3.0 or tilt > 15.0:
            info["problem"] = (f"the drone was not still before the arm (xy spread {spread_xy:.2f} m, "
                               f"heading spread {spread_yaw:.1f} deg, tilt {tilt:.0f} deg)")
            lg.warn(f"{_TAG} [ANCHOR] start point not re-taken: {info['problem']} — keeping the current one")
        elif abs(dyaw) > self._anchor_max_dyaw:
            info["problem"] = (f"the drone was rotated {dyaw:+.0f} deg after PREFLIGHT (limit "
                               f"+-{self._anchor_max_dyaw:.0f}) — disarm and restart the program with the "
                               "nose at the box")
            self._anchor_problem = info["problem"]
            lg.error(f"{_TAG} [ANCHOR] {info['problem']}")
        elif shift > self._anchor_max_shift:
            info["problem"] = (f"the drone is {shift:.1f} m from the PREFLIGHT start point (limit "
                               f"{self._anchor_max_shift:.1f} m) — it was moved; disarm and restart on the "
                               "start point")
            self._anchor_problem = info["problem"]
            lg.error(f"{_TAG} [ANCHOR] {info['problem']}")
        else:
            self._anchor_problem = None
            self._g_xy, self._g_yaw = (ax, ay), ayaw
            self._yaw_off = yaw_offset_from_yaw(ayaw, self._start_bearing)
            self._center = circle_center_enu(ax, ay, ayaw, ORBIT_RADIUS)
            info["applied"] = True
            info["center_enu"] = [round(v, 3) for v in self._center]
            self._phase_note(
                f"[ANCHOR] start point re-taken at the arm: ({ax:.2f},{ay:.2f}) ENU, nose "
                f"{math.degrees(ayaw):.1f} deg = {shift:.2f} m / {dyaw:+.1f} deg from the PREFLIGHT one "
                f"(GPS drift on the ground); box centre ({self._center[0]:.2f},{self._center[1]:.2f})")
            # 地面基準也重記：飛機在地上，所以解鎖前的 EKF z 就是「離地 0」。消掉 PREFLIGHT 到解鎖之間的
            # 氣壓計漂移（2026-10-01 實飛解鎖前 −0.02～+0.18 m）。否則漂得多時，程式會以為飛機已經在空中
            # （例如地上讀 0.6 m → 只往上 0.15 m 就當作到了 0.75 m）。
            zs = [s[5] for s in win if math.isfinite(s[5])]
            if len(zs) >= 10:
                z_new = float(np.mean(zs))
                dz = z_new - float(self._ground_z)
                info["ground_dz_m"] = round(dz, 3)
                if abs(dz) <= 2.0 and self._baro.set_ground(self._baro.h_ground, z_new):
                    self._ground_z = z_new
                    info["ground_z"] = round(z_new, 4)
                    self._phase_note(f"[ANCHOR] ground reference re-taken at the arm: {dz:+.2f} m vs PREFLIGHT "
                                     "(barometer drift on the ground)")
                else:
                    lg.warn(f"{_TAG} [ANCHOR] ground reference NOT re-taken ({dz:+.2f} m vs PREFLIGHT, limit "
                            "2.0 m) — keeping the PREFLIGHT one")
        self._anchor_info = info
        self._write_meta()

    # ── 半自動接手（2026-10-01 ASSIST） ─────────────────────────────────
    def _assist_problem(self):
        """爬升／下降中的安全檢查；None = 正常，否則原因（→ AUTO.LAND）。"""
        mp, mv = self._mav_pose(), self._mav_vel()
        if mp is None or mv is None:
            return "MAVROS pose/velocity missing"
        x, y, z, q, p_age = mp
        vel, v_age = mv
        if p_age > self._pose_stale or v_age > self._pose_stale:
            return f"MAVROS pose/velocity stale ({max(p_age, v_age):.2f} s, limit {self._pose_stale:.2f} s)"
        if not _finite(x, y, z, *q, *vel):
            return "MAVROS pose/velocity not finite"
        tl = tilt_deg(q)
        if not tl <= self._assist_max_tilt:
            return f"tilt {tl:.1f} deg > {self._assist_max_tilt:.0f} deg"
        hs = math.hypot(vel[0], vel[1])
        if hs > self._assist_max_hs:
            return f"horizontal speed {hs:.2f} m/s > {self._assist_max_hs:.1f} m/s"
        if abs(vel[2]) > self._assist_max_vz:
            return f"vertical speed {vel[2]:+.2f} m/s (limit +-{self._assist_max_vz:.1f})"
        # 上限：handoff 帶上限與開始時的高度取較高者 + margin。飛手在帶上方撥 OFFBOARD（2026-10-01 實飛曾在 2.0 m 撥）
        # 是正常情況，程式往下移；只有程式自己把飛機帶到更高（衝過頭、估計錯）才中止
        start_alt = float(self._assist.get("start_alt", 0.0))
        if not math.isfinite(start_alt):
            start_alt = 0.0
        ceil = max(self._ho_max_alt, start_alt) + self._assist_ceil
        alt = z - self._ground_z
        if alt > ceil:
            return f"altitude {alt:.2f} m above {ceil:.2f} m"
        return self._baro_health_problem()

    def _assist_slow_enough(self):
        """飛手撥 OFFBOARD 時飛機還在移動：先讓 PX4 在凍結點煞停，慢下來才開始調高度
        （否則 _assist_problem 的速度檢查會直接 AUTO.LAND）。"""
        mv = self._mav_vel()
        if mv is None or mv[1] > self._pose_stale or not _finite(*mv[0]):
            return False
        vx, vy, vz = mv[0]
        return math.hypot(vx, vy) <= self._ho_max_speed and abs(vz) <= 0.5

    def _assist_start(self, frozen, alt):
        fx, fy, fz, fyaw = frozen
        target_z = self._ground_z + self._assist_alt
        from_ground = alt < self._assist_ground
        # 地上：一次給目標（同舊 takeoff_land；PX4 的起飛處理與 MPC_Z_VEL_MAX_UP 限速）；空中：從目前高度慢慢移動
        z_sp = target_z if from_ground else fz
        self._assist = dict(state="move", t0=time.time(), from_ground=from_ground, z_sp=z_sp,
                            target_z=target_z, start_alt=alt, max_alt=alt, t_reach=None)
        self._ho_phase = "ASSIST"
        self._ho_set_hold(fx, fy, z_sp, fyaw)
        if from_ground:
            self._phase_note(f"[ASSIST] TAKING OFF to {self._assist_alt:.2f} m above the ground reference "
                             "(POSITION / Land / sticks take over at any time)", warn=True)
        else:
            self._phase_note(f"[ASSIST] moving from {alt:.2f} m to {self._assist_alt:.2f} m at "
                             f"{self._assist_speed:.1f} m/s (POSITION / Land / sticks take over)", warn=True)

    def _assist_record(self, result, why=""):
        a = self._assist
        rec = dict(result=result, why=why, from_ground=a.get("from_ground"),
                   start_alt=round(float(a.get("start_alt", float("nan"))), 3),
                   max_alt=round(float(a.get("max_alt", float("nan"))), 3),
                   target_alt=self._assist_alt, seconds=round(time.time() - a.get("t0", time.time()), 2))
        self._assist_log.append(rec)
        self._write_meta()
        return rec

    def _assist_fail(self, why, hold=None):
        """停止 ASSIST、停在 hold（預設目前位置），印出原因；之後的接手檢查回報這個原因。"""
        if hold is None:
            p = self._ho_pose()
            if all(math.isfinite(v) for v in p):
                hold = p
        if hold is not None:
            self._ho_set_hold(*hold)
        self._assist_record("failed", why)
        self._assist.update(state="failed", why=f"assist stopped: {why}")
        self._ho_phase = "HOLD"
        self.get_logger().error(f"{_TAG} [ASSIST] {why}. Holding; switch to POSITION to fly by hand.")
        return None

    def _assist_step(self, frozen, armed, dt):
        """ASSIST 的一圈。回傳 None（繼續／失敗後停住）、"ABORT"（已要求 AUTO.LAND）、
        或到達後的新凍結點 (x, y, 目標 z, yaw)。"""
        a = self._assist
        fx, fy, _, fyaw = frozen
        now = time.time()
        if not armed:
            return self._assist_fail("the drone was disarmed")
        prob = self._assist_problem()
        if prob is not None:
            self._assist_record("aborted", prob)
            self._sanity_abort(f"ASSIST: {prob}")
            return "ABORT"
        alt = self._ho_alt()
        if math.isfinite(alt):
            a["max_alt"] = max(a["max_alt"], alt)
        el = now - a["t0"]
        if a["from_ground"] and el > self._assist_lo_s and not alt >= self._assist_lo_alt:
            # 沒離地（沒裝槳、電量不足……）：目標改回地面，PX4 沒起飛會自動上鎖（COM_DISARM_PRFLT），不再重試
            p = self._ho_pose()
            zg = min(p[2], self._ground_z) if math.isfinite(p[2]) else self._ground_z
            return self._assist_fail(f"no lift-off {el:.0f} s after the take-off command (alt {alt:.2f} m) — "
                                     "propellers? battery?", hold=(fx, fy, zg, fyaw))
        if el > self._assist_timeout:
            return self._assist_fail(f"did not reach {self._assist_alt:.2f} m within {self._assist_timeout:.0f} s "
                                     f"(alt {alt:.2f} m)")
        if not a["from_ground"]:
            step = self._assist_speed * dt
            a["z_sp"] += max(-step, min(step, a["target_z"] - a["z_sp"]))
            self._ho_set_hold(fx, fy, a["z_sp"], fyaw)
        try:
            vz = abs(float(self._baro_ekf_vz()))
        except Exception:
            vz = float("nan")
        at_target = (abs(a["z_sp"] - a["target_z"]) < 1e-6 and abs(alt - self._assist_alt) <= self._assist_tol
                     and vz <= 0.15)
        if not at_target:
            a["t_reach"] = None
            return None
        a["t_reach"] = a["t_reach"] or now
        if now - a["t_reach"] < self._assist_settle:
            return None
        a["state"] = "done"
        self._ho_phase = "HOLD"
        rec = self._assist_record("reached")
        self._phase_note(f"[ASSIST] at {alt:.2f} m after {rec['seconds']:.1f} s (highest {rec['max_alt']:.2f} m) "
                         f"— checking the handoff for {self._ho_settle:.1f} s")
        return (fx, fy, a["target_z"], fyaw)

    def _ho_wait_for_pilot(self):
        """manual_handoff.ManualHandoffMixin._ho_wait_for_pilot 的本檔版本（2026-10-01 ANCHOR／ASSIST）。
        FOLLOW／HOLD／接手條件與原本相同，另外：(1) 未解鎖時記位姿，解鎖時重記起點（_anchor_on_arming）；
        (2) HOLD 時高度離 assist_target_alt 超過 assist_tol → 程式自己移過去（ASSIST），到達停穩後才檢查。
        共用的 manual_handoff.py 沒改（避障程式也在用）。回傳凍結點 (x, y, z, yaw) 或 None（_ho_phase 說明：
        KILL／TIMEOUT／NO POSE／ABORT（ASSIST 中超出安全範圍，已要求 AUTO.LAND））。"""
        tag = self._ho_tag
        lg = self.get_logger()
        dt = max(0.02, 1.0 / max(1, int(self._cmd_hz)))

        # 串流只從有限值的位姿開始（同原本）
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
                lg.error(f"{tag} the position estimate is not finite — nothing streamed, exiting")
                return None
            time.sleep(0.1)
            hold = self._ho_pose()
        self._ho_set_hold(*hold)
        self._stream_on = True
        self._ho_phase = "FOLLOW"
        if not self._aa_armed:          # AUTOARM：_auto_arm() 已經在送了
            lg.info(f"{tag} streaming the drone's own pose — PX4 accepts OFFBOARD from now on")

        frozen = None
        t_ok = None
        last_msg = 0.0
        last_reason = None
        follow_s = 0.0
        t_prev = time.time()
        self._prev_armed_seen = bool(self._armed)
        while rclpy.ok():
            now = time.time()
            step, t_prev = now - t_prev, now
            if getattr(self, "_kill_latched", False):
                self._ho_phase = "KILL"
                return None
            armed = bool(self._armed)
            # NEW (2026-10-19 AUTOARM)：本程式解鎖過 → (1) 上鎖了（PX4 沒起飛自己上鎖、飛手降落上鎖）就結束，
            # 不會再解鎖；(2) PX4 離開 OFFBOARD（撥 POSITION／Land、動搖桿）= 飛手接手，立刻停止送 setpoint、
            # 結束（使用者選擇，接手後不再交回程式）。模式是空字串 = FCU 連線中斷，這一圈先不判斷
            if self._aa_armed:
                if self._mode == "":
                    time.sleep(dt)
                    continue
                if not armed or self._mode != "OFFBOARD":
                    if self._assist.get("state") == "move":
                        self._assist_record("interrupted", "disarmed" if not armed else
                                            f"left OFFBOARD ({self._mode})")
                    if not armed:
                        self._ho_phase = "DISARMED"
                        lg.warn(f"{tag} the drone is DISARMED after this program armed it (it arms only once) "
                                "— exiting")
                    else:
                        self._rc_override = True        # 計時器立刻停送 setpoint
                        self._ho_phase = "TAKEOVER"
                        lg.warn(f"{tag} PX4 left OFFBOARD ({self._mode}) before the handoff — the pilot has the "
                                "drone; this program stops now")
                    return None
            if not armed:
                self._anchor_sample()
            elif not self._prev_armed_seen:
                self._anchor_on_arming()
            self._prev_armed_seen = armed
            pose = self._ho_pose()
            finite = all(math.isfinite(v) for v in pose)
            if self._mode != "OFFBOARD":
                if frozen is not None:
                    lg.warn(f"{tag} PX4 left OFFBOARD ({self._mode or '?'}) before the handoff was accepted "
                            "— following the drone again")
                    if self._assist.get("state") == "move":
                        self._assist_record("interrupted", f"left OFFBOARD ({self._mode or '?'})")
                    frozen, t_ok, last_reason = None, None, None
                    self._assist = dict(state="idle")
                self._ho_phase = "FOLLOW"
                if finite:
                    hold = pose
                    self._ho_set_hold(*hold)
                follow_s += step
                if follow_s > self._ho_timeout:
                    self._ho_phase = "TIMEOUT"
                    lg.error(f"{tag} no handoff within {self._ho_timeout:.0f} s — exiting (this program "
                             "never flew the drone)")
                    return None
                if now - last_msg >= 5.0:
                    last_msg = now
                    how = (f"arm, then switch to OFFBOARD (on the ground is fine: the program flies to "
                           f"{self._assist_alt:.2f} m)" if self._assist_on else
                           f"switch to OFFBOARD at {self._ho_min_alt:.1f}-{self._ho_max_alt:.1f} m")
                    lg.info(f"{tag} waiting for the pilot: {'ARMED' if armed else 'disarmed'}, mode "
                            f"{self._mode or '?'}, alt {self._ho_alt():.2f} m — {how}, sticks centred "
                            f"({self._ho_timeout - follow_s:.0f} s left)")
                time.sleep(dt)
                continue

            if frozen is None:
                frozen = pose if finite else hold
                self._ho_set_hold(*frozen)
                self._ho_phase = "HOLD"
                t_ok, last_reason = None, None
                self._assist = dict(state="idle")
                lg.warn(f"{tag} PX4 is in OFFBOARD -> holding ({frozen[0]:.2f},{frozen[1]:.2f}) at "
                        f"{self._ho_alt():.2f} m. Sticks centred, do not touch them.")
            if (self._assist_on and self._assist["state"] == "idle" and armed and finite
                    and not self._anchor_problem and self._assist_slow_enough()):
                alt = self._ho_alt()
                if math.isfinite(alt) and abs(alt - self._assist_alt) > self._assist_tol:
                    self._assist_start(frozen, alt)
            if self._assist["state"] == "move":
                res = self._assist_step(frozen, armed, dt)
                if res == "ABORT":
                    self._ho_phase = "ABORT"
                    return None
                if res is not None:
                    frozen = res
                    self._ho_set_hold(*frozen)
                    t_ok, last_reason = None, None
                time.sleep(dt)
                continue

            if self._assist["state"] == "failed":       # 失敗後這次 OFFBOARD 不接手：撥回 POSITION 重來
                reason = self._assist["why"]
            else:
                reason = self._ho_problem(frozen) if finite else "position estimate not finite"
            if reason is None:
                t_ok = t_ok or now
                if now - t_ok >= self._ho_settle:
                    self._ho_phase = "ACCEPTED"
                    self._ho_entry = frozen
                    lg.warn(f"{tag} HANDOFF ACCEPTED at ({frozen[0]:.2f},{frozen[1]:.2f}) alt "
                            f"{self._ho_alt():.2f} m, yaw {math.degrees(frozen[3]):.0f} deg ENU — the program "
                            "flies from here. Switch to POSITION to take over.")
                    return frozen
            else:
                t_ok = None
                self._ho_last_reason = reason
                if reason != last_reason or now - last_msg >= 3.0:
                    last_msg, last_reason = now, reason
                    lg.warn(f"{tag} NOT taking over: {reason}. Holding; switch back to POSITION to fly by hand.")
            time.sleep(dt)
        return None

    # ── 程式自己解鎖（2026-10-19 AUTOARM） ─────────────────────────────
    def _aa_note(self, text, warn=False):
        """解鎖過程的訊息：印出，並記進 .json 的 auto_arm.events。"""
        self._aa_log.append([round(time.time(), 3), text])
        self._phase_note(f"[AUTOARM] {text}", warn=warn)

    def _aa_px4_params(self, names, timeout=5.0):
        """一次讀多個 PX4 參數（MAVROS 的參數鏡像 /mavros/param/get_parameters）→ {名稱: float}。
        讀不到的不放進結果；整數與浮點數參數都轉成 float。"""
        from rcl_interfaces.msg import ParameterType
        from rcl_interfaces.srv import GetParameters
        out = {}
        cli = self.create_client(GetParameters, "/mavros/param/get_parameters")
        try:
            if not cli.wait_for_service(timeout_sec=timeout):
                return out
            req = GetParameters.Request()
            req.names = list(names)
            res = self._call_srv(cli, req, timeout=timeout)
            if res is None:
                return out
            for n, v in zip(names, res.values):
                if v.type == ParameterType.PARAMETER_INTEGER:
                    out[n] = float(v.integer_value)
                elif v.type == ParameterType.PARAMETER_DOUBLE:
                    out[n] = float(v.double_value)
        finally:
            try:
                self.destroy_client(cli)
            except Exception:
                pass
        return out

    def _aa_check_rc_config(self):
        """PREFLIGHT（auto_arm）：從 PX4 讀遙控器設定並確認
        (1) RC_MAP_FLTMODE = rc_mode_channel（程式讀的頻道就是 PX4 的模式開關）；
        (2) 模式開關的 OFFBOARD 位置（rc_offboard_pwm）照 PX4 的算法落在 Offboard 那一格（COM_FLTMODE）；
        (3) 有一格是 Position（飛手撥開關接手的地方）。
        另外算出油門中點，以及 POSITION 模式「不升不降」的油門範圍（rc_update.cpp 170–187 行：油門 TRIM 等於
        MIN 時 PX4 改用 (MIN+MAX)/2；Sticks.hpp 70 行：中間 ±MAN_DEADZONE 上升速度為 0）。
        回傳 None = 可以，否則原因（→ 拒絕起飛）。"""
        ch_m = int(self._rc_mode_ch)
        base = ["RC_MAP_FLTMODE", "RC_MAP_THROTTLE", "MAN_DEADZONE"] + [f"COM_FLTMODE{i}" for i in range(1, 7)]
        p = self._aa_px4_params(base)
        missing = [n for n in base if n not in p]
        if missing:
            time.sleep(2.0)
            p.update(self._aa_px4_params(missing))
            missing = [n for n in base if n not in p]
        if missing:
            return f"cannot read the PX4 parameters {missing} through MAVROS"
        if int(p["RC_MAP_FLTMODE"]) != ch_m:
            return (f"RC_MAP_FLTMODE={int(p['RC_MAP_FLTMODE'])} on PX4 but rc_mode_channel={ch_m} here: the "
                    "program would read the wrong channel as the mode switch")
        ch_t = int(p["RC_MAP_THROTTLE"])
        if ch_t <= 0:
            return "RC_MAP_THROTTLE is not set on PX4"
        cal = [f"RC{c}_{k}" for c in (ch_m, ch_t) for k in ("MIN", "TRIM", "MAX", "REV")]
        q = self._aa_px4_params(cal)
        missing = [n for n in cal if n not in q]
        if missing:
            return f"cannot read the PX4 parameters {missing} through MAVROS"
        m_min, m_trim, m_max = (q[f"RC{ch_m}_{k}"] for k in ("MIN", "TRIM", "MAX"))
        m_rev = q[f"RC{ch_m}_REV"] < 0.0
        if _px4_rc_norm(m_trim, m_min, m_trim, m_max, m_rev) is None:
            return f"RC{ch_m} calibration MIN {m_min:.0f} / TRIM {m_trim:.0f} / MAX {m_max:.0f} is not usable"
        modes = {i: int(p[f"COM_FLTMODE{i}"]) for i in range(1, 7)}

        def slot_of(pwm):
            return _px4_mode_slot(_px4_rc_norm(pwm, m_min, m_trim, m_max, m_rev))

        s_off = slot_of(self._rc_offb_pwm)
        if modes.get(s_off) != 7:
            return (f"the mode switch OFFBOARD position ({self._rc_offb_pwm} us) is slot {s_off} on PX4 = "
                    f"{_FLTMODE_NAMES.get(modes.get(s_off), modes.get(s_off))} (COM_FLTMODE{s_off}), not Offboard")
        if 2 not in modes.values():
            return "no mode-switch slot is Position (COM_FLTMODE1-6): the pilot could not take over with the switch"
        spans = []
        for v in range(800, 2201):
            s = slot_of(v)
            if spans and spans[-1][0] == s:
                spans[-1][2] = v
            else:
                spans.append([s, v, v])
        txt = ", ".join(f"{a}-{b} us = slot {s} {_FLTMODE_NAMES.get(modes[s], modes[s])}"
                        for s, a, b in spans if modes.get(s, -1) != -1)
        t_min, t_trim, t_max = (int(q[f"RC{ch_t}_{k}"]) for k in ("MIN", "TRIM", "MAX"))
        t_rev = q[f"RC{ch_t}_REV"] < 0.0
        if (not t_rev and t_trim == t_min) or (t_rev and t_trim == t_max):
            t_trim = (t_min + t_max) // 2
        if _px4_rc_norm(t_trim, t_min, t_trim, t_max, t_rev) is None:
            return f"RC{ch_t} (throttle) calibration MIN {t_min} / TRIM {t_trim} / MAX {t_max} is not usable"
        dz = float(p["MAN_DEADZONE"])
        if not 0.0 <= dz < 0.5:
            return f"MAN_DEADZONE={dz} looks wrong (need 0-0.5)"
        hold = [v for v in range(800, 2201) if abs(_px4_rc_norm(v, t_min, t_trim, t_max, t_rev)) <= dz]
        self._aa_modes = modes
        self._aa_cal = dict(mode_ch=ch_m, m_min=m_min, m_trim=m_trim, m_max=m_max, m_rev=m_rev,
                            slot_modes={str(k): v for k, v in modes.items()}, offboard_slot=s_off,
                            offboard_pwm=self._rc_offb_pwm, offboard_tol=self._rc_offb_tol,
                            thr_ch=ch_t, t_min=t_min, t_trim=t_trim, t_max=t_max, t_rev=t_rev, deadzone=dz,
                            hold_pwm=[hold[0], hold[-1]] if hold else [t_trim, t_trim])
        self._phase_note(
            f"[AUTOARM] RC settings on PX4 — mode switch ch{ch_m}: {txt}; the OFFBOARD position "
            f"{self._rc_offb_pwm} us is slot {s_off} (Offboard). Throttle ch{ch_t}: middle {t_trim} us, POSITION "
            f"holds altitude within {self._aa_cal['hold_pwm'][0]}-{self._aa_cal['hold_pwm'][1]} us "
            f"(MAN_DEADZONE {dz:.2f})")
        rc = self._aa_rc()
        if rc is not None:
            self._phase_note(f"[AUTOARM] RC now: {self._aa_rc_text(rc)}")
        return None

    def _aa_rc(self):
        """目前的遙控器狀態（PREFLIGHT 讀過 PX4 設定之後才有）：dict，或 None（還沒有資料）。
        offboard = 資料新鮮、在 rc_offboard_pwm ± rc_offboard_tol 內、而且 PX4 算出的那一格是 Offboard。"""
        c = self._aa_cal
        ch = self._rc_channels
        if c is None or not ch or self._rc_t is None:
            return None
        im, it = c["mode_ch"] - 1, c["thr_ch"] - 1
        if not (0 <= im < len(ch) and 0 <= it < len(ch)):
            return None
        mp, tp = int(ch[im]), int(ch[it])
        slot = _px4_mode_slot(_px4_rc_norm(mp, c["m_min"], c["m_trim"], c["m_max"], c["m_rev"]))
        mode = self._aa_modes.get(slot, -1)
        thr = _px4_rc_norm(tp, c["t_min"], c["t_trim"], c["t_max"], c["t_rev"])
        age = time.monotonic() - self._rc_t
        fresh = age <= _AA_RC_STALE_S
        in_band = abs(mp - self._rc_offb_pwm) <= self._rc_offb_tol
        return dict(age=age, fresh=fresh, mode_pwm=mp, slot=slot, mode=mode,
                    offboard=fresh and in_band and mode == 7, thr_pwm=tp, thr=thr,
                    thr_mid=abs(thr) <= _AA_MID_FRAC * c["deadzone"], thr_hold=abs(thr) <= c["deadzone"])

    def _aa_thr_text(self, rc):
        c = self._aa_cal
        if rc["thr_hold"]:
            return f"throttle ch{c['thr_ch']}={rc['thr_pwm']} us ({rc['thr']:+.2f}) in the middle: POSITION would hover"
        return (f"throttle ch{c['thr_ch']}={rc['thr_pwm']} us ({rc['thr']:+.2f}) NOT in the middle "
                f"({c['hold_pwm'][0]}-{c['hold_pwm'][1]} us): POSITION would "
                f"{'CLIMB' if rc['thr'] > 0 else 'DESCEND'}")

    def _aa_rc_text(self, rc):
        c = self._aa_cal
        s = (f"mode switch ch{c['mode_ch']}={rc['mode_pwm']} us = {_FLTMODE_NAMES.get(rc['mode'], rc['mode'])}; "
             f"{self._aa_thr_text(rc)}; kill {'ENGAGED' if self._kill_now else 'released'}")
        return s if rc["fresh"] else s + f"; RC data {rc['age']:.1f} s old"

    def _aa_throttle_watch(self):
        """計時器 1 Hz：本程式解鎖後、還在 OFFBOARD 控制時，油門不在 PX4 的中間區就提醒（切 POSITION 會升或降）。"""
        if not self._aa_on or not self._aa_armed or self._aa_cal is None or self._closed:
            return
        if not self._armed or self._mode != "OFFBOARD" or self._halted():
            return
        rc = self._aa_rc()
        if rc is None or rc["thr_hold"]:
            return
        now = time.monotonic()
        if now - self._aa_thr_warn_t >= 5.0:
            self._aa_thr_warn_t = now
            self.get_logger().warn(f"{_TAG} [AUTOARM] {self._aa_thr_text(rc)}. Moving a stick now = takeover "
                                   "(PX4 switches to POSITION and this program stops)")

    def _aa_wait_reason(self, rc, streamed_s):
        """還不能解鎖的原因；None = 可以解鎖。"""
        if not self._connected:
            return "FCU not connected"
        if rc is None:
            return "no RC data on /mavros/rc/in"
        if not rc["fresh"]:
            return f"RC data {rc['age']:.1f} s old (transmitter off?)"
        if self._kill_pwm is None or self._kill_now:
            return "kill switch engaged"
        if not rc["offboard"]:
            return (f"mode switch not in OFFBOARD (ch{self._aa_cal['mode_ch']}={rc['mode_pwm']} us = "
                    f"{_FLTMODE_NAMES.get(rc['mode'], rc['mode'])}) — switch to OFFBOARD to take off")
        if self._aa_need_mid and not rc["thr_mid"]:
            return "throttle not in the middle (auto_arm_require_throttle_mid:=true)"
        mp = self._mav_pose()
        if mp is None or mp[4] > self._pose_stale or not _finite(mp[0], mp[1], mp[2], *mp[3]):
            return "MAVROS pose stale"
        alt = self._ho_alt()
        if not math.isfinite(alt) or alt > self._assist_ground:
            return f"not on the ground (alt {alt:.2f} m above the ground reference)"
        if tilt_deg(mp[3]) > 15.0:
            return f"tilted {tilt_deg(mp[3]):.0f} deg"
        if streamed_s < _AA_MIN_STREAM_S:
            return f"collecting the start point ({streamed_s:.1f}/{_AA_MIN_STREAM_S:.1f} s)"
        return None

    def _auto_arm(self):
        """ARMING（2026-10-19 AUTOARM）：送「停在原地」的位置 setpoint，條件成立（_aa_wait_reason）就解鎖
        （_aa_try_arm）。回傳 True = 已解鎖、PX4 在 OFFBOARD（接著 _ho_wait_for_pilot 的 ASSIST 起飛）；
        False = 沒解鎖，_ho_phase 說明：KILL／TIMEOUT／NO POSE／ARMED ELSEWHERE／ANCHOR／NO OFFBOARD／
        ARM DENIED／ARM UNCONFIRMED。"""
        lg = self.get_logger()
        dt = max(0.02, 1.0 / max(1, int(self._cmd_hz)))
        t0 = time.time()
        hold = self._ho_pose()
        while not all(math.isfinite(v) for v in hold):
            if self._kill_latched:
                self._ho_phase = "KILL"
                return False
            if not rclpy.ok():
                return False
            if time.time() - t0 > 10.0:
                self._ho_phase = "NO POSE"
                lg.error(f"{_TAG} [AUTOARM] the position estimate is not finite — nothing streamed, exiting")
                return False
            time.sleep(0.1)
            hold = self._ho_pose()
        self._ho_set_hold(*hold)
        self._stream_on = True
        self._ho_phase = "ARMING"
        self._aa_t0 = t_wait0 = time.monotonic()      # _aa_t0：起點樣本從這時開始收（重記後重算）
        self._aa_note("streaming 'stay here' setpoints; the program arms as soon as the RC mode switch is in "
                      "OFFBOARD")
        last_key, last_msg = None, 0.0
        while rclpy.ok():
            now = time.monotonic()
            if self._kill_latched:
                self._ho_phase = "KILL"
                return False
            if self._armed:
                self._ho_phase = "ARMED ELSEWHERE"
                lg.error(f"{_TAG} [AUTOARM] the drone was ARMED by someone else (RC switch, QGC, another "
                         "program) before this program armed it — stopping; the pilot has the drone")
                return False
            self._anchor_sample()
            pose = self._ho_pose()
            if all(math.isfinite(v) for v in pose):
                self._ho_set_hold(*pose)
            rc = self._aa_rc()
            why = self._aa_wait_reason(rc, now - self._aa_t0)
            if why is None:
                res = self._aa_try_arm()
                if res is not None:
                    return res
                last_key = None
                continue
            if now - t_wait0 > self._aa_timeout:
                self._ho_phase = "TIMEOUT"
                lg.error(f"{_TAG} [AUTOARM] not armed within {self._aa_timeout:.0f} s (last reason: {why}) — "
                         "exiting, never armed")
                return False
            key = why.split("(")[0].strip()
            if key != last_key or now - last_msg >= 3.0:
                last_key, last_msg = key, now
                st = "" if rc is None else f" | {self._aa_rc_text(rc)}"
                lg.info(f"{_TAG} [AUTOARM] waiting: {why}{st} ({self._aa_timeout - (now - t_wait0):.0f} s left)")
            time.sleep(dt)
        return False

    def _aa_try_arm(self):
        """條件都成立：重記起點與地面基準（解鎖前 2～4 s）→ PX4 不在 OFFBOARD 就要求 → 解鎖（最多 3 次）。
        回傳 True = 已解鎖；False = 放棄（_ho_phase 說明，呼叫端結束程式）；None = 開關離開 OFFBOARD 或條件
        不再成立，沒有解鎖（回去等，起點樣本重新收）。"""
        lg = self.get_logger()
        self._anchor_on_arming()
        self._aa_t0 = time.monotonic()
        if self._anchor_problem:
            self._ho_phase = "ANCHOR"
            lg.error(f"{_TAG} [AUTOARM] NOT arming: {self._anchor_problem}")
            return False
        # PX4 未解鎖時一律接受切換模式（UserModeIntention.cpp 54–55 行），開關在 OFFBOARD 時通常已經是了
        if self._mode != "OFFBOARD":
            self._aa_note(f"PX4 is in {self._mode or '?'} although the switch is in OFFBOARD -> requesting OFFBOARD")
            t1, t_req = time.monotonic(), -10.0
            while self._mode != "OFFBOARD":
                if self._kill_latched:
                    self._ho_phase = "KILL"
                    return False
                if not rclpy.ok():
                    return False
                rc = self._aa_rc()
                if rc is None or not rc["offboard"]:
                    self._aa_note("the mode switch left OFFBOARD — not arming, waiting again", warn=True)
                    return None
                if time.monotonic() - t1 > 5.0:
                    self._ho_phase = "NO OFFBOARD"
                    lg.error(f"{_TAG} [AUTOARM] PX4 did not enter OFFBOARD within 5 s (mode {self._mode or '?'}) "
                             "— not arming, exiting")
                    return False
                if time.monotonic() - t_req >= 1.5:
                    t_req = time.monotonic()
                    self._aa_log.append([round(time.time(), 3), "OFFBOARD request"])
                    self._set_mode("OFFBOARD")
                time.sleep(0.1)
        rc = self._aa_rc()
        why = self._aa_wait_reason(rc, _AA_MIN_STREAM_S)
        if why is not None:
            self._aa_note(f"not arming after all: {why} — waiting again", warn=True)
            return None
        self._announce_phase("ARMING", "ARMING NOW — the propellers spin and the program takes off to "
                                       f"{self._assist_alt:.2f} m. Take over: mode switch to POSITION.", warn=True)
        self._aa_note(self._aa_thr_text(rc) + ("" if rc["thr_hold"] else
                      ". Moving a stick after the arm = takeover (PX4 switches to POSITION, this program stops)"),
                      warn=not rc["thr_hold"])
        for attempt in (1, 2, 3):
            if self._kill_latched:
                self._ho_phase = "KILL"
                return False
            self._aa_log.append([round(time.time(), 3), f"ARM request {attempt}"])
            ok = self._arm(True)
            t2 = time.monotonic()
            limit = _AA_ARM_CONFIRM_S if ok else 1.0
            while time.monotonic() - t2 < limit and not self._armed and not self._kill_latched:
                time.sleep(0.05)
            if self._armed:
                self._aa_armed = True
                self._aa_note(f"ARMED by this program (request {attempt}), PX4 mode {self._mode}", warn=True)
                self._write_meta()
                return True
            if self._kill_latched:
                self._ho_phase = "KILL"
                return False
            if ok:
                self._ho_phase = "ARM UNCONFIRMED"
                lg.error(f"{_TAG} [AUTOARM] PX4 accepted the arm but /px4/state still says disarmed after "
                         f"{_AA_ARM_CONFIRM_S:.0f} s — stopping (with no setpoints PX4 lands/disarms by itself)")
                return False
            rc = self._aa_rc()
            if rc is None or not rc["offboard"]:
                self._aa_note("the mode switch left OFFBOARD — not arming, waiting again", warn=True)
                return None
        self._ho_phase = "ARM DENIED"
        lg.error(f"{_TAG} [AUTOARM] PX4 refused to arm 3 times — the reason is in the MAVROS output above "
                 "('Arming denied: ...'); exiting, never armed")
        return False

    # ── 繞圈安全範圍（→ AUTO.LAND） ─────────────────────────────────────
    def _envelope_problem(self, check_radius=True):
        mp, mv = self._mav_pose(), self._mav_vel()
        if mp is None or mv is None:
            return "MAVROS pose/velocity missing"
        x, y, z, q, p_age = mp
        vel, v_age = mv
        if p_age > self._pose_stale or v_age > self._pose_stale:
            return f"MAVROS pose/velocity stale ({max(p_age, v_age):.2f} s, limit {self._pose_stale:.2f} s)"
        if not _finite(x, y, z, *q, *vel):
            return "MAVROS pose/velocity not finite"
        alt = z - self._ground_z
        if not self._o_min_alt <= alt <= self._o_max_alt:
            return f"altitude {alt:.2f} m outside {self._o_min_alt:.2f}-{self._o_max_alt:.2f} m"
        if check_radius:
            r = math.hypot(x - self._center[0], y - self._center[1])
            if abs(r - ORBIT_RADIUS) > self._o_rad_tol:
                return (f"{r:.2f} m from the box centre (circle {ORBIT_RADIUS} m, "
                        f"limit +-{self._o_rad_tol:.1f} m)")
        tl = tilt_deg(q)
        if not tl <= self._o_max_tilt:
            return f"tilt {tl:.1f} deg > {self._o_max_tilt:.0f} deg"
        hs = math.hypot(vel[0], vel[1])
        if hs > self._o_max_hspeed:
            return f"horizontal speed {hs:.2f} m/s > {self._o_max_hspeed:.1f} m/s"
        if abs(vel[2]) > self._o_max_vz:
            return f"vertical speed {vel[2]:+.2f} m/s (limit +-{self._o_max_vz:.1f})"
        prob = self._baro_health_problem()
        if prob is not None:
            return prob
        return None

    def _terminal_pending(self):
        """中止旗標成立時執行對應的處理（繼承的），回傳原因；否則 None。"""
        if self._kill_latched:
            self._kill_abort()
            return "KILL SWITCH"
        if self._disarm_abort or not self._armed:
            self._disarm_abort = True
            self._disarm_stop()
            return "UNEXPECTED DISARM"
        if self._rc_override:
            self._rc_override_abort()
            return "RC OVERRIDE"
        if self._link_lost:
            self._link_lost_abort()
            return "LINK LOST"
        return None

    # ── 紀錄 ────────────────────────────────────────────────────────────
    _CSV_COLS = ["t", "phase", "k", "mode", "armed", "published", "x", "y", "z", "yaw_deg",
                 "vx", "vy", "vz", "alt", "radius", "progress_deg", "tilt_deg",
                 "s_z", "s_qx", "s_qy", "s_qz", "s_qw", "s_vx", "s_vy", "s_vz",
                 "br_x", "br_y", "br_z", "thrust_px4", "thrust_frac",
                 "a0", "a1", "a2", "a3", "step_ms", "vlm_lag", "vlm_ms",
                 "pose_age_ms", "img_age_ms"]

    def _open_log(self):
        try:
            os.makedirs(self._log_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self._log_base = os.path.join(self._log_dir, f"orbit_{stamp}_{self._policy_mode}")
            self._csv_f = open(self._log_base + ".csv", "w", newline="")
            self._csv = csv.writer(self._csv_f)
            self._csv.writerow(self._CSV_COLS)
            self._write_meta()
            self._phase_note(f"log: {self._log_base}.csv")
        except Exception as e:                      # 紀錄失敗不影響飛行
            self.get_logger().warn(f"{_TAG} cannot open the log ({e!r}) — flying without a CSV")
            self._csv = None

    def _write_meta(self):
        """.json：PREFLIGHT 寫一次；解鎖時重記起點、ASSIST 結束時再寫（整份覆蓋）。
        ground_xy／ground_yaw_deg／center_enu 是目前用的起點（解鎖時重記過就是重記的）。"""
        if self._log_base is None:
            return
        try:
            deg = lambda a: None if a is None else math.degrees(a)  # noqa: E731
            meta = dict(bundle=self._bundle_dir, obs_frame=getattr(self, "_obs_frame", "?"),
                        task=self._task_name, direction=self._dir,
                        policy_mode=self._policy_mode, start_bearing_deg=self._start_bearing,
                        ground_z=self._ground_z, ground_xy=self._g_xy, ground_yaw_deg=deg(self._g_yaw),
                        yaw_offset_deg=deg(self._yaw_off), center_enu=self._center,
                        handoff_band=[self._ho_min_alt, self._ho_max_alt],
                        start_anchor=self._start_anchor, preflight_xy=self._pf_xy,
                        preflight_ground_z=self._pf_ground_z,
                        preflight_yaw_deg=deg(self._pf_yaw), anchor=self._anchor_info,
                        assist=dict(enabled=self._assist_on, target_alt=self._assist_alt, runs=self._assist_log),
                        auto_arm=dict(enabled=self._aa_on, require_throttle_mid=self._aa_need_mid,
                                      armed=self._aa_armed, rc=self._aa_cal, events=self._aa_log),
                        T_hover=self._T_hover, thrust_exponent=self._thrust_exp)
            with open(self._log_base + ".json", "w") as f:
                json.dump(meta, f, indent=1)
        except Exception as e:                      # 紀錄失敗不影響飛行
            self.get_logger().warn(f"{_TAG} cannot write {self._log_base}.json ({e!r})")

    def _log_step(self, phase, k, published, info, st, cmd, step_ms, prog_deg):
        if self._csv is None:
            return
        try:
            pol = self._policy
            r = math.hypot(info["x"] - self._center[0], info["y"] - self._center[1])
            va = pol.vlm_async
            self._csv.writerow([
                f"{time.time():.3f}", phase, k, self._mode, int(self._armed), int(published),
                f"{info['x']:.3f}", f"{info['y']:.3f}", f"{info['z']:.3f}",
                f"{math.degrees(info['yaw']):.2f}",
                *(f"{v:.3f}" for v in info["vel"]), f"{info['z'] - self._ground_z:.3f}",
                f"{r:.3f}", f"{prog_deg:.1f}", f"{tilt_deg(info['q']):.2f}",
                f"{st.z:.4f}", *(f"{v:.5f}" for v in st.quat), *(f"{v:.4f}" for v in st.vel),
                *(f"{v:.4f}" for v in cmd.body_rate_flu), f"{cmd.px4_thrust:.4f}",
                f"{cmd.sim_thrust_frac:.4f}", *(f"{v:.4f}" for v in cmd.raw_action),
                f"{step_ms:.1f}", pol.vlm_lag(), f"{va.last_ms:.1f}" if va else "",
                f"{info['p_age'] * 1e3:.0f}", f"{info['i_age'] * 1e3:.0f}"])
        except Exception:
            pass

    def _keep_image(self, k, img):
        try:
            a = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
            if a.dtype == np.uint8:     # 子行程模式：相機原圖 640×360，存一半大小
                self._images.append((k, np.ascontiguousarray(a[::2, ::2])))
            else:
                self._images.append((k, np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)))
        except Exception:
            pass

    def _orbit_close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._csv_f is not None:
                self._csv_f.close()
            if self._images and self._log_base is not None:
                np.savez_compressed(self._log_base + "_images.npz",
                                    steps=np.array([s for s, _ in self._images]),
                                    images=np.stack([im for _, im in self._images]))
        except Exception as e:
            self.get_logger().warn(f"{_TAG} saving the log failed: {e!r}")
        if self._policy is not None:
            self._policy.close()

    # ── PREFLIGHT 的額外步驟 ────────────────────────────────────────────
    def _load_policy_and_selftest(self):
        self._phase_note("loading the policy (torch, CLIP) ...")
        t0 = time.time()
        self._policy = self._make_policy()
        self._task_name = self._policy.task_name
        self._dir = task_direction(self._task_name)
        self._obs_frame = getattr(self._policy, "obs_frame", "?")
        self._phase_note(f"policy loaded in {time.time() - t0:.1f} s on {self._policy.device}: "
                         f"{self._task_name!r} (direction {'CCW' if self._dir > 0 else 'CW'}), "
                         f"bundle {self._bundle_dir} (observation format {self._obs_frame}: "
                         f"{'v2' if self._obs_frame == 'heading' else 'v1' if self._obs_frame == 'world' else '?'})")

    def _check_camera(self, timeout_s=30.0):
        lg = self.get_logger()
        t0 = time.time()
        while rclpy.ok() and time.time() - t0 < timeout_s:
            with self._in_lock:
                im = self._img_msg
            if im is not None and self._rate(self._img_times) >= self._min_img_hz:
                break
            time.sleep(0.2)
        else:
            lg.error(f"{_TAG} no camera stream on {self._image_topic} "
                     f"(>= {self._min_img_hz:.0f} Hz) within {timeout_s:.0f} s")
            return False
        rgb = self._decode_image(im[1])
        if isinstance(rgb, str):
            lg.error(f"{_TAG} camera: {rgb}")
            return False
        rate = self._rate(self._img_times)
        if self._require_cinfo:
            t1 = time.time()
            while rclpy.ok() and self._cinfo is None and time.time() - t1 < 5.0:
                time.sleep(0.1)
            ci = self._cinfo
            if ci is None:
                lg.error(f"{_TAG} no camera_info on {self._cinfo_topic} (require_camera_info)")
                return False
            k = list(ci.k)
            got = dict(width=ci.width, height=ci.height, fx=k[0], fy=k[4], cx=k[2], cy=k[5])
            if (got["width"], got["height"]) != (_TRAIN_CAM["width"], _TRAIN_CAM["height"]):
                lg.error(f"{_TAG} camera_info {got['width']}x{got['height']} (need 640x360)")
                return False
            for n in ("fx", "fy", "cx", "cy"):
                err = abs(got[n] - _TRAIN_CAM[n]) / _TRAIN_CAM[n]
                if err > self._max_intr_err:
                    lg.error(f"{_TAG} camera {n}={got[n]:.1f} differs {err * 100:.1f}% from the "
                             f"training camera ({_TRAIN_CAM[n]}) — wrong camera or resolution")
                    return False
            self._phase_note(f"camera OK: {im[1].encoding} 640x360 at {rate:.0f} Hz, fx={got['fx']:.1f} "
                             f"(training {_TRAIN_CAM['fx']})")
        else:
            self._phase_note(f"camera OK: {im[1].encoding} 640x360 at {rate:.0f} Hz "
                             "(camera_info not checked)", warn=True)
        return True

    def _check_mavros_pose(self, timeout_s=15.0):
        t0 = time.time()
        while rclpy.ok() and time.time() - t0 < timeout_s:
            mp, mv = self._mav_pose(), self._mav_vel()
            rate = self._rate(self._pose_times)
            if (mp is not None and mv is not None and mp[4] < self._pose_stale
                    and mv[1] < self._pose_stale and rate >= self._min_pose_hz):
                self._phase_note(f"MAVROS pose {rate:.0f} Hz"
                                 + ("" if rate >= 19.0 else " (slower than the 20 Hz policy: "
                                    "some steps reuse the last pose)"))
                return True
            time.sleep(0.2)
        self.get_logger().error(f"{_TAG} MAVROS pose/velocity not arriving at >= "
                                f"{self._min_pose_hz:.0f} Hz within {timeout_s:.0f} s")
        return False

    def _record_start_point(self, window_s=2.0):
        """地面上：起點位置與機頭方向（MAVROS 位姿 window_s 秒平均）。"""
        xs, ys, yaws, tilts = [], [], [], []
        t0 = time.time()
        while rclpy.ok() and time.time() - t0 < window_s:
            mp = self._mav_pose()
            if mp is not None and mp[4] < self._pose_stale and _finite(mp[0], mp[1], *mp[3]):
                xs.append(mp[0]); ys.append(mp[1])
                yaws.append(yaw_of(mp[3])); tilts.append(tilt_deg(mp[3]))
            time.sleep(0.05)
        if len(xs) < 10:
            return "not enough MAVROS pose samples on the ground"
        gx, gy = float(np.mean(xs)), float(np.mean(ys))
        gyaw = circular_mean(yaws)
        spread_xy = float(max(np.ptp(xs), np.ptp(ys)))
        spread_yaw = max(abs(math.degrees(wrap(a - gyaw))) for a in yaws)
        if spread_xy > 0.3 or spread_yaw > 3.0:
            return (f"the drone is not still on the ground (xy spread {spread_xy:.2f} m, "
                    f"heading spread {spread_yaw:.1f} deg)")
        if max(tilts) > 15.0:
            return f"the ground is tilted {max(tilts):.0f} deg"
        self._g_xy, self._g_yaw = (gx, gy), gyaw
        self._pf_xy, self._pf_yaw = (gx, gy), gyaw      # NEW (2026-10-01 ANCHOR)：解鎖時重記後留著對照
        self._pf_ground_z = self._ground_z
        self._yaw_off = yaw_offset_from_yaw(gyaw, self._start_bearing)
        self._center = circle_center_enu(gx, gy, gyaw, ORBIT_RADIUS)
        compass = (90.0 - math.degrees(gyaw)) % 360.0
        self._phase_note(
            f"start point ({gx:.2f},{gy:.2f}) ENU, nose yaw {math.degrees(gyaw):.1f} deg ENU "
            f"(compass ~{compass:.0f}) = scene {(self._start_bearing + 180.0) % 360.0:.1f} deg -> ENU-scene yaw "
            f"offset {math.degrees(self._yaw_off):+.1f} deg; box centre ({self._center[0]:.2f},"
            f"{self._center[1]:.2f}) = {ORBIT_RADIUS} m ahead of the nose")
        return None

    def _warmup(self):
        """真實相機暖機：policy 以 20 Hz 跑 warmup_steps 步（地面狀態，不送任何東西），量耗時。"""
        n = self._warmup_steps
        if n <= 0:
            return True
        times = []
        pol = self._policy
        for k in range(n):
            if not rclpy.ok():
                return False
            t_tick = time.monotonic()
            inp = self._policy_inputs()
            if isinstance(inp, str):
                self.get_logger().error(f"{_TAG} warm-up: {inp}")
                return False
            st, img, _ = inp
            t0 = time.perf_counter()
            try:
                if k == 0:
                    pol.reset(st, img)
                else:
                    pol.observe(st, img)
                cmd = pol.act()
            except Exception as e:
                self.get_logger().error(f"{_TAG} warm-up: policy failed: {e!r}")
                return False
            times.append((time.perf_counter() - t0) * 1e3)
            if not _finite(*cmd.body_rate_flu, cmd.px4_thrust):
                self.get_logger().error(f"{_TAG} warm-up: the policy output is not finite")
                return False
            time.sleep(max(0.0, _DT - (time.monotonic() - t_tick)))
        err = pol.vlm_error()
        if err is not None:
            self.get_logger().error(f"{_TAG} warm-up: CLIP thread failed: {err}")
            return False
        body = sorted(times[1:])
        med = body[len(body) // 2] if body else times[0]
        va = pol.vlm_async
        clip = (f"CLIP thread {va.last_ms:.0f} ms/run, {va.n_done} runs, lag now {pol.vlm_lag()} steps"
                if va is not None else "no CLIP thread")
        self._phase_note(f"warm-up {n} steps: first {times[0]:.0f} ms (sync CLIP), median "
                         f"{med:.1f} ms, max {max(body or times):.0f} ms; {clip}")
        if med > self._max_warm_ms:
            self.get_logger().error(f"{_TAG} warm-up median step {med:.1f} ms > "
                                    f"{self._max_warm_ms:.0f} ms — cannot keep 20 Hz")
            return False
        return True

    # ── ORBIT / SHADOW ─────────────────────────────────────────────────
    def _orbit_loop(self, active):
        """回傳 (結果, 說明)。結果：COMPLETE / STALLED / WRONG WAY / TIMEOUT / SHADOW DONE /
        BRAKED（煞停，含原因）/ ABORTED（中止處理已執行，呼叫端直接結束）。"""
        lg = self.get_logger()
        pol = self._policy
        phase = self.STATE_ORBIT if active else self.STATE_SHADOW

        inp = self._policy_inputs()
        if isinstance(inp, str):
            return "BRAKED", f"policy inputs not ready: {inp}"
        st, img, info = inp
        t0 = time.perf_counter()
        try:
            pol.reset(st, img)
            cmd = pol.act()
        except Exception as e:
            return "BRAKED", f"policy failed on the first step: {e!r}"
        step_ms = (time.perf_counter() - t0) * 1e3
        now = time.monotonic()
        prog = OrbitProgress(info["yaw"], self._dir, now)
        self._progress = prog
        t_start = now
        k = 0
        if not _finite(*cmd.body_rate_flu, cmd.px4_thrust):
            return "BRAKED", "first policy command not finite"
        published = False
        if active:
            with self._att_lock:
                if self._halted():
                    pass
                else:
                    self._orbit_active = True
                    self._att_last_pub = time.monotonic()
            published = self._publish_att(cmd)
        self._pub_dbg.publish(self._att_msg(cmd))
        self._log_step(phase, k, published, info, st, cmd, step_ms, 0.0)
        overruns = 0
        t_next = time.monotonic() + _DT
        last_state = 0.0
        while rclpy.ok():
            dt_sleep = t_next - time.monotonic()
            if dt_sleep > 0:
                time.sleep(dt_sleep)
            t_next += _DT
            if time.monotonic() - t_next > _DT:      # 落後超過一步：重新對時，不追趕
                t_next = time.monotonic() + _DT
            k += 1
            now = time.monotonic()

            why = self._terminal_pending()
            if why is not None:
                return "ABORTED", why
            if self._pending_sanity:
                TakeoffLandBaroNode._sanity_abort(self, self._pending_sanity)
                return "ABORTED", self._pending_sanity
            if active and not self._orbit_active:
                return "BRAKED", self._brake_reason or "stopped"
            prob = self._envelope_problem(check_radius=True)
            if prob is not None:
                self._sanity_abort(f"{phase}: {prob}")
                return "ABORTED", prob
            if not active and not self._sanity_check(self._sp_z, check_alt=True):
                return "ABORTED", "sanity (hover)"
            err = pol.vlm_error()
            if err is not None:
                return self._end(active, "BRAKED", f"CLIP thread failed: {err}")

            inp = self._policy_inputs()
            if isinstance(inp, str):
                return self._end(active, "BRAKED", inp)
            st, img, info = inp
            p = prog.update(info["yaw"], now)
            p_deg = math.degrees(p)
            el = now - t_start
            if active:
                if p_deg >= self._turn_deg:
                    return self._end(active, "COMPLETE", f"turned {p_deg:.0f} deg in {el:.0f} s")
                if p_deg <= -self._wrong_way:
                    return self._end(active, "WRONG WAY", f"turned {p_deg:.0f} deg (wrong direction)")
                gained = prog.gained(self._stall_win, now)
                if gained is not None and math.degrees(gained) < self._stall_min:
                    return self._end(active, "STALLED",
                                     f"only {math.degrees(gained):.0f} deg in the last "
                                     f"{self._stall_win:.0f} s (total {p_deg:.0f} deg)")
                if el > self._orbit_timeout:
                    return self._end(active, "TIMEOUT", f"{el:.0f} s, turned {p_deg:.0f} deg")
            elif el >= self._shadow_time:
                return "SHADOW DONE", f"{el:.0f} s, {k} policy steps"

            t0 = time.perf_counter()
            try:
                pol.observe(st, img)
                cmd = pol.act()
            except Exception as e:
                return self._end(active, "BRAKED", f"policy failed: {e!r}")
            step_ms = (time.perf_counter() - t0) * 1e3
            self._stats["step_ms"].append(step_ms)
            if not _finite(*cmd.body_rate_flu, cmd.px4_thrust):
                return self._end(active, "BRAKED", "policy command not finite")
            overruns = overruns + 1 if step_ms > self._max_step * 1e3 else 0
            if overruns >= self._max_overruns:
                return self._end(active, "BRAKED", f"{overruns} steps in a row over "
                                                   f"{self._max_step * 1e3:.0f} ms (last {step_ms:.0f} ms)")
            published = self._publish_att(cmd) if active else False
            if active and not published:
                continue                            # 旗標在這一步中間成立：下一圈處理
            self._pub_dbg.publish(self._att_msg(cmd))
            self._log_step(phase, k, published, info, st, cmd, step_ms, p_deg)
            if self._img_every > 0 and k % self._img_every == 0:
                self._keep_image(k, img)
            if now - last_state >= 0.5:
                last_state = now
                r = math.hypot(info["x"] - self._center[0], info["y"] - self._center[1])
                s = dict(phase=phase, k=k, t=round(el, 2), progress_deg=round(p_deg, 1),
                         radius=round(r, 2), alt=round(info["z"] - self._ground_z, 2),
                         tilt=round(tilt_deg(info["q"]), 1), step_ms=round(step_ms, 1),
                         vlm_lag=pol.vlm_lag(), rate=[round(v, 3) for v in cmd.body_rate_flu],
                         thrust=round(cmd.px4_thrust, 3), published=published)
                self._pub_state.publish(String(data=json.dumps(s)))
                lg.info(f"[{phase}] t={el:4.1f}s turned {p_deg:+6.1f} deg | r={r:4.2f} m "
                        f"alt={s['alt']:4.2f} m tilt={s['tilt']:4.1f} | rate "
                        f"({cmd.body_rate_flu[0]:+.2f},{cmd.body_rate_flu[1]:+.2f},"
                        f"{cmd.body_rate_flu[2]:+.2f}) thr {cmd.px4_thrust:.3f}"
                        f"{'' if published else ' (not sent)'} | step {step_ms:4.1f} ms "
                        f"clip lag {pol.vlm_lag()}", throttle_duration_sec=1.0)
        return "ABORTED", "ROS shutdown"

    def _end(self, active, result, detail):
        """policy 正常或非致命地結束：active 時煞停成位置 setpoint。"""
        if active:
            if not self._brake_to_hold(f"{result}: {detail}"):
                return "ABORTED", detail
        return result, detail

    # ── 任務流程（獨立執行緒） ──────────────────────────────────────────
    # 結構照 vfh_flight_baro_manual_node.run_sequence()（2026-09-15），VFH 航段換成 ORBIT / SHADOW。
    def run_sequence(self):
        try:
            self._run_sequence()
        except Exception as e:                      # 程式錯誤：停止一切串流，交給 PX4
            self.get_logger().error(f"{_TAG} INTERNAL ERROR: {e!r}")
            import traceback
            self.get_logger().error(traceback.format_exc())
            if self._in_offboard_mission and not self._halted():
                self._sanity_abort(f"internal error {e!r}")
            else:
                self._safe_shutdown()

    def _run_sequence(self):
        lg = self.get_logger()
        self._t_run_start = time.time()
        active = self._policy_mode == "active"
        self._announce_phase(
            "PREFLIGHT",
            "policy -> FCU -> COM_RC_OVERRIDE -> " + ("RC switch/throttle settings -> " if self._aa_on else "")
            + "local pose -> GPS gate -> camera -> ground "
            "reference -> start point -> warm-up. Drone ON THE START POINT, nose at the box, DISARMED.")

        problem = self._ho_params_problem() or self._orbit_params_problem()
        if problem is not None:
            lg.error(f"{_TAG} Invalid parameter: {problem} — aborting.")
            return self._safe_shutdown()

        try:
            self._load_policy_and_selftest()
        except Exception as e:
            lg.error(f"{_TAG} {e} — aborting.")
            return self._safe_shutdown()

        lg.info("[T/L] Waiting for MAVROS connection (via /px4/state)...")
        t0 = time.time()
        while rclpy.ok() and not self._connected:
            if time.time() - t0 > self._conn_timeout:
                lg.error("[T/L] Connection timeout — aborting.")
                return self._safe_shutdown()
            time.sleep(0.2)
        lg.info("[T/L] FCU connected.")
        if not self._ho_refuse_if_armed("at start"):
            return self._safe_shutdown()
        if not self._check_rc_override_param():
            lg.error("[T/L] Aborting — RC override safety param not confirmed.")
            return self._safe_shutdown()
        if self._aa_on:                             # NEW (2026-10-19 AUTOARM)
            problem = self._aa_check_rc_config()
            if problem is not None:
                lg.error(f"{_TAG} [AUTOARM] {problem} — aborting (auto_arm:=false flies the old way: the pilot "
                         "arms).")
                return self._safe_shutdown()

        lg.info("[T/L] Waiting for local position (from /px4/sensors)...")
        t0 = time.time()
        while rclpy.ok() and not self._have_pose:
            if time.time() - t0 > 30.0:
                lg.error("[T/L] No local position. Aborting.")
                return self._safe_shutdown()
            time.sleep(0.2)
        if not self._wait_gps_quality():
            lg.error("[T/L] Aborting — GPS not safe to fly on.")
            return self._safe_shutdown()
        if not self._check_mavros_pose():
            return self._safe_shutdown()
        if not self._check_camera():
            return self._safe_shutdown()

        if self._use_ekf_stable:
            ground_z = self._wait_ekf_stable()
            if ground_z is None:
                lg.error("[T/L] Aborting — ground_z could not be established.")
                return self._safe_shutdown()
            self._ground_z = ground_z
        else:
            self._ground_z = float(self._pos[2])
            lg.info("[T/L] EKF stable wait skipped.")

        problem = self._record_start_point()
        if problem is not None:
            lg.error(f"{_TAG} start point: {problem} — aborting.")
            return self._safe_shutdown()
        self._open_log()
        if not self._warmup():
            return self._safe_shutdown()

        if not self._ho_refuse_if_armed("after the ground reference"):
            return self._safe_shutdown()
        self._ho_force_zero_gain()
        if not self._check_kill_switch_released():
            return self._safe_shutdown()
        self._kill_watch = True

        if self._aa_on:                             # NEW (2026-10-19 AUTOARM)
            self._announce_phase(
                "ARMING",
                "THE PROGRAM ARMS THE DRONE ITSELF, with no countdown, as soon as the RC mode switch is in "
                f"OFFBOARD, then takes off to {self._assist_alt:.2f} m. Stay clear of the propellers. Throttle in "
                "the MIDDLE before the arm (after the arm a moving stick = takeover).", warn=True)
        elif self._assist_on:
            self._announce_phase(
                "WAIT PILOT",
                "PILOT: ARM (throttle low, nose at the box), then within 5 s switch to OFFBOARD on the ground: "
                f"the program TAKES OFF to {self._assist_alt:.2f} m and takes over. (Or take off in POSITION "
                "and switch to OFFBOARD at any height.) Sticks centred.", warn=True)
            self._phase_note("PX4 disarms by itself 10 s after the arm if the drone has not taken off "
                             "(COM_DISARM_PRFLT): arm, then switch right away")
        else:
            self._announce_phase(
                "WAIT PILOT",
                f"PILOT: ARM and take off in POSITION straight up from the start point, hover "
                f"{self._ho_min_alt:.2f}-{self._ho_max_alt:.2f} m above the ground with the nose at the box, "
                "sticks centred, then switch to OFFBOARD", warn=True)
        if active:
            self._phase_note(
                f"after the handoff: hover {self._hover_time:.0f} s, then the POLICY FLIES "
                f"({self._task_name}) until {self._turn_deg:.0f} deg / stall / {self._orbit_timeout:.0f} s, "
                f"brake, hover {self._end_hover:.0f} s, land with AUTO.LAND", warn=True)
        else:
            self._phase_note(
                f"SHADOW mode: after the handoff the drone only HOVERS {self._hover_time + self._shadow_time:.0f} s "
                "(the policy runs and is logged, nothing is sent), then lands with AUTO.LAND")
        self._phase_note("take over at any time: mode switch to POSITION (or Land, or move a stick)"
                         + ("; this program then stops (throttle in the middle = hover)" if self._aa_on else "")
                         + ". Kill switch = motors off, as always.", warn=True)
        if self._aa_on and not self._auto_arm():    # NEW (2026-10-19 AUTOARM)
            if self._kill_latched:
                return self._kill_abort()
            lg.error(f"{_TAG} [AUTOARM] not armed ({self._ho_phase}) — exiting.")
            self._write_meta()
            return self._safe_shutdown()
        entry = self._ho_wait_for_pilot()
        if entry is None:
            if self._kill_latched:
                return self._kill_abort()
            if self._ho_phase == "ABORT":           # ASSIST 中超出安全範圍：_sanity_abort 已要求 AUTO.LAND、結束
                return
            if self._ho_phase == "TAKEOVER":        # NEW (2026-10-19 AUTOARM)：飛手接手，程式結束
                self._write_meta()
                return self._rc_override_abort()
            if self._ho_phase == "DISARMED":        # NEW (2026-10-19 AUTOARM)：解鎖過又上鎖，不再解鎖
                self._stream_on = False
                self._announce_phase("ABORT", "DISARMED before the handoff — this program arms only once",
                                     warn=True)
                self._write_meta()
                return self._safe_shutdown()
            lg.error(f"{_TAG} no handoff — exiting.")
            return self._safe_shutdown()

        self._in_offboard_mission = True
        if self._kill_latched:
            return self._kill_abort()
        if self._mode != "OFFBOARD":
            self._rc_override = True
            return self._rc_override_abort()
        if not self._armed:
            self._disarm_abort = True
            return self._disarm_stop()

        ex, ey, ez, eyaw = entry
        self._home_x, self._home_y, self._home_yaw = ex, ey, eyaw
        self._set_sp(ex, ey, ez, eyaw)
        self._alt = ez - self._ground_z

        self._mission = self.STATE_HOVER
        self._announce_phase("HOVER", f"holding the handoff point {self._hover_time:.0f} s at "
                                      f"alt {self._alt:.2f} m")
        t_h = time.time()
        while rclpy.ok() and time.time() - t_h < self._hover_time:
            if self._terminal_pending() is not None:
                return
            if not self._sanity_check(ez, check_alt=True):
                return
            prob = self._envelope_problem(check_radius=True)
            if prob is not None:
                return self._sanity_abort(f"HOVER: {prob}")
            time.sleep(0.1)
        if not rclpy.ok():
            return

        phase = self.STATE_ORBIT if active else self.STATE_SHADOW
        self._mission = phase
        if active:
            self._announce_phase(
                phase, f"the POLICY flies: {self._task_name} — body rates + thrust at 20 Hz to "
                       "/mavros/setpoint_raw/attitude. POSITION / Land / sticks take over.", warn=True)
        else:
            self._announce_phase(
                phase, f"hovering {self._shadow_time:.0f} s; the policy runs on live data, commands "
                       "are logged and published on /orbit_policy/attitude_cmd only")
        result, detail = self._orbit_loop(active)
        self._orbit_result = (result, detail)
        if result == "ABORTED":
            return
        lg.warn(f"{_TAG} {phase} ended: {result} — {detail}")

        if active:
            self._mission = "END HOVER"
            self._announce_phase("END HOVER", f"{result}: position hold {self._end_hover:.0f} s")
            hz = getattr(self, "_brake_z", ez)
            t_h = time.time()
            while rclpy.ok() and time.time() - t_h < self._end_hover:
                if self._terminal_pending() is not None:
                    return
                if not self._sanity_check(hz, check_alt=True):
                    return
                time.sleep(0.1)
            land_from = hz
        else:
            land_from = ez

        self._mission = self.STATE_LANDING
        self._announce_phase("LANDING", f"controlled descent at {self._descent_speed:.2f} m/s to "
                                        f"{self._land_handoff:.2f} m above ground, then AUTO.LAND")
        self._controlled_descent(land_from)
        if self._terminal_pending() is not None:
            return
        self._in_offboard_mission = False
        if self._auto_land:
            self._phase_note("handing touchdown to PX4 AUTO.LAND — this node stops commanding "
                             "the drone from here", warn=True)
            self._stream_on = False
            time.sleep(0.2)
            self._set_mode("AUTO.LAND")
            t0 = time.time()
            while rclpy.ok() and self._armed and time.time() - t0 < 20.0:
                if self._kill_latched:
                    return self._kill_abort()
                lg.info(f"{self._c('cyan')}[LANDING]{self._c('reset')} AUTO.LAND in progress, "
                        f"waiting for auto-disarm... ({20.0 - (time.time() - t0):4.1f} s left)",
                        throttle_duration_sec=2.0)
                time.sleep(0.3)
            if self._armed:
                self._phase_note("land detector slow — forcing disarm", warn=True)
                self._arm(False)
        else:
            self._phase_note("manual disarm near ground...")
            self._arm(False)

        self._mission = self.STATE_DONE
        st = self._stats["step_ms"]
        extra = ""
        if st:
            s = sorted(st)
            extra = f"; policy step median {s[len(s) // 2]:.1f} ms, max {s[-1]:.0f} ms"
        self._announce_phase("DONE", f"{result} ({detail}), landed & disarmed{extra}")
        self._safe_shutdown()


def main(args=None):
    argv = list(sys.argv if args is None else args)
    if not any(a.startswith("__node:=") or a.startswith("__name:=") for a in argv):
        argv += ["--ros-args", "-r", "__node:=orbit_flight_node"]
    rclpy.init(args=argv)
    node = OrbitFlightNode()
    th = threading.Thread(target=node.run_sequence, daemon=True)
    th.start()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().info(f"{_TAG} Stopped by user (Ctrl-C).")
    finally:
        node._orbit_close()
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
