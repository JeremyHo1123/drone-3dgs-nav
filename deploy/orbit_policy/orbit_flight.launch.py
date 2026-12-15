#!/usr/bin/env python3
"""
orbit_flight.launch.py — 繞箱子 policy 的飛行（2026-10-19 AUTOARM 起：模式開關在 OFFBOARD，程式自己解鎖、起飛並接手）
========================================================================================
2026-09-23 新增（~/drone_ws_jeremy/orbit_policy/）。啟動：
    MAVROS + px4_sensor_reader     takeoff_land_barometer 的 mavros_and_reader()（會先砍掉殘留的
                                   MAVROS、px4_sensor_reader 與各飛行節點：/dev/ttyACM0 一次只能一個程式）
    Orbbec Gemini 2（5 s 後）       只開彩色 640×360 @ 30 fps（深度、IR、點雲、IMU 全關）
    orbit_flight_node（14 s 後）    用本目錄 env/ 的 Python 3.10（PyTorch GPU），LD_LIBRARY_PATH 只對這個
                                   行程加 env/lib/tegra-cuda（見 README.md「環境」）

不需要 colcon build，用路徑啟動（系統 Python 的 ros2，不要先啟動 conda 環境）：
    conda deactivate
    source /opt/ros/humble/setup.bash && source ~/drone_ws_jeremy/install/setup.bash
    ros2 launch ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py              # 影子模式
    ros2 launch ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py policy_mode:=active   # policy 真的飛
    ros2 launch ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py bundle_dir:=bundle thrust_exponent:=1.67  # 換回 v2
    ros2 launch ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py bundle_dir:=bundle_v1 thrust_exponent:=1.67  # 換回第一版模型
    ros2 launch ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py auto_arm:=false  # 10/01 做法：飛手解鎖、撥 OFFBOARD
    ros2 launch ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py auto_arm:=false assist_handoff:=false  # 更舊：飛手自己對準高度帶

參數：takeoff_land_barometer 的全部（同名同義），加上下面 _HANDOFF 與 _ORBIT 兩張表。

2026-10-06 DDS10MB：本檔啟動的所有程式（MAVROS、相機、飛行程式）都用 fastdds_localhost_shm_10mb.xml：
UDP 只走 127.0.0.1（取代 ROS_LOCALHOST_ONLY=1，同網段的電腦看不到也送不進來），Fast DDS 共享記憶體區塊
512 KB → 10 MB。預設 512 KB 比一張 640×360 rgb8 影像（691,200 bytes）小，policy 在 GPU 上跑時相機驅動送不出影像
0.5–2.4 s → camera image stale（2026-10-01、10-02 試飛的停止原因；10-06 實驗室重現並驗證，見 README.md）。
找不到設定檔就拒絕啟動（不能在 ROS_LOCALHOST_ONLY=0、又沒有設定檔的狀態下開 MAVROS）。
另開終端機看飛行資料時要先：
    export ROS_LOCALHOST_ONLY=0
    export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/drone_ws_jeremy/orbit_policy/fastdds_localhost_shm_10mb.xml
"""
import os
import subprocess

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            SetEnvironmentVariable, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from takeoff_land_barometer.launch_common import (
    _b, _f, _i, mavros_and_reader, takeoff_land_arguments, takeoff_land_parameters)

_HERE = os.path.dirname(os.path.realpath(__file__))
_ENV = os.path.join(_HERE, "env")
# NEW (2026-10-06 DDS10MB)：Fast DDS 設定檔（UDP 只走 127.0.0.1＋共享記憶體 10 MB），見檔頭說明
_DDS_XML = os.path.join(_HERE, "fastdds_localhost_shm_10mb.xml")

# (名稱, 預設, 說明) — manual_handoff.py 讀
_HANDOFF = [
    ("handoff_min_alt",   "-1.0", "m above the ground reference: lower -> no handoff. -1 = auto: 0.55 "
                                  "(shadow and active, 2026-10-01 ASSIST). ACTIVE must stay inside the trained "
                                  "start band 0.39-0.99 m (flight controller 1.0 +- 0.3 m); shadow may leave it."),
    ("handoff_max_alt",   "-1.0", "m above the ground reference: higher -> no handoff. -1 = auto: 0.95."),
    ("handoff_max_vz",    "0.3",  "m/s vertical at the switch."),
    ("handoff_max_speed", "0.5",  "m/s horizontal at the switch."),
    ("handoff_max_drift", "0.5",  "m from the switch point while the checks run."),
    ("handoff_settle_s",  "2.0",  "s every handoff check must hold without a break."),
    ("handoff_timeout_s", "900.0", "s waiting for the pilot (PX4 not in OFFBOARD) before exiting."),
]
# (名稱, 預設, 型別, 說明) — orbit_flight_node.py 讀
_ORBIT = [
    ("policy_mode",       "shadow", "s", "shadow = hover and only log the policy; active = the policy flies."),
    ("instruction",       "0",     "i", "0 = CLOCKWISE, 1 = COUNTERCLOCKWISE."),
    ("start_bearing_deg", "277.6", "f", "Scene bearing of the start point seen from the box centre. 277.6 = "
                                        "toward where the ArUco tag lay during the capture. v1 bundle: sets "
                                        "the yaw alignment of the policy observation. v2 bundle: logging only "
                                        "(start anywhere on the 2.5 m circle, nose on the box)."),
    ("shadow_time_s",     "15.0",  "f", "SHADOW: seconds of policy logging while hovering."),
    ("orbit_turn_deg",    "360.0", "f", "ACTIVE: turned this far (nose yaw) -> brake, hover, land."),
    ("orbit_timeout_s",   "90.0",  "f", "ACTIVE: brake after this many seconds."),
    ("stall_window_s",    "10.0",  "f", "ACTIVE: less than stall_min_deg in this window -> brake."),
    ("stall_min_deg",     "15.0",  "f", ""),
    ("wrong_way_deg",     "30.0",  "f", "ACTIVE: turned this far the wrong way -> brake."),
    ("end_hover_s",       "5.0",   "f", "ACTIVE: position hold after the brake before landing."),
    ("orbit_min_alt",     "0.35",  "f", "m above the ground reference -> AUTO.LAND below."),
    ("orbit_max_alt",     "1.6",   "f", "m above the ground reference -> AUTO.LAND above."),
    ("orbit_radius_tol",  "1.2",   "f", "m off the 2.5 m circle -> AUTO.LAND."),
    ("orbit_max_tilt_deg", "25.0", "f", "deg -> AUTO.LAND."),
    ("orbit_max_hspeed",  "1.5",   "f", "m/s -> AUTO.LAND."),
    ("orbit_max_vz",      "0.8",   "f", "m/s -> AUTO.LAND."),
    ("handoff_max_yaw_err_deg", "15.0", "f", "Nose vs. the heading recorded on the start point."),
    ("handoff_max_offset_m",    "0.8",  "f", "m from the start point recorded on the ground."),
    ("assist_handoff",    "true",  "b", "2026-10-01 ASSIST: after the pilot switches to OFFBOARD (on the ground "
                                        "too) the program moves to assist_target_alt itself (takes off from the "
                                        "ground), then checks the handoff. false = the old way (pilot hovers "
                                        "inside the handoff band)."),
    ("assist_target_alt", "-1.0",  "f", "m above the ground reference. -1 = middle of the handoff band (0.75)."),
    ("assist_speed",      "0.3",   "f", "m/s, how fast the target moves when the drone is already in the air."),
    ("assist_liftoff_s",  "8.0",   "f", "s after the take-off command without lift-off -> target back to the "
                                        "ground, no handoff (PX4 then disarms by itself)."),
    ("assist_timeout_s",  "30.0",  "f", "s without reaching the target -> hold and report."),
    ("start_anchor",      "arming", "s", "2026-10-01 ANCHOR: arming = re-take the start point from the pose "
                                         "2-4 s before the arm, and the ground reference with it (GPS drifts ~1 m per "
                                         "minute on the ground, the barometer drifts too); "
                                         "preflight = only the PREFLIGHT one (old behaviour)."),
    ("auto_arm",          "true",  "b", "2026-10-19 AUTOARM: the program ARMS the drone itself (once, no countdown) as "
                                        "soon as the pre-flight checks pass and the RC mode switch is in OFFBOARD, "
                                        "then takes off with ASSIST. Switching to POSITION before or after the "
                                        "handoff ends the program. false = the pilot arms and switches (10/01 way)."),
    ("auto_arm_timeout_s", "600.0", "f", "AUTOARM: s waiting for the switch (and the other arm conditions) "
                                         "before exiting without arming."),
    ("auto_arm_require_throttle_mid", "false", "b", "AUTOARM: true = also require the throttle in the middle "
                                                    "(POSITION hover band) before arming."),
    ("T_hover",           "0.65",  "f", "PX4 hover throttle (thrust mapping, configs/drone/airframe.md)."),
    ("thrust_exponent",   "1.3",   "f", "thrust ~ throttle^p. 2026-10-30: default 1.3 for v4 (trained with 1.3; "
                                        "10/19 flight logs ~1.3). v1/v2 used 1.67. Bundles from v3 on store the value in "
                                        "their meta and orbit_runtime.py refuses to load them with a different one."),
    ("require_camera_info", "true", "b", "Check the camera intrinsics against the training camera."),
    ("bundle_dir", os.path.join(_HERE, "bundle_v4"), "s",
     "Policy bundle directory (absolute, or relative to this folder). bundle_v4 = v4 (trained 2026-10-29 with "
     "command latency and a height integrator, default since 2026-10-30); bundle = v2 (oscillated in the "
     "2026-10-19 flight; use with thrust_exponent:=1.67); bundle_v1 = the first model. "
     "The observation format, height integrator and start mode come from the bundle itself."),
]
_CONV = {"f": _f, "i": _i, "b": _b,
         "s": lambda n: ParameterValue(LaunchConfiguration(n), value_type=str)}

_CAMERA = {
    "enable_color": "true", "color_width": "640", "color_height": "360", "color_fps": "30",
    "enable_depth": "false", "enable_ir": "false", "enable_point_cloud": "false",
    "enable_colored_point_cloud": "false", "depth_registration": "false",
    "publish_tf": "false", "enable_sync_output_accel_gyro": "false",
    "enable_accel": "false", "enable_gyro": "false",
}


def _kill_own(context):
    # 只砍本檔自己的節點與相機；MAVROS 等由 mavros_and_reader() 的 _kill_stale 處理
    for n in ("orbit_flight_node", "orbbec_camera_node"):
        try:
            subprocess.run(["pkill", "-9", "-f", n], capture_output=True)
        except Exception:
            pass
    return []


def _dds_settings():
    """NEW (2026-10-06 DDS10MB)：之後啟動的所有程式（MAVROS、相機、飛行程式）都用同一組 Fast DDS 設定。
    ROS_LOCALHOST_ONLY 必須是 0：是 1 時 Humble 會另外加一組預設傳輸（實測每個程式同時有 512 KB 與 10 MB 兩塊）。
    隔離改由設定檔負責（UDP 只走 127.0.0.1）；找不到設定檔就拒絕啟動。"""
    if not os.path.isfile(_DDS_XML):
        raise RuntimeError(f"Fast DDS settings file not found: {_DDS_XML} -- refusing to start "
                           "(without it, ROS_LOCALHOST_ONLY=0 would expose MAVROS to the network)")
    acts = [SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "0"),
            SetEnvironmentVariable("FASTRTPS_DEFAULT_PROFILES_FILE", _DDS_XML),
            LogInfo(msg=f"[DDS] all nodes: FASTRTPS_DEFAULT_PROFILES_FILE={_DDS_XML} "
                        "(UDP 127.0.0.1 only + shared memory 10 MB), ROS_LOCALHOST_ONLY=0")]
    if os.environ.get("ROS_LOCALHOST_ONLY") == "1":
        acts.append(LogInfo(msg="[DDS] this terminal has ROS_LOCALHOST_ONLY=1: overridden to 0 for every node "
                                "started here. Other terminals that read flight data need the same two exports "
                                "(see the top of this file)."))
    return acts


def generate_launch_description():
    dds = _dds_settings()
    args = [a for a in takeoff_land_arguments() if a.name not in ("target_alt", "hover_time")]
    args.append(DeclareLaunchArgument(
        "hover_time", default_value="2.0",
        description="Seconds of position hold at the handoff point before SHADOW / ORBIT."))
    args += [DeclareLaunchArgument(n, default_value=d, description=t) for n, d, t in _HANDOFF]
    args += [DeclareLaunchArgument(n, default_value=d, description=t) for n, d, _, t in _ORBIT]

    params = takeoff_land_parameters()
    params.pop("target_alt", None)          # 高度 = assist_target_alt（ASSIST）或飛手切換的高度
    params.update({n: _f(n) for n, _, _ in _HANDOFF})
    params.update({n: _CONV[k](n) for n, _, k, _ in _ORBIT})

    share = get_package_share_directory("orbbec_camera")
    camera = TimerAction(period=5.0, actions=[IncludeLaunchDescription(
        PythonLaunchDescriptionSource(f"{share}/launch/gemini2.launch.py"),
        launch_arguments=_CAMERA.items())])

    ld_path = os.path.join(_ENV, "lib", "tegra-cuda")
    old = os.environ.get("LD_LIBRARY_PATH", "")
    flight = TimerAction(period=14.0, actions=[Node(
        executable=os.path.join(_HERE, "orbit_flight_node.py"),
        prefix=os.path.join(_ENV, "bin", "python"),
        name="orbit_flight_node",
        output="screen",
        parameters=[params],
        additional_env={"LD_LIBRARY_PATH": ld_path + (":" + old if old else ""),
                        "PYTHONNOUSERSITE": "1"},
    )])
    # DDS 設定放在最前面：之後啟動的 MAVROS、相機、飛行程式都繼承
    return LaunchDescription(args + dds + [OpaqueFunction(function=_kill_own)] + mavros_and_reader()
                             + [camera, flight])
