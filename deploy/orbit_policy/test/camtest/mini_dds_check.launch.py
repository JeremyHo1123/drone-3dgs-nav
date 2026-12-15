#!/usr/bin/env python3
"""
mini_dds_check.launch.py — 2026-10-06 驗證 DDS10MB 版 orbit_flight.launch.py 的 DDS 設定（不開 MAVROS、不開飛行程式）

直接載入 ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py，只用它的 _dds_settings()（DDS 環境變數）與
_CAMERA（相機參數），再加一個獨立監看程式 cam_soak.py。測到的是正式檔案裡的那段程式碼。
用法（Jetson；終端機可故意先 export ROS_LOCALHOST_ONLY=1，確認會被蓋掉）：
    source /opt/ros/humble/setup.bash && source ~/drone_ws_jeremy/install/setup.bash
    ros2 launch /tmp/camtest/mini_dds_check.launch.py
"""
import importlib.util
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource

_OFL = os.path.expanduser("~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py")
_OUT = os.environ.get("MINI_OUT", "/tmp/camtest/runs/mini_dds_check")


def generate_launch_description():
    spec = importlib.util.spec_from_file_location("orbit_flight_launch", _OFL)
    ofl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ofl)
    os.makedirs(_OUT, exist_ok=True)
    share = get_package_share_directory("orbbec_camera")
    camera = IncludeLaunchDescription(PythonLaunchDescriptionSource(f"{share}/launch/gemini2.launch.py"),
                                      launch_arguments=ofl._CAMERA.items())
    monitor = ExecuteProcess(cmd=["/usr/bin/python3", "/tmp/camtest/cam_soak.py", "--duration", "40",
                                  "--out", os.path.join(_OUT, "frames.csv")], output="screen")
    shm = ExecuteProcess(cmd=["bash", "-c", "ls -la /dev/shm | grep -E 'fastrtps_[0-9a-f]{16}$' | "
                                            "awk '{print \"[shm] \" $5 \" \" $9}'; "
                                            "echo \"[env of a child] ROS_LOCALHOST_ONLY=$ROS_LOCALHOST_ONLY "
                                            "FASTRTPS_DEFAULT_PROFILES_FILE=$FASTRTPS_DEFAULT_PROFILES_FILE\""],
                         output="screen")
    return LaunchDescription(ofl._dds_settings() + [camera, TimerAction(period=5.0, actions=[monitor]),
                                                    TimerAction(period=15.0, actions=[shm])])
