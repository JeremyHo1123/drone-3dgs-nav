#!/usr/bin/env python3
"""只跑假 PX4（offline_fake_px4_orbit.py），在自己的行程裡，給「飛行節點另外啟動」的耗時測試用（2026-09-23）。
飛手不動作（無人機停在地上、未解鎖）：飛行節點會跑完 PREFLIGHT（含暖機）然後停在 WAIT PILOT。

    ROS_DOMAIN_ID=129 python3 offline_fake_px4_server.py [秒數，預設 120] [cam_hz，預設 30]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rclpy                                            # noqa: E402
from rclpy.executors import MultiThreadedExecutor       # noqa: E402

from offline_fake_px4_orbit import FakePX4Orbit         # noqa: E402


def main():
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 120.0
    cam_hz = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    rclpy.init()
    fake = FakePX4Orbit(dict(start_xy=(3.0, -1.0), start_yaw=0.8, cam_hz=cam_hz))
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(fake)
    t0 = time.time()
    while rclpy.ok() and time.time() - t0 < dur:
        ex.spin_once(timeout_sec=0.05)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
