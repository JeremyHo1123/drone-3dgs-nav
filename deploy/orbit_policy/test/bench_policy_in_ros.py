#!/usr/bin/env python3
"""policy 在 ROS 節點行程裡的耗時（2026-09-23）：找出飛行節點裡一步變慢的原因。
另一個行程要先跑 offline_fake_px4_server.py（同一個 ROS_DOMAIN_ID），提供 30 Hz 影像與位姿。

    python test/bench_policy_in_ros.py [步數，預設 200]

每種設定：policy 以 20 Hz 跑 N 步（真實相機影像由訂閱收到，做 prepare_camera_image），
量「observe + act」的中位數與最大值，也量影像前處理。
    none        不 spin ROS（影像用第一張）：基準
    mt          MultiThreadedExecutor（預設執行緒數，飛行節點現在的做法）
    mt2         MultiThreadedExecutor(num_threads=2)
    st          SingleThreadedExecutor（在另一個執行緒 spin）
    mt_switch   mt + sys.setswitchinterval(0.0005)
    mt2_switch  mt2 + sys.setswitchinterval(0.0005)
"""
import os
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import Image
from std_msgs.msg import String

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import orbit_runtime as R  # noqa: E402

QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10,
                 durability=DurabilityPolicy.VOLATILE)


class Sub(Node):
    def __init__(self):
        super().__init__("bench_sub")
        self.img = None
        self.n = 0
        self.create_subscription(Image, "/camera/color/image_raw", self.cb_img, QOS)
        self.create_subscription(PoseStamped, "/mavros/local_position/pose", lambda m: None, QOS)
        self.create_subscription(TwistStamped, "/mavros/local_position/velocity_local", lambda m: None, QOS)
        self.create_subscription(String, "/px4/sensors", lambda m: None, 10)
        self.create_subscription(String, "/px4/state", lambda m: None, 10)
        self.create_timer(0.02, lambda: None)      # 飛行節點的 50 Hz setpoint 計時器

    def cb_img(self, m):
        self.img = m
        self.n += 1


def decode(m):
    buf = np.frombuffer(m.data, dtype=np.uint8)
    return buf.reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)


def run(pol, sub, n, spin):
    st = R.SceneState(z=1.0, quat=(0.0, 0.0, 0.75, -0.66), vel=(0.0, 0.0, 0.0))
    t_img, t_step = [], []
    first = decode(sub.img)
    n0 = sub.n
    for k in range(n):
        t_tick = time.monotonic()
        t0 = time.perf_counter()
        rgb = decode(sub.img) if spin else first
        img = R.prepare_camera_image(rgb, device=pol.device)
        t1 = time.perf_counter()
        if k == 0:
            pol.reset(st, img)
        else:
            pol.observe(st, img)
        c = pol.act()
        _ = float(c.px4_thrust)
        t2 = time.perf_counter()
        t_img.append((t1 - t0) * 1e3)
        t_step.append((t2 - t1) * 1e3)
        time.sleep(max(0.0, 0.05 - (time.monotonic() - t_tick)))
    s, i = sorted(t_step[1:]), sorted(t_img[1:])
    return (f"step median {s[len(s) // 2]:5.1f} p90 {s[int(0.9 * len(s))]:5.1f} max {s[-1]:5.1f} ms | "
            f"image prep median {i[len(i) // 2]:4.1f} ms | images received {sub.n - n0}")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rclpy.init()
    pol = R.OrbitPolicy(os.path.join(os.path.dirname(HERE), "bundle"), instruction=0, async_vlm=True)
    sub = Sub()
    t0 = time.time()
    while sub.img is None and time.time() - t0 < 20:
        rclpy.spin_once(sub, timeout_sec=0.1)
    if sub.img is None:
        print("no image from offline_fake_px4_server.py — start it first (same ROS_DOMAIN_ID)")
        return 1
    print(f"device {pol.device}, switch interval {sys.getswitchinterval()}")
    print(f"  none       : {run(pol, sub, n, False)}")
    for name, mk, sw in (("mt", lambda: MultiThreadedExecutor(), None),
                         ("mt2", lambda: MultiThreadedExecutor(num_threads=2), None),
                         ("st", lambda: SingleThreadedExecutor(), None),
                         ("mt_switch", lambda: MultiThreadedExecutor(), 0.0005),
                         ("mt2_switch", lambda: MultiThreadedExecutor(num_threads=2), 0.0005)):
        old = sys.getswitchinterval()
        if sw:
            sys.setswitchinterval(sw)
        ex = mk()
        ex.add_node(sub)
        th = threading.Thread(target=ex.spin, daemon=True)
        th.start()
        time.sleep(1.0)
        res = run(pol, sub, n, True)
        ex.shutdown(timeout_sec=1.0)
        try:
            ex.remove_node(sub)
        except Exception:
            pass
        th.join(timeout=2.0)
        sys.setswitchinterval(old)
        print(f"  {name:<11}: {res}")
    pol.close()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
