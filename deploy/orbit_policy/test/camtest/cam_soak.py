#!/usr/bin/env python3
"""
cam_soak.py — 記錄每一張彩色影像「到達」的時間，找出影像中斷（2026-10-06 相機斷線排查）

和 orbit_flight_node.py 用一樣的訂閱設定（BEST_EFFORT、KEEP_LAST 10），判斷方式也一樣：
看影像「到達本程式」的時間（不是影像裡的時間戳）。

輸出：
  frames.csv   每張影像一行：到達時間（epoch 秒）、影像時間戳、寬、高、編碼
  終端機       每 5 秒一行：最近 5 秒的張數與頻率、最大間隔、現在距離上一張多久
               間隔 > --gap 秒時印 GAP（開始與結束時間）

用法（Jetson，系統 Python，不要在 conda 環境裡）：
  source /opt/ros/humble/setup.bash
  /usr/bin/python3 cam_soak.py --duration 600 --out frames.csv
"""
import argparse
import datetime
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                  history=HistoryPolicy.KEEP_LAST, depth=10,
                  durability=DurabilityPolicy.VOLATILE)


def _hms(t):
    return datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S.%f")[:-3]


class SoakMonitor(Node):
    def __init__(self, topic, gap_s, out_path, report_s):
        super().__init__("cam_soak_monitor")
        self._gap_s = gap_s
        self._t0 = time.time()
        self._last = None
        self._n = 0
        self._n_win = 0
        self._max_gap_win = 0.0
        self._gaps = []
        self._out = open(out_path, "w", buffering=1)
        self._out.write("arrival_epoch,stamp_epoch,width,height,encoding\n")
        self.create_subscription(Image, topic, self._cb, _QOS)
        self.create_timer(report_s, self._report)
        self.get_logger().info(f"listening on {topic} (BEST_EFFORT, depth 10); gap threshold {gap_s:.2f} s")

    def _cb(self, msg):
        now = time.time()
        if self._last is None:
            self.get_logger().info(f"first image {now - self._t0:.1f} s after start: "
                                   f"{msg.width}x{msg.height} {msg.encoding}")
        else:
            g = now - self._last
            self._max_gap_win = max(self._max_gap_win, g)
            if g > self._gap_s:
                self._gaps.append((self._last, now))
                self.get_logger().warn(f"GAP {g:.2f} s: {_hms(self._last)} -> {_hms(now)}")
        self._last = now
        self._n += 1
        self._n_win += 1
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self._out.write(f"{now:.6f},{st:.6f},{msg.width},{msg.height},{msg.encoding}\n")

    def _report(self):
        now = time.time()
        age = (now - self._last) if self._last is not None else float("inf")
        state = "STALE" if age > self._gap_s else "ok"
        self.get_logger().info(f"[{_hms(now)}] {state:5s} last 5 s: {self._n_win} img "
                               f"({self._n_win / 5.0:.1f} Hz), max gap {self._max_gap_win:.2f} s, "
                               f"since last {age:.2f} s, total {self._n}")
        self._n_win = 0
        self._max_gap_win = 0.0

    def summary(self):
        dur = time.time() - self._t0
        lg = self.get_logger()
        lg.info(f"SUMMARY: {self._n} images in {dur:.0f} s ({self._n / max(dur, 1e-3):.1f} Hz average), "
                f"{len(self._gaps)} gaps > {self._gap_s:.2f} s")
        for a, b in self._gaps:
            lg.info(f"  gap {b - a:.2f} s: {_hms(a)} -> {_hms(b)}")
        if self._last is not None and time.time() - self._last > self._gap_s:
            lg.warn(f"  STILL STALE at the end: no image since {_hms(self._last)}")
        self._out.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="/camera/color/image_raw")
    ap.add_argument("--duration", type=float, default=600.0, help="seconds to listen")
    ap.add_argument("--gap", type=float, default=0.5, help="report gaps longer than this (s); flight limit is 0.5")
    ap.add_argument("--report", type=float, default=5.0)
    ap.add_argument("--out", default="frames.csv")
    a = ap.parse_args()
    rclpy.init()
    node = SoakMonitor(a.topic, a.gap, a.out, a.report)
    end = time.time() + a.duration
    try:
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.summary()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
