#!/usr/bin/env python3
"""orbit_geometry.py 的單元測試（2026-09-23），任何 Python 3 都能跑（不需要 torch、ROS）。

    python3 test/offline_test_geometry.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orbit_geometry import (ORBIT_CENTER_SCENE, ORBIT_RADIUS, TAG_BEARING_DEG, OrbitProgress,  # noqa: E402
                            circle_center_enu, circular_mean, heading_frame_vel, quat_mul, scene_state_from_enu,
                            task_direction, tilt_deg, tilt_quat, wrap, yaw_of, yaw_offset_from_start,
                            yaw_offset_from_yaw)

fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


def qyaw(psi):
    return (0.0, 0.0, math.sin(psi / 2), math.cos(psi / 2))


def main():
    # 1. tag 方位：從箱子中心 (-0.077, 0.575) 看場景原點
    check("1 tag bearing 277.6 deg", abs(TAG_BEARING_DEG - 277.63) < 0.05, f"({TAG_BEARING_DEG:.2f})")

    # 2. 起點方位 θ、ENU 機頭 yaw ψg → 場景 yaw = θ + 180°，速度也跟著轉
    for theta_deg, psi_g in ((277.6, 0.8), (0.0, -2.5), (135.0, 3.1)):
        off = yaw_offset_from_start(qyaw(psi_g), theta_deg)
        check(f"2 offset from quat == from yaw (θ={theta_deg})",
              abs(off - yaw_offset_from_yaw(psi_g, theta_deg)) < 1e-12)
        st = scene_state_from_enu((1.0, 2.0, -6.0 + 0.7), qyaw(psi_g), (math.cos(psi_g), math.sin(psi_g), 0.1),
                                  -6.0, off)
        want = math.radians(theta_deg) + math.pi
        check(f"2 scene yaw = θ + 180 (θ={theta_deg})", abs(wrap(yaw_of(st.quat) - want)) < 1e-9,
              f"({math.degrees(yaw_of(st.quat)) % 360:.2f})")
        # 機頭方向 1 m/s 的速度，在場景中應指向 θ + 180°（朝箱子）
        check(f"2 velocity rotated with the yaw (θ={theta_deg})",
              abs(st.vel[0] - math.cos(want)) < 1e-9 and abs(st.vel[1] - math.sin(want)) < 1e-9)
        check(f"2 scene z = alt + 0.313 (θ={theta_deg})", abs(st.z - (0.7 + 0.313)) < 1e-9)

    # 3. 箱子中心：起點 + 機頭方向 2.5 m；ENU 的圓對應到場景的圓
    gx, gy, psi_g, theta = 3.0, -1.0, 0.8, 277.6
    cx, cy = circle_center_enu(gx, gy, psi_g)
    check("3 centre 2.5 m ahead", abs(math.hypot(cx - gx, cy - gy) - ORBIT_RADIUS) < 1e-12)
    off = yaw_offset_from_yaw(psi_g, theta)
    # ENU 點 → 場景點：p_s = C_s + R(−off)(p_enu − C_enu)
    def to_scene(x, y):
        c, s = math.cos(-off), math.sin(-off)
        dx, dy = x - cx, y - cy
        return ORBIT_CENTER_SCENE[0] + c * dx - s * dy, ORBIT_CENTER_SCENE[1] + s * dx + c * dy
    sx, sy = to_scene(gx, gy)
    bearing = math.degrees(math.atan2(sy - ORBIT_CENTER_SCENE[1], sx - ORBIT_CENTER_SCENE[0])) % 360
    check("3 start point lands on the scene circle at the start bearing", abs(bearing - theta) < 1e-6,
          f"({bearing:.3f})")

    # 4. 繞圈累計：順時針 yaw 遞減、跨 ±180° 不跳
    for direction, sign in ((-1, -1.0), (1, 1.0)):
        pr = OrbitProgress(3.0, direction, 0.0)
        yaw, p = 3.0, 0.0
        for k in range(1, 801):                    # 0.2 rad/s × 40 s = 8 rad
            yaw = wrap(yaw + sign * 0.2 * 0.05)
            p = pr.update(yaw, k * 0.05)
        check(f"4 progress dir {direction:+d}: 8 rad", abs(p - 8.0) < 1e-9, f"({p:.6f})")
        g = pr.gained(10.0, 40.0)
        check(f"4 gained over 10 s = 2 rad (dir {direction:+d})", g is not None and abs(g - 2.0) < 0.011,
              f"({g})")
    pr = OrbitProgress(0.0, -1, 0.0)
    for k in range(1, 101):
        pr.update(wrap(0.2 * 0.05 * k), k * 0.05)     # 反方向
    check("4 wrong way is negative", pr.progress < -0.9, f"({pr.progress:.3f})")
    check("4 gained() None before the window is filled", OrbitProgress(0, 1, 0.0).gained(10.0, 5.0) is None)
    pr = OrbitProgress(0.0, 1, 0.0)
    pr.update(float("nan"), 0.05)
    check("4 NaN yaw ignored", pr.progress == 0.0)

    # 5. 雜項
    check("5 task direction", task_direction("[Task 0] Fly a CLOCKWISE circle") == -1
          and task_direction("[Task 1] Fly a COUNTERCLOCKWISE circle") == 1)
    check("5 circular mean across ±180", abs(abs(circular_mean([3.1, -3.1])) - math.pi) < 1e-9)
    q = (math.sin(math.radians(10) / 2), 0.0, 0.0, math.cos(math.radians(10) / 2))
    check("5 tilt of a 10 deg roll", abs(tilt_deg(q) - 10.0) < 1e-9)
    check("5 tilt ignores sign of q", abs(tilt_deg(tuple(-v for v in q)) - 10.0) < 1e-9)

    # 6. v2 觀測（2026-09-29）：tilt_quat、heading_frame_vel 與世界 yaw 無關。
    #    與訓練環境 envs/drone_vla_orbit.py 的逐式比對在桌機做過（差 < 5e-7），這裡檢查不需要訓練環境的性質
    roll10 = (math.sin(math.radians(10) / 2), 0.0, 0.0, math.cos(math.radians(10) / 2))
    worst_q = worst_v = worst_sign = worst_z = 0.0
    for k in range(72):
        psi, off = math.radians(5 * k), math.radians(37 * k % 360)
        q = quat_mul(qyaw(psi), roll10)                          # 機頭 ψ、側傾 10°
        v = (0.3 * math.cos(psi) - 0.5 * math.sin(psi), 0.3 * math.sin(psi) + 0.5 * math.cos(psi), -0.1)
        st = scene_state_from_enu((0.0, 0.0, 1.0), q, v, 0.0, off)   # 同一個狀態換到另一個 yaw 的世界座標
        worst_q = max(worst_q, max(abs(a - b) for a, b in zip(tilt_quat(q), tilt_quat(st.quat))))
        worst_v = max(worst_v, max(abs(a - b) for a, b in zip(heading_frame_vel(v, q), heading_frame_vel(st.vel, st.quat))))
        worst_sign = max(worst_sign, max(abs(a - b) for a, b in zip(tilt_quat(q), tilt_quat(tuple(-c for c in q)))))
        worst_z = max(worst_z, max(abs(a - b) for a, b in zip(tilt_quat(q), roll10)))
    check("6 tilt_quat independent of world yaw", worst_q < 1e-12, f"({worst_q:.1e})")
    check("6 heading_frame_vel independent of world yaw", worst_v < 1e-12, f"({worst_v:.1e})")
    check("6 tilt_quat same for q and -q", worst_sign < 1e-12, f"({worst_sign:.1e})")
    check("6 pure heading removed: tilt_quat == the 10 deg roll", worst_z < 1e-9, f"({worst_z:.1e})")
    check("6 tilt_quat w >= 0", all(tilt_quat(quat_mul(qyaw(math.radians(a)), roll10))[3] >= 0 for a in range(-360, 361, 15)))
    fv = heading_frame_vel((0.3 * math.cos(1.0) - 0.5 * math.sin(1.0), 0.3 * math.sin(1.0) + 0.5 * math.cos(1.0), -0.1),
                           qyaw(1.0))
    check("6 heading frame = (forward 0.3, left 0.5, up -0.1)", max(abs(a - b) for a, b in zip(fv, (0.3, 0.5, -0.1))) < 1e-7,   # heading_xy 分母 +1e-8（與訓練環境相同）
          f"({fv[0]:.3f}, {fv[1]:.3f}, {fv[2]:.3f})")

    print("ALL PASS" if not fails else f"FAILED: {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
