"""
驗證 grad_nav 的 DroneVLAOrbitEnv（sunny_baseball_field 繞箱子檢查）在訓練前是否正確：

  1. 起點：隨機起點在半徑 R、高度 H 的圓上，機頭對準箱子；渲染畫面中箱子在正中間
  2. 獎勵：用手寫控制器（非 policy）照規則繞圈，逐步獎勵要接近上限；原地懸停要明顯較低
  3. 方向：Task 0（順時針）角度遞減、Task 1（逆時針）角度遞增

手寫控制器：速度場 v_des（與獎勵同一個）→ 期望加速度 → 期望傾角與推力；
機頭朝箱子，角速度指令受模擬器 ±0.5 rad/s 限制。它只用來檢查環境與獎勵，不是 policy。

用法（在 repos/grad_nav 底下）：
  python /home/jeremy/drone/tools/check_orbit_env.py                     # v1（env_hyper 用下面的 HYPER）
  python /home/jeremy/drone/tools/check_orbit_env.py examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml
輸出圖：/home/jeremy/drone/notes/eval_sunny_baseball_field/orbit_check_*.png
"""
import math, os, sys
import numpy as np, torch, cv2
GN = os.path.expanduser("~/drone/repos/grad_nav")
sys.path.insert(0, GN); os.chdir(GN)
import envs
OUT = os.path.expanduser("~/drone/notes/eval_sunny_baseball_field")
os.makedirs(OUT, exist_ok=True)

HYPER = dict(VLM_FEATURE_SIZE=512, SINGLE_VISUAL_INPUT_SIZE=32, HISTORY_BUFFER_NUM=5, LATENT_VECT_NUM=24, DEPTH_DATA=False)
if len(sys.argv) > 1:          # 可選：指定訓練設定檔（例如 v2），env_hyper 從它讀
    import yaml
    HYPER = yaml.safe_load(open(sys.argv[1]))["params"]["env_hyper"]
    print(f"env_hyper 來自 {sys.argv[1]}：{HYPER}")
N = 8
env = envs.DroneVLAOrbitEnv(render=False, device="cuda:0", num_envs=N, episode_length=700, no_grad=True,
                            stochastic_init=False, env_hyper=HYPER)
dev = env.device
C = env.orbit_center

def euler_proper(q):  # (x,y,z,w) → roll, pitch, yaw（正確旋轉矩陣）
    x, y, z, w = q.unbind(-1)
    R00 = 1 - 2 * (y * y + z * z); R10 = 2 * (x * y + w * z); R20 = 2 * (x * z - w * y)
    R21 = 2 * (y * z + w * x); R22 = 1 - 2 * (x * x + y * y)
    return torch.atan2(R21, R22), torch.asin(torch.clamp(-R20, -1, 1)), torch.atan2(R10, R00)

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

# ---------- 1. 起點與渲染 ----------
env.reset()
p = env.state_joint_q[:, 0:3]; q = env.state_joint_q[:, 3:7]
r = torch.norm(p[:, :2] - C, dim=1)
_, _, yaw = euler_proper(q)
th = torch.atan2(p[:, 1] - C[1], p[:, 0] - C[0])
look_err = torch.rad2deg(wrap(yaw - (th + math.pi))).abs()
print("== 1. 起點")
print(f"   半徑 {r.min():.3f}~{r.max():.3f} m（應為 {env.orbit_radius}）  高度 {p[:, 2].min():.3f}~{p[:, 2].max():.3f} m（應為 {env.orbit_height}）")
print(f"   起始角度 {np.round(torch.rad2deg(th).cpu().numpy() % 360, 0).tolist()}")
print(f"   機頭與指向箱子的夾角 最大 {look_err.max():.3f}°")
gs_pos = torch.stack([p[:, 0], -p[:, 1], -p[:, 2]], 1)
gs_q = q * torch.tensor([1.0, -1.0, -1.0, 1.0], device=dev)
_, img = env.gs.render(torch.cat([gs_pos, torch.zeros(N, 3, device=dev), gs_q], -1))
tiles = []
for i in range(N):
    im = cv2.cvtColor((img[i].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    H, W, _ = im.shape
    cv2.line(im, (W // 2, 0), (W // 2, H), (0, 0, 255), 1)
    cv2.putText(im, f"{float(torch.rad2deg(th[i])) % 360:.0f}deg", (4, 16), 0, 0.5, (0, 255, 255), 1)
    tiles.append(im)
cv2.imwrite(f"{OUT}/orbit_check_start_views.png", np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
print(f"   起點畫面 → {OUT}/orbit_check_start_views.png（紅線 = 畫面中線）")

# ---------- 2/3. 手寫控制器繞圈 vs 原地懸停 ----------
def controller(env):
    p = env.state_joint_q[:, 0:3]; q = env.state_joint_q[:, 3:7]; v = env.state_joint_qd[:, 3:6]
    _, _, _, v_des = env.orbit_terms(p, v, q)
    d = p[:, :2] - C; rr = torch.norm(d, dim=1, keepdim=True); r_hat = d / rr
    a = 1.5 * (v_des - v)                                             # 速度追蹤
    a[:, :2] += -(env.orbit_speed ** 2 / env.orbit_radius) * r_hat   # 向心加速度前饋
    roll, pitch, yaw = euler_proper(q)
    h = torch.stack([torch.cos(yaw), torch.sin(yaw)], 1); left = torch.stack([-torch.sin(yaw), torch.cos(yaw)], 1)
    a_fwd = (a[:, :2] * h).sum(1); a_left = (a[:, :2] * left).sum(1)
    g = 9.81
    pitch_des = torch.atan(a_fwd / g); roll_des = -torch.atan(a_left / g)
    yaw_des = torch.atan2(-r_hat[:, 1], -r_hat[:, 0])
    yaw_ff = env.orbit_dir * env.orbit_speed / env.orbit_radius
    w_cmd = torch.stack([2.0 * (roll_des - roll), 2.0 * (pitch_des - pitch), 1.5 * wrap(yaw_des - yaw) + yaw_ff], 1)
    T = env.mass * (g + a[:, 2]) / (torch.cos(roll) * torch.cos(pitch))
    thrust_cmd = T / env.max_thrust
    return torch.cat([torch.clamp(w_cmd / 0.5, -1, 1), (thrust_cmd * 4 - 1).unsqueeze(1)], 1)

def hover(env):
    a = torch.zeros(env.num_envs, 4, device=dev)
    a[:, 3] = (env.hover_thrust / env.max_thrust) * 4 - 1
    return a

def run(policy, task_ids, steps=660, label=""):
    env.reset()
    names = list(env.task_table.keys())
    for i, t in enumerate(task_ids):
        env.task_list[i] = names[t]; env.orbit_dir[i] = env.task_table[names[t]]
    env.calculateObservations()
    lat = torch.zeros(env.num_envs, env.num_latent, device=dev)
    th0 = torch.atan2(env.state_joint_q[:, 1] - C[1], env.state_joint_q[:, 0] - C[0])
    prev = th0.clone(); unwrapped = torch.zeros_like(th0)
    R, Z, LOOK, SPD, REW, DONE = [], [], [], [], [], torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
    for k in range(steps):
        with torch.no_grad():
            obs, _, _, _, rew, reset, _, _ = env.step(policy(env), lat)
        # 從狀態讀（v2 的 critic 欄位不是世界座標速度／四元數）
        p = env.state_joint_q[:, 0:3]; v = env.state_joint_qd[:, 3:6]; q = env.state_joint_q[:, 3:7]
        DONE |= reset.bool() & (env.progress_buf == 0) & (k < steps - 1)
        th = torch.atan2(p[:, 1] - C[1], p[:, 0] - C[0])
        unwrapped += wrap(th - prev); prev = th
        rr, cos_look, _, _ = env.orbit_terms(p, v, q)
        R.append(rr); Z.append(p[:, 2]); LOOK.append(torch.rad2deg(torch.acos(cos_look.clamp(-1, 1)))); SPD.append(torch.norm(v[:, :2], dim=1)); REW.append(rew.clone())
    R, Z, LOOK, SPD, REW = [torch.stack(x).cpu().numpy() for x in (R, Z, LOOK, SPD, REW)]
    s = slice(100, None)       # 前 5 秒是加速段，統計從第 5 秒起
    print(f"   {label}")
    print(f"     半徑 {R[s].mean():.3f} m（誤差 RMS {np.sqrt(((R[s]-env.orbit_radius)**2).mean())*100:.1f} cm）  高度 {Z[s].mean():.3f} m  "
          f"機頭偏離 平均 {LOOK[s].mean():.1f}° 最大 {LOOK[s].max():.1f}°  水平速度 {SPD[s].mean():.2f} m/s")
    print(f"     每步獎勵 平均 {REW[s].mean():.3f}（生存獎勵上限 {env.survive_reward}）  提前結束 {int(DONE.sum())}/{env.num_envs}")
    deg = torch.rad2deg(unwrapped).cpu().numpy()
    for i, t in enumerate(task_ids):
        if i < 4 or i == len(task_ids) - 1:
            print(f"     env {i} Task {t}（{'順時針' if t == 0 else '逆時針'}）：{steps*env.dt:.0f} 秒轉了 {deg[i]:+.0f}°")
    return R, Z, LOOK, SPD, REW

print("\n== 2/3. 手寫控制器繞圈（4 台順時針、4 台逆時針）")
res = run(controller, [0, 0, 0, 0, 1, 1, 1, 1], label="繞圈")
print("\n== 對照：原地懸停（不動）")
run(hover, [0, 0, 0, 0, 1, 1, 1, 1], steps=200, label="懸停")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R, Z, LOOK, SPD, REW = res
t = np.arange(len(R)) * env.dt
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
for a_, y, lab in [(ax[0, 0], R, "radius (m)"), (ax[0, 1], LOOK, "look error (deg)"), (ax[1, 0], SPD, "horizontal speed (m/s)"), (ax[1, 1], REW, "reward per step")]:
    a_.plot(t, y); a_.set_ylabel(lab); a_.set_xlabel("time (s)"); a_.grid(alpha=0.3)
fig.suptitle("DroneVLAOrbitEnv: scripted orbit controller (8 envs)"); fig.tight_layout()
fig.savefig(f"{OUT}/orbit_check_scripted.png", dpi=90)
print(f"\n   曲線 → {OUT}/orbit_check_scripted.png")
