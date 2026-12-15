#!/usr/bin/env python3
"""
評估繞箱子 policy（DroneVLAOrbitEnv，sunny_baseball_field）：實際飛一個完整回合，量化繞圈品質並拆解獎勵。

順時針（Task 0）與逆時針（Task 1）各 N 台，起點在圓上隨機角度、機頭對準箱子。
  --source policy（預設）：確定性輸出（平均 μ）→ tanh → 低通濾波 α 0.5，與上游 evaluate_policy 相同。
      checkpoint 裡的 obs_rms、VAE、SqueezeNet 投影層、CLIP 投影層全部從存檔載入
      （這些在環境建立時是隨機初始化，不載入就和訓練時不一致）。
  --source scripted：tools/check_orbit_env.py 的手寫控制器（對照組，照規則繞圈，不看影像）。
      --scripted-speed／--scripted-height／--scripted-radius 可改它追的速度、高度、半徑（預設 = 任務值），
      用來替「停住不動」「慢飛加飛低」等飛法打分數，檢查獎勵的最高分是不是落在想要的行為上。
  --cfg：訓練設定檔（決定 env_hyper，例如 v2 的三個 ORBIT_* 開關）。評估 checkpoint 時要用它訓練時的設定檔。

量的東西（每台，只算提前結束前；「穩態」= 起飛 2 秒後）：
  存活步數與結束原因、每步平均獎勵、半徑／高度誤差（RMS 與平均偏差）、機頭偏離箱子的角度、繞行速度、
  實際繞的方向與角度、繞滿 360° 的時間；獎勵逐項拆解（並驗證各項加總 = 環境給的獎勵）；
  避障項：鏡頭前 120° 錐內最近點距離 d < 0.95 m 時給 +d，記錄觸發比例與觸發時的高度。
  逐項獎勵直接讀環境每步存下的 env.last_reward_terms（與訓練同一份計算，2026-09-26 起；之前是在這裡重抄公式）。

用法（本機，不影響 pro_6000 的訓練）：
  python tools/eval_orbit_policy.py --ckpt repos/grad_nav/examples/logs/DroneVLAOrbitEnv/from_pro6000/best_policy_0753.pt
  python tools/eval_orbit_policy.py --source scripted
  python tools/eval_orbit_policy.py --source scripted --scripted-speed 0 --cfg examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml
  加 --dr --stochastic-init：質量／推力隨機化 + 起點擾動（與訓練時相同的條件）
輸出：notes/eval_sunny_baseball_field/policy_eval_<tag>.png 與 .json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import yaml

ROOT = os.path.expanduser("~/drone")
GN = f"{ROOT}/repos/grad_nav"
OUT = f"{ROOT}/notes/eval_sunny_baseball_field"
CFG_V1 = "examples/cfg/gradnav_vla_moe/drone_orbit_sunny.yaml"
TERMS = ["survive", "look", "track", "radius", "height", "height_change", "tilt",
         "action", "change", "smooth", "accel", "jitter", "obst", "progress"]
TERM_ZH = {"survive": "存活", "look": "機頭對準", "track": "跟繞圈速度", "radius": "半徑", "height": "高度",
           "height_change": "上下移動", "tilt": "傾斜", "action": "動作大小", "change": "動作變化",
           "smooth": "動作不平滑", "accel": "速度變化", "jitter": "垂直加速度", "obst": "避障", "progress": "繞圈進度"}

ap = argparse.ArgumentParser()
ap.add_argument("--source", choices=["policy", "scripted"], default="policy")
ap.add_argument("--cfg", default=CFG_V1, help="訓練設定檔（相對於 repos/grad_nav），預設 v1")
ap.add_argument("--scripted-speed", type=float, default=None, help="手寫控制器追的切線速度 m/s（預設 = 任務 0.5；0 = 停住）")
ap.add_argument("--scripted-height", type=float, default=None, help="手寫控制器追的高度 m（預設 = 任務 1.0）")
ap.add_argument("--scripted-radius", type=float, default=None, help="手寫控制器追的半徑 m（預設 = 任務 2.5）")
ap.add_argument("--ckpt", help="checkpoint 路徑（相對於專案根目錄或絕對路徑）；--source policy 時必填")
ap.add_argument("--n", type=int, default=8, help="每個方向幾台")
ap.add_argument("--steps", type=int, default=700)
ap.add_argument("--dr", action="store_true", help="質量與推力隨機化（訓練時開啟）")
ap.add_argument("--stochastic-init", action="store_true", help="起點位置／姿態／速度擾動（訓練時開啟）")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default=None, help="輸出檔名標籤，預設取 checkpoint 檔名")
ap.add_argument("--out-dir", default=None, help=f"輸出資料夾，預設 {OUT}")
ap.add_argument("--canon-quat", action="store_true",
                help="實驗：policy 看到的四元數統一成 w ≤ 0 的寫法（與訓練起點相同），物理上等價；"
                     "用來檢驗「跨過機頭 180° 時四元數換到另一半球」是否造成卡住")
ap.add_argument("--start-deg", type=float, nargs="+", default=None,
                help="指定順時針組的起點角度（逆時針組用 360° − 角度，鏡像對稱）；台數 = 角度數。預設隨機")
args = ap.parse_args()
if args.out_dir:
    OUT = os.path.abspath(args.out_dir)
if args.start_deg:
    args.n = len(args.start_deg)
if args.source == "policy" and not args.ckpt:
    ap.error("--source policy 需要 --ckpt")
ckpt_path = None
if args.ckpt:
    ckpt_path = args.ckpt if os.path.isabs(args.ckpt) else os.path.abspath(os.path.join(ROOT, args.ckpt))

sys.path.insert(0, GN)
os.chdir(GN)
import envs  # noqa: E402
import models.actor_vla_moe  # noqa: E402,F401  (torch.load 解開存檔需要這些類別)
import models.critic_vla_mlp  # noqa: E402,F401

torch.manual_seed(args.seed)
np.random.seed(args.seed)
cfg = yaml.safe_load(open(args.cfg))
N = 2 * args.n
env = envs.DroneVLAOrbitEnv(render=False, device="cuda:0", num_envs=N, seed=args.seed, episode_length=args.steps,
                            no_grad=True, stochastic_init=args.stochastic_init,
                            MM_caching_frequency=cfg["params"]["diff_env"]["MM_caching_frequency"],
                            map_name=cfg["params"]["config"]["map_name"], eval_task_id=0,
                            env_hyper=cfg["params"]["env_hyper"])
env.domain_randomization = args.dr
dev = env.device
C_t = env.orbit_center

if args.source == "policy":
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    actor, obs_rms, vae = ck[0].to(dev), ck[3].to(dev), ck[4].to(dev)
    env.visual_net = ck[5].to(dev)
    env.vlm.img_proj, env.vlm.txt_proj, env.vlm.fc = ck[6].to(dev), ck[7].to(dev), ck[8].to(dev)
if args.canon_quat and env.obs_frame != "world":
    ap.error("--canon-quat 只對 ORBIT_OBS_FRAME=world（v1）有意義")
SC_V = env.orbit_speed if args.scripted_speed is None else args.scripted_speed
SC_H = env.orbit_height if args.scripted_height is None else args.scripted_height
SC_R = env.orbit_radius if args.scripted_radius is None else args.scripted_radius


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def euler_proper(q):  # (x,y,z,w) → roll, pitch, yaw
    x, y, z, w = q.unbind(-1)
    R00 = 1 - 2 * (y * y + z * z); R10 = 2 * (x * y + w * z); R20 = 2 * (x * z - w * y)
    R21 = 2 * (y * z + w * x); R22 = 1 - 2 * (x * x + y * y)
    return torch.atan2(R21, R22), torch.asin(torch.clamp(-R20, -1, 1)), torch.atan2(R10, R00)


def v_field(p, speed, radius, height):
    """env.orbit_terms 的速度場，但速度／半徑／高度可換（全用任務值時與 env.orbit_terms 的 v_des 相同）。"""
    d = p[:, :2] - C_t; r = torch.norm(d, dim=1).clamp(min=1e-6); r_hat = d / r.unsqueeze(1)
    t_hat = torch.stack([-r_hat[:, 1], r_hat[:, 0]], dim=1) * env.orbit_dir.unsqueeze(1)
    rad = torch.clamp(env.radial_gain * (radius - r), -env.correction_limit, env.correction_limit)
    zc = torch.clamp(env.vertical_gain * (height - p[:, 2]), -env.correction_limit, env.correction_limit)
    return torch.cat([speed * t_hat + rad.unsqueeze(1) * r_hat, zc.unsqueeze(1)], dim=1)


def scripted(env):
    """tools/check_orbit_env.py 的手寫控制器（任務值時逐字相同）：速度場 → 期望傾角與推力，機頭朝箱子。"""
    p = env.state_joint_q[:, 0:3]; q = env.state_joint_q[:, 3:7]; v = env.state_joint_qd[:, 3:6]
    v_des = v_field(p, SC_V, SC_R, SC_H)
    d = p[:, :2] - C_t; rr = torch.norm(d, dim=1, keepdim=True); r_hat = d / rr
    a = 1.5 * (v_des - v)
    a[:, :2] += -(SC_V ** 2 / SC_R) * r_hat
    roll, pitch, yaw = euler_proper(q)
    h = torch.stack([torch.cos(yaw), torch.sin(yaw)], 1); left = torch.stack([-torch.sin(yaw), torch.cos(yaw)], 1)
    a_fwd = (a[:, :2] * h).sum(1); a_left = (a[:, :2] * left).sum(1)
    g = 9.81
    pitch_des = torch.atan(a_fwd / g); roll_des = -torch.atan(a_left / g)
    yaw_des = torch.atan2(-r_hat[:, 1], -r_hat[:, 0])
    yaw_ff = env.orbit_dir * SC_V / SC_R
    w_cmd = torch.stack([2.0 * (roll_des - roll), 2.0 * (pitch_des - pitch), 1.5 * wrap(yaw_des - yaw) + yaw_ff], 1)
    T = env.mass * (g + a[:, 2]) / (torch.cos(roll) * torch.cos(pitch))
    return torch.cat([torch.clamp(w_cmd / 0.5, -1, 1), (T / env.max_thrust * 4 - 1).unsqueeze(1)], 1)


def reward_terms(env):
    """環境這一步算好的逐項獎勵（DroneVLAOrbitEnv.calculateReward 存的，reset 之前算的，所有台都有效）。"""
    return env.last_reward_terms, env.last_obst_dist


# 提前結束時 step() 會先 reset 再回傳，攔下 reset 前的狀態以判斷結束原因
captured = {}
_orig_reset = env.reset


def _reset_hook(env_ids=None, force_reset=True):
    if env_ids is not None and len(env_ids) < env.num_envs:
        for i in env_ids.tolist():
            captured[i] = (env.state_joint_q[i].clone(), env.state_joint_qd[i].clone(), int(env.progress_buf[i]))
    return _orig_reset(env_ids, force_reset)


env.reset = _reset_hook

if args.canon_quat:
    _orig_obs = env.calculateObservations

    def _obs_canon():
        _orig_obs()
        for name in ("obs_buf", "vae_obs_buf"):
            buf = getattr(env, name).clone()
            flip = (buf[:, 5] > 0).unsqueeze(1)                  # obs 的 2:6 是四元數 (x,y,z,w)
            buf[:, 2:6] = torch.where(flip, -buf[:, 2:6], buf[:, 2:6])
            setattr(env, name, buf)

    env.calculateObservations = _obs_canon

T = args.steps
with torch.no_grad():
    env.reset()
    names = list(env.task_table.keys())
    env.task_list = [names[0]] * args.n + [names[1]] * args.n
    env.orbit_dir = torch.tensor([env.task_table[s] for s in env.task_list], device=dev)
    if args.start_deg:                           # 覆寫起點：圓上指定角度、機頭朝箱子（與 _sample_start 同一個四元數寫法）
        th = torch.tensor([math.radians(a) for a in args.start_deg] + [math.radians(360 - a) for a in args.start_deg],
                          device=dev)
        env.state_joint_q[:, 0] = C_t[0] + env.orbit_radius * torch.cos(th)
        env.state_joint_q[:, 1] = C_t[1] + env.orbit_radius * torch.sin(th)
        env.state_joint_q[:, 2] = env.orbit_height
        psi = th + math.pi
        env.state_joint_q[:, 3:7] = torch.stack([torch.zeros_like(psi), torch.zeros_like(psi),
                                                 torch.sin(psi / 2), torch.cos(psi / 2)], 1)
        env.state_joint_qd[:] = 0.
    env.calculateObservations()                 # 用指定的指令重算 VLM 特徵（progress = 0 時全部更新）
    dirs = env.orbit_dir.cpu().numpy().copy()   # 回合結束時 reset 會重抽任務，所以先記下
    obs, vlm = env.obs_buf.clone(), env.vlm_feature.clone()

    hist = torch.zeros(N, env.num_obs * env.num_history, device=dev)
    lpf = None
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    P = np.full((T + 1, N, 3), np.nan); V = np.full((T + 1, N, 3), np.nan); Q = np.full((T + 1, N, 4), np.nan)
    RW = np.full((T, N), np.nan); DOBS = np.full((T, N), np.nan)
    TERMV = {k: np.full((T, N), np.nan) for k in TERMS}
    P[0] = env.state_joint_q[:, 0:3].cpu().numpy(); V[0] = env.state_joint_qd[:, 3:6].cpu().numpy()
    Q[0] = env.state_joint_q[:, 3:7].cpu().numpy()
    end_step = np.full(N, T); end_reason = [f"滿 {T} 步"] * N
    max_mismatch = 0.0
    for t in range(T):
        if args.source == "policy":
            a, _, _, _ = actor(obs_rms.normalize(obs), vlm, deterministic=True)
            a = torch.tanh(a)
            lpf = a.clone() if lpf is None else 0.5 * a + 0.5 * lpf
            z, _ = vae.forward(hist)
            act_in = lpf
        else:
            act_in = scripted(env)
            z = torch.zeros(N, env.num_latent, device=dev)
        captured.clear()
        obs, priv, hist, _, rew, done, vlm, _ = env.step(act_in, z)
        done_b = done.bool()
        live_now = alive & ~done_b
        # 獎勵拆解只對「沒有在這一步 reset」的台有效（reset 後狀態已換掉）
        terms, dist = reward_terms(env)
        ln = live_now.cpu().numpy()
        if live_now.any():
            s_ = sum(terms[k] for k in TERMS)
            max_mismatch = max(max_mismatch, float((s_ - rew)[live_now].abs().max()))
            for k in TERMS:
                TERMV[k][t, ln] = terms[k][live_now].cpu().numpy()
            DOBS[t, ln] = dist[live_now].cpu().numpy()
        obs, vlm, hist = obs.clone(), vlm.clone(), hist.clone()
        a_np = alive.cpu().numpy()
        RW[t, a_np] = rew[alive].cpu().numpy()
        # 從狀態讀（v2 的 critic 欄位不是世界座標速度／四元數）
        P[t + 1, ln] = env.state_joint_q[live_now, 0:3].cpu().numpy()
        V[t + 1, ln] = env.state_joint_qd[live_now, 3:6].cpu().numpy()
        Q[t + 1, ln] = env.state_joint_q[live_now, 3:7].cpu().numpy()
        for i in (done_b & alive).nonzero().flatten().tolist():
            if i in captured:
                q, qd, prog = captured[i]
                p = q[0:3]; r = float(torch.norm(p[:2] - C_t))
                w = float(torch.norm(qd[0:3]))
                reason = []
                if p[2] < env.min_height or p[2] > env.max_height:
                    reason.append(f"高度 {float(p[2]):.2f} m")
                if r < env.min_radius or r > env.max_radius:
                    reason.append(f"半徑 {r:.2f} m")
                if w > env.body_rate_threshold:
                    reason.append(f"角速度 {w:.1f} rad/s")
                if prog >= T - 1 and not reason:
                    continue                                       # 正常滿回合
                P[t + 1, i] = p.cpu().numpy(); V[t + 1, i] = qd[3:6].cpu().numpy(); Q[t + 1, i] = q[3:7].cpu().numpy()
                end_step[i] = t + 1; end_reason[i] = "、".join(reason) or "其他（NaN）"
        alive &= ~done_b
        if not alive.any():
            break

# ---------------- 指標 ----------------
C = C_t.cpu().numpy(); R0, H0 = env.orbit_radius, env.orbit_height
WARM = 40                                             # 起飛 2 秒後才算穩態


def yaw_of(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


rows = []
ANG, SPD_T, OB_T = [], [], []                          # 給「速度／避障 vs 角度」圖
for i in range(N):
    n_ok = int(np.sum(~np.isnan(P[:, i, 0])))
    p, q = P[:n_ok, i], Q[:n_ok, i]
    d = p[:, :2] - C
    r = np.linalg.norm(d, axis=1)
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    look = np.degrees(np.abs(wrap(yaw_of(q) - np.arctan2(-d[:, 1], -d[:, 0]))))
    dth = np.diff(th)
    speed = r[1:] * np.abs(dth) / env.dt
    swept = np.degrees(th - th[0])
    lap_idx = np.nonzero(np.abs(swept) >= 360)[0]
    s = slice(min(WARM, n_ok - 1), n_ok)
    ob = TERMV["obst"][:n_ok - 1, i]
    ANG.append(np.degrees(np.arctan2(d[1:, 1], d[1:, 0])) % 360); SPD_T.append(speed); OB_T.append(ob)
    rows.append(dict(
        env=i, task=0 if dirs[i] < 0 else 1, start_deg=float(np.degrees(th[0]) % 360),
        steps=int(end_step[i]), end=end_reason[i],
        reward_per_step=float(np.nanmean(RW[:, i])),
        radius_rms_cm=float(np.sqrt(np.mean((r[s] - R0) ** 2)) * 100), radius_max_cm=float(np.max(np.abs(r[s] - R0)) * 100),
        radius_bias_cm=float(np.mean(r[s] - R0) * 100),
        height_rms_cm=float(np.sqrt(np.mean((p[s, 2] - H0) ** 2)) * 100), height_bias_cm=float(np.mean(p[s, 2] - H0) * 100),
        look_mean_deg=float(np.mean(look[s])), look_max_deg=float(np.max(look[s])),
        speed_mean=float(np.mean(speed[s.start:])) if n_ok > WARM + 1 else float("nan"),
        swept_deg=float(swept[-1]), dir_ok=bool(np.sign(swept[-1]) == np.sign(dirs[i]) and abs(swept[-1]) > 30),
        lap_time_s=float(lap_idx[0] * env.dt) if len(lap_idx) else None,
        obst_on_frac=float(np.nanmean(ob > 0)), obst_mean=float(np.nanmean(ob)),
        terms={k: float(np.nanmean(TERMV[k][:, i])) for k in TERMS},
    ))

tag = args.tag or (os.path.splitext(os.path.basename(ckpt_path))[0] if ckpt_path else "scripted")
if args.source == "scripted":
    for nm, val, dflt in (("v", SC_V, env.orbit_speed), ("h", SC_H, env.orbit_height), ("r", SC_R, env.orbit_radius)):
        if abs(val - dflt) > 1e-9:
            tag += f"_{nm}{val:g}"
cfg_tag = os.path.splitext(os.path.basename(args.cfg))[0].replace("drone_orbit_sunny", "").strip("_")
tag += (f"_{cfg_tag}" if cfg_tag else "")
tag += ("_start" if args.start_deg else "") + ("_dr" if args.dr else "") + ("_init" if args.stochastic_init else "") + ("_canonq" if args.canon_quat else "")
os.makedirs(OUT, exist_ok=True)
json.dump(dict(source=args.source, ckpt=ckpt_path, cfg=args.cfg, dr=args.dr, stochastic_init=args.stochastic_init,
               scripted=dict(speed=SC_V, height=SC_H, radius=SC_R) if args.source == "scripted" else None,
               reward_sum_max_mismatch=max_mismatch, rows=rows),
          open(f"{OUT}/policy_eval_{tag}.json", "w"), ensure_ascii=False, indent=1)

label = os.path.basename(ckpt_path) if ckpt_path else f"手寫控制器（{SC_V:g} m/s、高 {SC_H:g} m、半徑 {SC_R:g} m）"
label += f"　{os.path.basename(args.cfg)}"
print(f"\n== {label}  質量推力隨機化 {'開' if args.dr else '關'}  起點擾動 {'開' if args.stochastic_init else '關'}"
      + ("  四元數統一 w≤0" if args.canon_quat else ""))
print(f"   獎勵拆解驗證：各項加總與環境獎勵最大差 {max_mismatch:.2e}")
print(" 台 任務 起點°  存活  每步獎勵 半徑RMS/最大/偏差cm 高度RMS/偏差cm 機頭偏離平均/最大° 速度  繞了°  方向 一圈s  避障觸發%/平均  結束")
for x in rows:
    print(f"{x['env']:3d} {'順' if x['task'] == 0 else '逆'}  {x['start_deg']:5.0f} {x['steps']:5d}   {x['reward_per_step']:5.2f}"
          f"   {x['radius_rms_cm']:5.1f}/{x['radius_max_cm']:5.1f}/{x['radius_bias_cm']:+5.1f}   {x['height_rms_cm']:5.1f}/{x['height_bias_cm']:+5.1f}"
          f"    {x['look_mean_deg']:5.1f}/{x['look_max_deg']:5.1f}   {x['speed_mean']:5.2f}  {x['swept_deg']:+6.0f}  {'對' if x['dir_ok'] else '錯'}"
          f"  {x['lap_time_s'] if x['lap_time_s'] is not None else '—':>5}  {x['obst_on_frac'] * 100:5.1f}/{x['obst_mean']:.2f}  {x['end']}")
for k, name in ((0, "順時針"), (1, "逆時針")):
    g = [x for x in rows if x["task"] == k]
    laps = [x["lap_time_s"] for x in g if x["lap_time_s"] is not None]
    print(f"[{name}] 撐滿 {sum(x['steps'] == T for x in g)}/{len(g)}、方向正確 {sum(x['dir_ok'] for x in g)}/{len(g)}、"
          f"繞滿一圈 {len(laps)}/{len(g)}" + (f"（平均 {np.mean(laps):.1f} s）" if laps else "") +
          f"、每步獎勵 {np.mean([x['reward_per_step'] for x in g]):.2f}、半徑 RMS {np.mean([x['radius_rms_cm'] for x in g]):.1f} cm"
          f"（偏差 {np.mean([x['radius_bias_cm'] for x in g]):+.1f}）、高度 RMS {np.mean([x['height_rms_cm'] for x in g]):.1f} cm"
          f"（偏差 {np.mean([x['height_bias_cm'] for x in g]):+.1f}）、機頭偏離 {np.mean([x['look_mean_deg'] for x in g]):.1f}°、"
          f"速度 {np.nanmean([x['speed_mean'] for x in g]):.2f} m/s、避障觸發 {np.mean([x['obst_on_frac'] for x in rows if x['task'] == k]) * 100:.1f}%")
print("每步獎勵拆解（全部台平均）：" + "、".join(f"{TERM_ZH[k]} {np.nanmean(TERMV[k]):+.3f}" for k in TERMS))
on = DOBS < env.obst_threshold
if on.any():
    zz = P[1:, :, 2][on]
    print(f"避障觸發時：高度中位 {np.nanmedian(zz):.2f} m（10–90% {np.nanpercentile(zz, 10):.2f}–{np.nanpercentile(zz, 90):.2f}）、"
          f"最近點距離中位 {np.nanmedian(DOBS[on]):.2f} m")

# ---------------- 圖 ----------------
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]   # matplotlib 只認得 .ttc 的第一個名稱（JP），內含繁中字形
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(2, 3, figsize=(20, 12))
tt = np.arange(T + 1) * env.dt
circ = np.linspace(0, 2 * np.pi, 200)
a0 = ax[0, 0]
a0.plot(C[0] + R0 * np.cos(circ), C[1] + R0 * np.sin(circ), "k--", lw=1, label="預定路線 R 2.5 m")
a0.add_patch(plt.Rectangle((C[0] - 0.25, C[1] - 0.25), 0.5, 0.5, color="#b08850", label="箱子（示意）"))
for i in range(N):
    col = "#1e88e5" if dirs[i] < 0 else "#ef6c00"
    a0.plot(P[:, i, 0], P[:, i, 1], color=col, lw=1.2, alpha=0.85)
    a0.plot(P[0, i, 0], P[0, i, 1], "o", color=col, ms=5)
    rr = np.linalg.norm(P[:, i, :2] - C, axis=1)
    ax[0, 1].plot(tt, (rr - R0) * 100, color=col, lw=1, alpha=0.8)
    ax[0, 1].plot(tt, (P[:, i, 2] - H0) * 100, color=col, lw=1, alpha=0.8, ls=":")
    dd = P[:, i, :2] - C
    lk = np.degrees(np.abs(wrap(yaw_of(Q[:, i]) - np.arctan2(-dd[:, 1], -dd[:, 0]))))
    ax[0, 2].plot(tt, lk, color=col, lw=1, alpha=0.8)
    ax[1, 0].plot(ANG[i], SPD_T[i], ".", color=col, ms=2, alpha=0.5)
    ax[1, 1].plot(ANG[i], OB_T[i], ".", color=col, ms=2, alpha=0.5)
a0.plot([], [], color="#1e88e5", label="Task 0 順時針"); a0.plot([], [], color="#ef6c00", label="Task 1 逆時針")
a0.set_aspect("equal"); a0.grid(alpha=0.3); a0.legend(loc="upper right", fontsize=9)
a0.set_title("俯視軌跡（圓點 = 起點；角度 0° = 右邊，逆時針增加）"); a0.set_xlabel("x (m)"); a0.set_ylabel("y (m)")
ax[0, 1].axhline(0, color="k", lw=0.8); ax[0, 1].set_title("半徑誤差（實線）與高度誤差（虛線）"); ax[0, 1].set_xlabel("時間 (s)")
ax[0, 1].set_ylabel("cm"); ax[0, 1].grid(alpha=0.3)
ax[0, 2].set_title("機頭偏離「指向箱子」的角度"); ax[0, 2].set_xlabel("時間 (s)"); ax[0, 2].set_ylabel("度"); ax[0, 2].grid(alpha=0.3)
ax[1, 0].axhline(0.5, color="k", ls="--", lw=1); ax[1, 0].set_title("繞行速度 vs 所在角度（虛線 = 目標 0.5 m/s）")
ax[1, 0].set_xlabel("所在角度 (°)"); ax[1, 0].set_ylabel("m/s"); ax[1, 0].set_xlim(0, 360); ax[1, 0].set_ylim(0, 1.2); ax[1, 0].grid(alpha=0.3)
ax[1, 1].set_title("避障項得分 vs 所在角度（d < 0.95 m 時 +d）"); ax[1, 1].set_xlabel("所在角度 (°)"); ax[1, 1].set_xlim(0, 360)
ax[1, 1].grid(alpha=0.3)
means = [np.nanmean(TERMV[k]) for k in TERMS[1:]]
ax[1, 2].barh([TERM_ZH[k] for k in TERMS[1:]], means, color=["#43a047" if m > 0 else "#e53935" for m in means])
ax[1, 2].axvline(0, color="k", lw=0.8); ax[1, 2].invert_yaxis()
ax[1, 2].set_title(f"每步獎勵拆解（存活 +{env.survive_reward:g} 未畫；平均每步總分 {np.nanmean(RW):.2f}）"); ax[1, 2].grid(alpha=0.3, axis="x")
fig.suptitle(f"{label}　質量推力隨機化 {'開' if args.dr else '關'}、起點擾動 {'開' if args.stochastic_init else '關'}"
             + ("、四元數統一 w≤0" if args.canon_quat else ""), fontsize=14)
fig.tight_layout()
fig.savefig(f"{OUT}/policy_eval_{tag}.png", dpi=100)
print(f"圖 → {OUT}/policy_eval_{tag}.png")
