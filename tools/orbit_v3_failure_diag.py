#!/usr/bin/env python3
"""
v3 繞箱子 policy 的「提早結束」診斷（第 4 步之前；使用者 2026-10-20 問：v3 結尾評估 9 次提早結束，
是不是因為「從 v2 接著訓練、沒有從頭訓練」）。本專案新增（2026-10-20，pro 6000）。不訓練、不改訓練程式。
紀錄：notes/11-orbit-latency-sim.md；交接檔 runs/orbit_latency/HANDOFF.md 第 5-0 節。

做法：建一個 --n 架（預設 128，= 訓練）的 DroneVLAOrbitEnv，env_hyper 用 v3 設定檔
（LATENCY_MODEL = 訓練用的隨機範圍、thrust_ref max_thrust），起點打亂與機體隨機化都開（= 訓練時）。
每個種子：torch.manual_seed(seed) → env.reset()（全部重設，和訓練結尾評估 evaluate_policy 一樣）→ 飛 --steps 步。
同一個種子在每種模式下，機體、延遲參數、起點、任務完全相同（重設在任何 policy 計算之前）。
每架只看第一個回合：提早結束後環境會自動重設、換新參數，之後的不算。

模式（--modes）：
  v3_det   v3 final_policy.pt，部署條件：確定性 μ → tanh → LPF 0.5（第一步用原值）；VAE 用平均值；觀測無雜訊
  v3_obsn  同 v3_det，但觀測雜訊 0.1（= 訓練時；policy 看到的 z、vz、姿態、影像特徵都加雜訊）
  v3_sto   = 訓練結尾的評估（GradNav.run → evaluate_policy）：動作抽樣（rsample，探索雜訊）、VAE 抽樣、觀測雜訊 0.1
  v2_det   v2 final_policy.pt，部署條件
  v3best_det  v3 best_policy.pt（第 400 輪附近），部署條件（--modes 有寫才跑）
  pd       不用 policy 的對照：簡單的高度與水平速度控制器（PX4 定高的預設增益：MPC_Z_P 1、MPC_Z_VEL_P_ACC 4、
           MPC_Z_VEL_I_ACC 2；只知道標稱懸停推力 0.2438），經過同樣的指令混合、延遲、馬達反應。
           用來判斷某組參數是不是「物理上就救不回來」：pd 也失敗 → 範圍或起點太難；pd 沒事、policy 失敗 → policy 的問題。
           這個控制器不轉頭、不繞圈，只維持高度 1.0 m 與水平速度 0（所以只看高度相關的失敗）。
  pd_true  同 pd，但控制器知道這架真正的懸停推力 f_need（PX4 的懸停推力估計收斂後的情況）＝「最好情況」：
           pd_true 也救不回來 → 這組參數／起點在物理上就太難，和怎麼訓練無關。

提早結束的原因（環境的條件，envs/drone_vla_orbit.py calculateReward）：高度 < 0.3 m（low）或 > 3.0 m（high）、
離箱子 < 1.0 m（r_in）或 > 5.0 m（r_out）、角速度 > 15 rad/s（rate）、觀測 NaN（nan）。
重設前的狀態由包住 env.calculateReward 的函式在重設前記下。

用法（pro 6000）：
  ~/anaconda3/envs/droneenv/bin/python ~/drone/tools/orbit_v3_failure_diag.py --out ~/drone/runs/orbit_latency/v3_failures \\
      --seeds 0 1 2 3 --steps 200 --modes v3_det v3_obsn v3_sto v2_det pd
注意（2026-10-20 實測）：不要同時啟動好幾個這個程式——utils/gs_local.py 的 get_gs() 在 repos/grad_nav/ 寫暫存檔
temp_config_resolved.yaml、用完刪掉，同時啟動會 FileNotFoundError；而且一個程式（128 架）顯示卡就用到 90%，同時跑也不會快。
一個程式依序跑多種模式即可。pd 模式不渲染（畫面換成全 0），快很多。
其他選項（2026-10-20 加；不寫 = 上面的行為）：
  --mass-range LO HI、--thrust-range LO HI：機體隨機化的範圍（環境預設 2.95～3.35 kg、111～142.5）；例如只抽重、推力弱的機體
  --extra-ckpt 名稱=路徑：多一個 checkpoint，模式名稱「名稱_det」（部署條件），例如訓練中途的 policy_iter*.pt
  模式名稱加「_latoff」（例如 v3_det_latoff、v2_det_latoff）：這種模式關掉延遲模型（原本的模擬器：推力 = f × max_thrust），
    懸停需要的推力差 = m·g／max_thrust ÷ 0.2438 − 1；延遲、馬達欄位記 NaN
輸出：<out>/per_drone.csv（每架一列：模式、種子、參數、起點、結果）、<out>/summary.json、
     <out>/series_<模式>_s<種子>.npz（每步 z、vz、f、f_eff、y、tw，回合結束後為 NaN）、run log 印到 stdout
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import yaml

ROOT = os.path.expanduser("~/drone")
GN = f"{ROOT}/repos/grad_nav"
CKPTS = {
    "v2": f"{GN}/examples/logs/DroneVLAOrbitEnv/gradnav_MoE/sunny_baseball_field/09-26-2026-17-05-22/final_policy.pt",
    "v3": f"{GN}/examples/logs/DroneVLAOrbitEnv_v3_latency/gradnav_MoE/sunny_baseball_field/10-20-2026-00-47-40/final_policy.pt",
    "v3best": f"{GN}/examples/logs/DroneVLAOrbitEnv_v3_latency/gradnav_MoE/sunny_baseball_field/10-20-2026-00-47-40/best_policy.pt",
}
V3_CFG = "examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v3_latency.yaml"
MODES = {
    "v3_det": dict(ckpt="v3", det=True, vae_mean=True, obs_noise=0.0),
    "v3_obsn": dict(ckpt="v3", det=True, vae_mean=True, obs_noise=0.1),
    "v3_sto": dict(ckpt="v3", det=False, vae_mean=False, obs_noise=0.1),
    "v2_det": dict(ckpt="v2", det=True, vae_mean=True, obs_noise=0.0),
    "v3best_det": dict(ckpt="v3best", det=True, vae_mean=True, obs_noise=0.0),
    "pd": dict(ckpt=None, obs_noise=0.0, pd_true_hover=False),
    "pd_true": dict(ckpt=None, obs_noise=0.0, pd_true_hover=True),
}

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", default=V3_CFG)
ap.add_argument("--modes", nargs="+", default=["v3_det", "v3_obsn", "v3_sto", "v2_det", "pd"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--out", required=True)
ap.add_argument("--mass-range", nargs=2, type=float, default=None)
ap.add_argument("--thrust-range", nargs=2, type=float, default=None)
ap.add_argument("--extra-ckpt", nargs="+", default=[], help="名稱=checkpoint 路徑；模式名稱 = 名稱_det")
a = ap.parse_args()
for x in a.extra_ckpt:
    name, path = x.split("=", 1)
    CKPTS[name] = os.path.abspath(os.path.expanduser(path))
    MODES[f"{name}_det"] = dict(ckpt=name, det=True, vae_mean=True, obs_noise=0.0)
for m in list(a.modes):
    if m.endswith("_latoff") and m[:-7] in MODES:
        MODES[m] = dict(MODES[m[:-7]], lat_off=True)
OUT = os.path.abspath(os.path.expanduser(a.out))
os.makedirs(OUT, exist_ok=True)
for m in a.modes:
    if m not in MODES:
        raise SystemExit(f"不認得的模式 {m}（可用：{list(MODES)}）")

sys.path.insert(0, GN)
os.chdir(GN)
import envs  # noqa: E402
import models.actor_vla_moe  # noqa: E402,F401
import models.critic_vla_mlp  # noqa: E402,F401
from utils.hist_obs_buffer import ObsHistBuffer  # noqa: E402
from utils import torch_utils as tu  # noqa: E402

cfg = yaml.safe_load(open(a.cfg))
dev = "cuda:0"
N, T = a.n, a.steps
env_hyper = dict(cfg["params"]["env_hyper"])
lat_cfg = env_hyper.get("LATENCY_MODEL", {})
assert lat_cfg.get("enabled") is True and lat_cfg.get("thrust_ref") == "max_thrust", "要用 v3 的延遲設定"
env = envs.DroneVLAOrbitEnv(render=False, device=dev, num_envs=N, seed=0, episode_length=cfg["params"]["diff_env"]["episode_length"],
                            no_grad=True, stochastic_init=True,
                            MM_caching_frequency=cfg["params"]["diff_env"]["MM_caching_frequency"],
                            map_name=cfg["params"]["config"]["map_name"], eval_task_id=0, env_hyper=env_hyper)
env.domain_randomization = True                      # = 訓練（GradNav.__init__ 依 config.domain_randomization 設定）
if a.mass_range:
    env.min_mass, env.mass_range = a.mass_range[0], a.mass_range[1] - a.mass_range[0]
if a.thrust_range:
    env.min_thrust, env.thrust_range = a.thrust_range[0], a.thrust_range[1] - a.thrust_range[0]
print(f"機體隨機化：質量 {env.min_mass:.2f}～{env.min_mass + env.mass_range:.2f} kg、max_thrust {env.min_thrust:.1f}～{env.min_thrust + env.thrust_range:.1f}")
torch.set_float32_matmul_precision("highest")         # 部署條件用完整 FP32（訓練時 TF32；這裡不追求逐位相同）
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
CL = env.cmd_latency
CL.record = True
G = 9.81
F_NOM, T_HOVER_PROG, P_PROG = CL.f_hover_prog, CL.t_hover_prog, CL.p_prog

CK = {}
for m in a.modes:
    k = MODES[m]["ckpt"]
    if k and k not in CK:
        ck = torch.load(CKPTS[k], map_location=dev, weights_only=False)
        for x in (ck[0], ck[4]):
            x.eval()
        CK[k] = ck
        print(f"policy {k}: {CKPTS[k]}；actor std = {torch.exp(ck[0].logstd).detach().cpu().numpy().round(4).tolist()}")

# ---------------- 在重設之前記下每架的狀態（step() 裡 calculateReward 之後、reset 之前）
SNAP = {}
_orig_cr = env.calculateReward


def _cr_wrap():
    _orig_cr()
    SNAP["pos"] = env._rw_pos.detach().clone()
    SNAP["vel"] = env._rw_vel.detach().clone()
    SNAP["quat"] = env._rw_quat.detach().clone()
    SNAP["w"] = env.privilege_obs_buf[:, 13:16].detach().clone()
    SNAP["cmd"] = env.actions.detach().clone()
    SNAP["nan"] = ~((~torch.isnan(env.obs_buf) & ~torch.isinf(env.obs_buf)).all(dim=1))
    SNAP["reset"] = env.reset_buf.detach().clone()
    SNAP["jit"] = (CL.cmd_delay[:, 0] - CL.d_base).detach().clone() if env.cmd_latency is not None \
        else torch.full_like(env.reset_buf, float("nan"), dtype=torch.float32)


env.calculateReward = _cr_wrap

# pd 模式不看畫面：3DGS 渲染換成同形狀的全 0（第一次照常渲染一次取形狀），省下大部分時間。policy 模式照常渲染。
_real_render = env.gs.render
_dummy = {}


def _blank_render(pose):
    if "d" not in _dummy:
        d, im = _real_render(pose)
        _dummy["d"], _dummy["im"] = torch.zeros_like(d), torch.zeros_like(im)
    return _dummy["d"], _dummy["im"]


def tilt_deg(q):
    return torch.rad2deg(torch.acos(torch.clamp(1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2), -1.0, 1.0)))


def u_of_f(f):
    return torch.clamp(T_HOVER_PROG * (f.clamp(min=1e-6) / F_NOM) ** (1.0 / P_PROG), 0.0, 1.0)


# ---------------- 對照控制器（pd 模式）
PD = dict(kz=1.0, vz_max=1.0, kv=4.0, ki=2.0, i_max=3.0, kvh=1.5, ah_max=1.7, katt=3.0)


def pd_action(state):
    """回傳 [-1,1] 的動作（policy 的動作空間），反推環境的指令混合（0.70／0.62 混兩步前的指令），讓混合後就是想要的指令。"""
    q = env.state_joint_q[:, 3:7]
    z, vz, vxy = env.state_joint_q[:, 2], env.state_joint_qd[:, 5], env.state_joint_qd[:, 3:5]
    v_sp = torch.clamp(PD["kz"] * (env.orbit_height - z), -PD["vz_max"], PD["vz_max"])
    e = v_sp - vz
    state["i"] = torch.clamp(state["i"] + PD["ki"] * e * env.dt, -PD["i_max"], PD["i_max"])
    az = PD["kv"] * e + state["i"]
    axy = -PD["kvh"] * vxy
    nh = torch.norm(axy, dim=1, keepdim=True).clamp(min=1e-9)
    axy = axy * torch.clamp(PD["ah_max"] / nh, max=1.0)
    A = torch.cat([axy, (G + az).unsqueeze(1)], dim=1)                    # 想要的加速度＋重力（世界座標）
    t_cur = tu.quat_rotate(q, env.z_unit_tensor)                          # 機體 z 軸（推力方向）在世界座標
    f_tgt = torch.clamp(state["f_hover"] * (A * t_cur).sum(1) / G, 0.0, 0.5)   # pd：標稱 0.2438；pd_true：這架的 f_need
    t_des = A / torch.norm(A, dim=1, keepdim=True)
    err_body = tu.quat_rotate_inverse(q, torch.cross(t_cur, t_des, dim=1))  # 傾斜誤差（機體座標）
    w_tgt = torch.stack([PD["katt"] * err_body[:, 0], PD["katt"] * err_body[:, 1], torch.zeros_like(z)], 1).clamp(-0.5, 0.5)
    prev = env.prev_actions                                                # 混合用的是兩步前的指令（k−2）
    a_r = ((w_tgt - (1 - env.br_delay_factor) * prev[:, 0:3]) / (env.br_delay_factor * 0.5)).clamp(-1, 1)
    a_t = ((f_tgt - (1 - env.thrust_delay_factor) * prev[:, 3]) / (env.thrust_delay_factor * 0.25) - 1).clamp(-1, 1)
    return torch.cat([a_r, a_t.unsqueeze(1)], dim=1)


def extrema(t, v, thr=0.1, hyst=0.05):
    out, sign, best = [], 0, None
    for ti, vi in zip(t, v):
        s = 1 if vi > hyst else (-1 if vi < -hyst else 0)
        if s != 0 and s != sign:
            if best is not None and abs(best[1]) >= thr:
                out.append(best)
            sign, best = s, (ti, vi)
        elif s == sign and s != 0 and abs(vi) > abs(best[1]):
            best = (ti, vi)
    if best is not None and abs(best[1]) >= thr:
        out.append(best)
    return out


def run(mode, seed):
    M = MODES[mode]
    pol = M["ckpt"] is not None
    if pol:
        ck = CK[M["ckpt"]]
        actor, obs_rms, vae = ck[0], ck[3], ck[4]
        env.visual_net = ck[5]
        env.vlm.img_proj, env.vlm.txt_proj, env.vlm.fc = ck[6], ck[7], ck[8]
    env.obs_noise_level = M["obs_noise"]
    env.gs.render = _real_render if pol else _blank_render
    env.obs_hist_buf = ObsHistBuffer(batch_size=N, vector_dim=env.num_latent_obs, buffer_size=env.num_history, device=dev)
    lat_off = bool(M.get("lat_off"))
    env.cmd_latency = None if lat_off else CL           # _latoff：原本的模擬器（step() 走 run_simulation）
    torch.manual_seed(seed)
    with torch.no_grad():
        obs, vlm = env.reset()
        obs, vlm = obs.clone(), vlm.clone()
        # ---- 回合開始時每架的參數與起點
        m_, S_ = env.mass.clone(), env.max_thrust.clone()
        ratio = m_ * G / (S_ * F_NOM)                                     # 這架懸停推力 / 標稱機體的懸停推力（同 f 時）
        P = dict(task=env.orbit_dir.clone(), mass=m_, max_thrust=S_, hover_frac=m_ * G / S_,
                 inertia_x=env.inertia[:, 0, 0].clone(), inertia_y=env.inertia[:, 1, 1].clone(), inertia_z=env.inertia[:, 2, 2].clone(),
                 d_ms=CL.d_base * 1000, tau_up_ms=CL.tau_up * 1000, tau_dn_ms=CL.tau_dn * 1000, p_real=CL.p_real.clone(),
                 u_hover=CL.u_hover.clone(), y_hover=CL.y.clone())
        # 穩態懸停所需的 f（機上程式的換算 p_prog 之後）與最大推力/重量
        P["f_need"] = F_NOM * ((P["u_hover"] / T_HOVER_PROG) * ratio ** (1.0 / P["p_real"])) ** P_PROG
        if lat_off:                                                       # 原本的模型：推力 = f × max_thrust
            P["f_need"] = m_ * G / S_
            nan = torch.full_like(m_, float("nan"))
            P.update(d_ms=nan, tau_up_ms=nan, tau_dn_ms=nan, p_real=nan, u_hover=nan, y_hover=nan)
        P["f_need_pct"] = (P["f_need"] / F_NOM - 1) * 100
        f_need_t = P["f_need"].clone()
        f0 = env.actions[:, 3].clone()
        P["f0"] = f0
        if lat_off:
            P["tw_max"] = 0.5 * S_ / (m_ * G)                             # f 最大 0.5
            P["f0_tw"] = f0 * S_ / (m_ * G)
        else:
            P["tw_max"] = (1.0 / P["y_hover"]).clamp(min=1.0) ** P["p_real"]
            P["f0_tw"] = (u_of_f(f0) / P["u_hover"]) ** P["p_real"] / ratio     # 起始指令穩態給的推力/重量
        P["f_prev0"] = env.prev_actions[:, 3].clone()
        q0 = env.state_joint_q[:, 3:7]
        P.update(z0=env.state_joint_q[:, 2].clone(), vz0=env.state_joint_qd[:, 5].clone(),
                 vh0=torch.norm(env.state_joint_qd[:, 3:5], dim=1), tilt0_deg=tilt_deg(q0),
                 w0=torch.norm(env.state_joint_qd[:, 0:3], dim=1),
                 r0=torch.norm(env.state_joint_q[:, 0:2] - env.orbit_center, dim=1))
        P = {k: v.detach().float().cpu().numpy() for k, v in P.items()}
        hist = torch.zeros(N, env.num_obs * env.num_history, device=dev)
        lpf = None
        pd_state = dict(i=torch.zeros(N, device=dev), f_hover=(f_need_t if M.get("pd_true_hover") else F_NOM))
        alive = np.ones(N, dtype=bool)
        R = {k: np.full((T + 1, N), np.nan, dtype=np.float32) for k in ("z", "vz", "f", "f_eff", "y", "tw", "tilt", "r")}
        R["z"][0], R["vz"][0], R["f"][0] = P["z0"], P["vz0"], P["f0"]
        R["tilt"][0], R["r"][0] = P["tilt0_deg"], P["r0"]
        steps = np.full(N, T)
        reason = np.array([""] * N, dtype=object)
        fail_state = {}
        jit_sum = np.zeros(N)
        t0 = time.time()
        for k in range(T):
            if pol:
                mu, _, _, _ = actor(obs_rms.normalize(obs), vlm, deterministic=M["det"])
                act = torch.tanh(mu)
                lpf = act.clone() if lpf is None else 0.5 * act + 0.5 * lpf
                zl = vae.encode(hist)[0] if M["vae_mean"] else vae(hist)[0]
                a_in = lpf
            else:
                a_in = pd_action(pd_state)
                zl = torch.zeros(N, env.num_latent, device=dev)
            obs, priv, hist, _, rew, done, vlm, _ = env.step(a_in, zl)
            obs, vlm, hist = obs.clone(), vlm.clone(), hist.clone()
            S = {kk: v.cpu().numpy() for kk, v in SNAP.items()}
            if lat_off:
                L = dict(f_eff=S["cmd"][:, 3], y=np.full(N, np.nan, dtype=np.float32),
                         thrust_over_weight=S["cmd"][:, 3] * P["max_thrust"] / (P["mass"] * G))
            else:
                L = {kk: v.cpu().numpy() for kk, v in CL.last.items()}
            live = alive.copy()
            R["z"][k + 1, live] = S["pos"][live, 2]
            R["vz"][k + 1, live] = S["vel"][live, 2]
            R["f"][k + 1, live] = S["cmd"][live, 3]
            R["f_eff"][k + 1, live] = L["f_eff"][live]
            R["y"][k + 1, live] = L["y"][live]
            R["tw"][k + 1, live] = L["thrust_over_weight"][live]
            qq = torch.as_tensor(S["quat"])
            R["tilt"][k + 1, live] = tilt_deg(qq).numpy()[live]
            rr = np.linalg.norm(S["pos"][:, 0:2] - env.orbit_center.cpu().numpy(), axis=1)
            R["r"][k + 1, live] = rr[live]
            jit_sum[live] += S["jit"][live]
            ended = live & (S["reset"] > 0)
            for i in np.nonzero(ended)[0]:
                z_, r_, w_ = S["pos"][i, 2], rr[i], float(np.linalg.norm(S["w"][i]))
                why = []
                if z_ < env.min_height:
                    why.append("low")
                if z_ > env.max_height:
                    why.append("high")
                if r_ < env.min_radius:
                    why.append("r_in")
                if r_ > env.max_radius:
                    why.append("r_out")
                if w_ > env.body_rate_threshold:
                    why.append("rate")
                if S["nan"][i]:
                    why.append("nan")
                if not why:
                    why.append("timeout" if k + 1 >= env.episode_length else "other")
                reason[i] = "+".join(why)
                steps[i] = k + 1
                fail_state[int(i)] = dict(z=float(z_), vz=float(S["vel"][i, 2]), r=float(r_), w=w_,
                                          tilt=float(R["tilt"][k + 1, i]), f=float(S["cmd"][i, 3]))
            alive &= ~ended
            if not alive.any():
                break
        el = time.time() - t0
    tt = np.arange(T + 1) * env.dt
    rows = []
    for i in range(N):
        n_ok = int(steps[i]) + 1
        vz = R["vz"][:n_ok, i]
        ex = extrema(tt[:n_ok], vz)
        grow = [abs(ex[j + 1][1]) / abs(ex[j][1]) for j in range(min(len(ex), 6) - 1)]
        after1 = vz[tt[:n_ok] >= 1.0]
        row = dict(mode=mode, seed=seed, env=i, **{kk: float(v[i]) for kk, v in P.items()},
                   steps=int(steps[i]), t_end=round(float(steps[i]) * env.dt, 2), ended_early=bool(reason[i] not in ("", "timeout")),
                   reason=reason[i], jit_mean_ms=float(jit_sum[i] / max(int(steps[i]), 1) * 1000),
                   vz_absmax=float(np.nanmax(np.abs(vz))), vz_absmax_3s=float(np.nanmax(np.abs(vz[tt[:n_ok] <= 3.0]))),
                   z_min=float(np.nanmin(R["z"][:n_ok, i])), z_max=float(np.nanmax(R["z"][:n_ok, i])),
                   frac_in_03_after1s=float(np.mean(np.abs(after1) <= 0.3)) if len(after1) else float("nan"),
                   n_extrema=len(ex), growth_median=float(np.median(grow)) if grow else float("nan"),
                   period_s=float(np.median([2 * (ex[j + 1][0] - ex[j][0]) for j in range(min(len(ex), 6) - 1)])) if len(ex) > 1 else float("nan"),
                   tw_min=float(np.nanmin(R["tw"][1:n_ok, i])) if n_ok > 1 else float("nan"),
                   tw_max_used=float(np.nanmax(R["tw"][1:n_ok, i])) if n_ok > 1 else float("nan"))
        for kk, v in fail_state.get(i, {}).items():
            row[f"fail_{kk}"] = v
        rows.append(row)
    np.savez_compressed(os.path.join(OUT, f"series_{mode}_s{seed}.npz"), t=tt, **R)
    nf = sum(r["ended_early"] for r in rows)
    print(f"== {mode} 種子 {seed}：{N} 架 × {T} 步（{el:.0f} s）；提早結束 {nf} 架"
          + (f"：{sorted(set(r['reason'] for r in rows if r['ended_early']))}" if nf else ""), flush=True)
    for r in rows:
        if r["ended_early"]:
            print(f"   台{r['env']:3d} {r['t_end']:5.2f}s {r['reason']:6s} d {r['d_ms']:5.1f}ms τ {r['tau_up_ms']:4.1f}/{r['tau_dn_ms']:5.1f} "
                  f"p {r['p_real']:.2f} u_h {r['u_hover']:.3f} m {r['mass']:.2f} S {r['max_thrust']:.1f} 懸停需 {r['f_need_pct']:+5.1f}% "
                  f"T/W最大 {r['tw_max']:.2f} 起始指令 T/W {r['f0_tw']:.2f} z0 {r['z0']:.2f} vz0 {r['vz0']:+.2f} 傾斜0 {r['tilt0_deg']:.1f}° "
                  f"|vz|max {r['vz_absmax']:.2f}", flush=True)
    return rows, el


all_rows, walls = [], {}
for seed in a.seeds:
    for mode in a.modes:
        rows, el = run(mode, seed)
        all_rows += rows
        walls[f"{mode}_s{seed}"] = round(el, 1)
keys = []
for r in all_rows:
    for kk in r:
        if kk not in keys:
            keys.append(kk)
with open(os.path.join(OUT, "per_drone.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    for r in all_rows:
        w.writerow(r)
summ = {}
for mode in a.modes:
    rr = [r for r in all_rows if r["mode"] == mode]
    nf = [r for r in rr if r["ended_early"]]
    summ[mode] = dict(n=len(rr), n_fail=len(nf), reasons={x: sum(r["reason"] == x for r in nf) for x in sorted(set(r["reason"] for r in nf))},
                      t_end_fail=sorted(round(r["t_end"], 2) for r in nf),
                      frac_in_03_after1s_mean=float(np.nanmean([r["frac_in_03_after1s"] for r in rr])),
                      vz_absmax_median=float(np.median([r["vz_absmax"] for r in rr])))
json.dump(dict(cfg=a.cfg, ckpts={k: CKPTS[k] for k in CK}, n=N, steps=T, seeds=a.seeds, modes=a.modes, pd_gains=PD,
               mass_range=[env.min_mass, env.min_mass + env.mass_range], thrust_range=[env.min_thrust, env.min_thrust + env.thrust_range],
               wall_s=walls, summary=summ), open(os.path.join(OUT, "summary.json"), "w"), ensure_ascii=False, indent=1)
print("\n總結（每種模式 = 種子數 × 架數 個回合，只看第一個回合）")
for mode, s in summ.items():
    print(f"  {mode:10s} 提早結束 {s['n_fail']:3d}/{s['n']}  原因 {s['reasons']}  時間 {s['t_end_fail'][:12]}"
          f"  1 s 後 |vz|≤0.3 的時間 {s['frac_in_03_after1s_mean'] * 100:.1f}%")
print(f"CSV → {os.path.join(OUT, 'per_drone.csv')}\nJSON → {os.path.join(OUT, 'summary.json')}")
