#!/usr/bin/env python3
"""
v4 訓練前的探路實驗（2026-10-29，pro 6000）：不訓練，直接拿 v3 第 150 輪（it150）測兩個「部署端」改法的效果。
本專案新增。不改訓練程式（積分器用 monkeypatch 加在這個程式裡）。

  1. 高度積分器：混合後的推力指令再加 f_I；每步 f_I += k_I·dt·(H − z)，限 ±--fmax，總推力限 0～0.5。
     policy 觀測裡的動作不含 f_I（和沒有積分器時一樣）。--freeze 秒之前不累加。
  2. 暖開頭：VAE 歷史一開始放 5 份當下的觀測（原本全 0），LPF 一開始放懸停動作
     （原本第一步直接用 policy 原值）。對應機上 orbit_runtime.py 的 reset()。

同一次執行放 G 組 × 2n 架：每組的機體、起點、任務完全相同（複製第 0 組後重建 QuadrotorSimulator），
只差上面兩項 → 組和組可以直接比。旋翼雜訊與延遲抖動每架各自抽，組間有少許差異。
條件 = tools/orbit_v3_accept.py 的 deploy：確定性 μ → tanh → LPF 0.5；VAE 平均值；觀測無雜訊；FP32。
指標（每架；只算提前結束之前；穩態 = 2 秒後）與通過標準也和 orbit_v3_accept.py 相同。

用法（pro 6000）：
  ~/anaconda3/envs/droneenv/bin/python ~/drone/tools/orbit_v4_probe.py --out ~/drone/runs/orbit_latency/probe_v4_<時間>
  組的寫法 名稱:k_I:暖開頭(0/1)，例如 --groups base:0:0 I10:0.10:0 warmI10:0.10:1
  多個存檔一起比：--policies a=<路徑> b=<路徑> --groups A:0:1:a B:0:1:b（影像與 VLM 部分要相同；v2、v3 的都相同）
  v4（設定檔內建積分器與開頭方式）：--cfg examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v4_integrator.yaml，組的 k_I 用 0、暖開頭用 1
輸出：<out>/probe.json（每架與每組）、<out>/probe_table.txt、<out>/series_<設定>.npz
"""
import argparse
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
V3DIR = f"{GN}/examples/logs/DroneVLAOrbitEnv_v3_latency/gradnav_MoE/sunny_baseball_field/10-20-2026-00-47-40"
CKPTS = {"it150": f"{V3DIR}/policy_iter150_reward4235.914.pt", "v3": f"{V3DIR}/final_policy.pt"}
V3_CFG = "examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v3_latency.yaml"
# 設定和 tools/orbit_v3_accept.py 完全相同
BASE = dict(enabled=True, delay=True, motor=True, p_prog=1.3, t_hover_prog=0.65, f_hover_prog=0.2438,
            thrust_ref="max_thrust", hist_len=6, hold_start_s=0.0)
MID = dict(BASE, delay_ms=65.0, jitter_ms=[0.0, 30.0], tau_up_ms=32.5, tau_dn_ms=115.0, p_real=1.35, u_hover=0.655)
SETTINGS = {
    "off": None,
    "fix1019": dict(BASE, delay_ms=55.0, jitter_ms=0.0, tau_up_ms=30.0, tau_dn_ms=100.0, p_real=1.3, u_hover=0.65),
    "mid": MID,
    "d30": dict(MID, delay_ms=30.0, jitter_ms=0.0),
    "d100": dict(MID, delay_ms=100.0),
    "tdn50": dict(MID, tau_dn_ms=50.0),
    "tdn180": dict(MID, tau_dn_ms=180.0),
    "p1.1": dict(MID, p_real=1.1),
    "p1.6": dict(MID, p_real=1.6),
    # 2026-10-30：PX4 從位置控制換成角速度控制要 0.22～0.49 s（10/19 實飛，知識庫 offboard-flight-procedure「10/19 現場」），
    # 這段時間 policy 的指令沒生效、飛機被停在原地。延遲模型的 hold_start_s：開頭幾秒角速度 0、油門 = 懸停（v3、v4 訓練時是 0）
    "fix1019_h05": dict(BASE, delay_ms=55.0, jitter_ms=0.0, tau_up_ms=30.0, tau_dn_ms=100.0, p_real=1.3, u_hover=0.65, hold_start_s=0.5),
    "mid_h05": dict(MID, hold_start_s=0.5),
    "d100_h05": dict(MID, delay_ms=100.0, hold_start_s=0.5),
    # 壓力測試（只當參考，不在通過標準裡；和 orbit_v3_accept.py 相同）
    "hard": dict(MID, delay_ms=100.0, tau_up_ms=50.0, tau_dn_ms=180.0, p_real=1.6),
    "weak": dict(MID, delay_ms=100.0, tau_up_ms=50.0, tau_dn_ms=180.0, p_real=1.1, u_hover=0.69),
}
F_HOVER = 0.2438                         # 部署包 meta 的 hover_thrust_frac（機上的起始推力指令）

ap = argparse.ArgumentParser()
ap.add_argument("--policy", default="it150", help=f"名稱（{list(CKPTS)}）或 checkpoint 路徑")
ap.add_argument("--policies", nargs="+", default=None,
                help="多個存檔一起比（2026-10-29 加）：名稱=路徑（或 CKPTS 的名稱）；組寫成 名稱:k_I:暖開頭:policy 名稱。"
                     "影像與 VLM 部分（存檔第 5～8 項，從沒被訓練）要完全相同，不然停下")
ap.add_argument("--cfg", default=V3_CFG, help="環境設定（env_hyper 去掉 LATENCY_MODEL；v4 設定檔內建 HEIGHT_INTEGRATOR、"
                                             "ORBIT_START_MODE 時，組要用 k_I 0、暖開頭和 ORBIT_START_MODE 一致）")
ap.add_argument("--settings", nargs="+", default=["off", "fix1019", "mid", "d100", "tdn180"])
ap.add_argument("--groups", nargs="+", default=["base:0:0", "I05:0.05:0", "I10:0.10:0", "I20:0.20:0", "warm:0:1", "warmI10:0.10:1"])
ap.add_argument("--fmax", type=float, default=0.06, help="積分器 |f_I| 上限（懸停 0.2438 的約 25%）")
ap.add_argument("--freeze", type=float, default=0.0, help="開頭幾秒積分器不累加")
ap.add_argument("--eclip", type=float, default=0.0, help="累加前把 H − z 限制在 ±eclip（0 = 不限制）")
ap.add_argument("--n", type=int, default=8, help="每組每個方向幾架")
ap.add_argument("--steps", type=int, default=700)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-dr", action="store_true", help="質量推力不隨機（標稱機體）")
ap.add_argument("--no-stochastic-init", action="store_true", help="起點不擾動（從懸停開始；notes/11 §8 的 fix1019 不振盪檢查用）")
ap.add_argument("--out", required=True)
a = ap.parse_args()
OUT = os.path.abspath(os.path.expanduser(a.out))
os.makedirs(OUT, exist_ok=True)
for s in a.settings:
    if s not in SETTINGS:
        raise SystemExit(f"不認得的設定 {s}（可用：{list(SETTINGS)}）")
POLS = {}
if a.policies:
    for p in a.policies:
        pname, _, path = p.partition("=")
        POLS[pname] = os.path.abspath(os.path.expanduser(path)) if path else CKPTS[pname]
else:
    POLS[a.policy if a.policy in CKPTS else "policy"] = CKPTS.get(a.policy, os.path.abspath(os.path.expanduser(a.policy)))
GROUPS = []
GPOL = []                                # 每組用的 policy 名稱（GROUPS 維持 (名稱, k_I, 暖開頭) 三項）
for g in a.groups:
    parts = g.split(":")
    name, k, w = parts[0], parts[1], parts[2]
    pol = parts[3] if len(parts) > 3 else next(iter(POLS))
    if pol not in POLS:
        raise SystemExit(f"組 {g} 的 policy {pol} 不在 --policies（{list(POLS)}）")
    GROUPS.append((name, float(k), w == "1"))
    GPOL.append(pol)
CKPT = POLS[GPOL[0]]

sys.path.insert(0, GN)
os.chdir(GN)
import envs  # noqa: E402
import models.actor_vla_moe  # noqa: E402,F401
import models.critic_vla_mlp  # noqa: E402,F401
from envs.assets.command_latency import CommandLatency  # noqa: E402
from envs.assets.quadrotor_dynamics_advanced import QuadrotorSimulator  # noqa: E402
from utils.hist_obs_buffer import ObsHistBuffer  # noqa: E402

cfg3 = yaml.safe_load(open(a.cfg))
eh = dict(cfg3["params"]["env_hyper"])
eh.pop("LATENCY_MODEL", None)
if eh.get("HEIGHT_INTEGRATOR", {}).get("enabled", False) is True and any(k > 0 for _, k, _ in GROUPS):
    raise SystemExit("設定檔已內建高度積分器：組的 k_I 要是 0，不然會加兩次")
_sm = eh.get("ORBIT_START_MODE", "upstream")
if _sm != "upstream" and any(w != (_sm == "deploy_warm") for _, _, w in GROUPS):
    raise SystemExit(f"設定檔 ORBIT_START_MODE = {_sm}：每組的暖開頭要是 {'1' if _sm == 'deploy_warm' else '0'}")
print(f"環境設定 {a.cfg}：HEIGHT_INTEGRATOR {eh.get('HEIGHT_INTEGRATOR')}、ORBIT_START_MODE {_sm}")
dev = "cuda:0"
n2, G = 2 * a.n, len(GROUPS)
N, T = n2 * G, a.steps
env = envs.DroneVLAOrbitEnv(render=False, device=dev, num_envs=N, seed=a.seed, episode_length=700, no_grad=True,
                            stochastic_init=not a.no_stochastic_init,
                            MM_caching_frequency=cfg3["params"]["diff_env"]["MM_caching_frequency"],
                            map_name=cfg3["params"]["config"]["map_name"], eval_task_id=0, env_hyper=eh)
env.domain_randomization = not a.no_dr
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
C_np = env.orbit_center.cpu().numpy()
R0, H0, DT = env.orbit_radius, env.orbit_height, env.dt
WARM_STEPS = 40
CK = {}
for pname in dict.fromkeys(GPOL):
    ck = torch.load(POLS[pname], map_location=dev, weights_only=False)
    for x in (ck[0], ck[4]):
        x.eval()
    CK[pname] = ck
    print(f"policy {pname}: {POLS[pname]}")
ref = CK[GPOL[0]]
for pname, ck in CK.items():          # 影像與 VLM 部分由環境共用：每個存檔都要和第一個完全相同
    for j in (5, 6, 7, 8):
        s1, s2 = ck[j].state_dict(), ref[j].state_dict()
        if s1.keys() != s2.keys() or any(not torch.equal(s1[q], s2[q]) for q in s1):
            raise SystemExit(f"{pname} 的存檔第 {j} 項和 {GPOL[0]} 不同，不能放在同一次執行")
env.visual_net = ref[5]
env.vlm.img_proj, env.vlm.txt_proj, env.vlm.fc = ref[6], ref[7], ref[8]

KI = torch.tensor([k for _, k, _ in GROUPS for _ in range(n2)], device=dev)
WARM = torch.tensor([w for _, _, w in GROUPS for _ in range(n2)], device=dev)
A_HOVER = torch.tensor([0.0, 0.0, 0.0, F_HOVER / 0.25 - 1.0], device=dev)   # 混合後推力 = 0.2438 的動作
SRC = torch.arange(n2, device=dev).repeat(G)
ALL = torch.arange(N, device=dev)
PIDX = {pname: torch.tensor([i for i in range(N) if GPOL[i // n2] == pname], device=dev) for pname in CK}

# ---- 積分器：混合後的推力指令（env.step 存進 self.actions 之後、進物理之前）加 f_I。env._probe_fI = None 時不動
_orig_sim = CommandLatency.simulate
_orig_run = QuadrotorSimulator.run_simulation


def _sim(self, quad, position, velocity, orientation, angular_velocity, command, step_count):
    fI = getattr(env, "_probe_fI", None)
    if fI is not None:
        command = command.clone()                  # 不可原地改：command 就是 env.actions（觀測用）
        command[:, 3] = (command[:, 3] + fI).clamp(0.0, 0.5)
    return _orig_sim(self, quad, position, velocity, orientation, angular_velocity, command, step_count)


def _run(self, position, velocity, orientation, angular_velocity, control_input):
    fI = getattr(env, "_probe_fI", None)
    if fI is not None:
        br, th = control_input
        control_input = (br, (th + fI).clamp(0.0, 0.5))
    return _orig_run(self, position, velocity, orientation, angular_velocity, control_input)


CommandLatency.simulate = _sim
QuadrotorSimulator.run_simulation = _run

SNAP = {}
_orig_cr = env.calculateReward


def _cr_wrap():
    _orig_cr()
    SNAP["pos"] = env._rw_pos.detach().clone()
    SNAP["vel"] = env._rw_vel.detach().clone()
    SNAP["quat"] = env._rw_quat.detach().clone()
    SNAP["w"] = env.privilege_obs_buf[:, 13:16].detach().clone()
    SNAP["cmd"] = env.actions.detach().clone()
    SNAP["reset"] = env.reset_buf.detach().clone()


env.calculateReward = _cr_wrap


def replicate():
    """第 0 組的機體、起點、起始動作複製到每一組，再用複製後的質量／慣量／max_thrust 重建模擬器。"""
    for name in ("mass", "max_thrust", "hover_thrust"):
        t = getattr(env, name)
        t.copy_(t[SRC].clone())
    env.inertia.copy_(env.inertia[SRC].clone())
    env.quad_dynamics = QuadrotorSimulator(
        mass=env.mass, inertia=env.inertia, link_length=0.30,
        Kp=torch.tensor(env.init_kp, device=dev).unsqueeze(0).repeat(N, 1),
        Kd=torch.tensor(env.init_kd, device=dev).unsqueeze(0).repeat(N, 1),
        freq=200.0, max_thrust=env.max_thrust, total_time=env.sim_dt, rotor_noise_std=0.01, br_noise_std=0.01)
    for name in ("state_joint_q", "state_joint_qd", "state_joint_qdd", "actions", "prev_actions", "prev_prev_actions",
                 "prev_lin_vel"):
        setattr(env, name, getattr(env, name)[SRC].clone())


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def yaw_of(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


def run(setting):
    lat = SETTINGS[setting]
    env.obs_noise_level = 0.0
    env.obs_hist_buf = ObsHistBuffer(batch_size=N, vector_dim=env.num_latent_obs, buffer_size=env.num_history, device=dev)
    env._probe_fI = None
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    env.cmd_latency = None if lat is None else CommandLatency(lat, N, dev, env.dt, env.start_joint_q, quad=env.quad_dynamics)
    if env.cmd_latency is not None:
        env.cmd_latency.record = True
    with torch.no_grad():
        env.reset()
        replicate()
        names = list(env.task_table.keys())
        env.task_list = ([names[0]] * a.n + [names[1]] * a.n) * G
        env.orbit_dir = torch.tensor([env.task_table[s] for s in env.task_list], device=dev)
        if env.cmd_latency is not None:
            env.cmd_latency.reset(ALL, env.actions, env.prev_actions, quad=env.quad_dynamics)   # 油門狀態 = 複製後機體的懸停
        env.calculateObservations()
        # 暖開頭：VAE 歷史放 5 份當下的觀測
        buf = env.obs_hist_buf.buffer.clone()
        buf[WARM] = env.vae_obs_buf[WARM].unsqueeze(1).repeat(1, env.num_history, 1)
        env.obs_hist_buf.buffer = buf
        hist = env.obs_hist_buf.get_concatenated().clone()
        dirs = env.orbit_dir.cpu().numpy().copy()
        mass, thr = env.mass.cpu().numpy().copy(), env.max_thrust.cpu().numpy().copy()
        assert np.allclose(mass.reshape(G, n2), mass[:n2]) and np.allclose(thr.reshape(G, n2), thr[:n2]), "複製機體失敗"
        obs, vlm = env.obs_buf.clone(), env.vlm_feature.clone()
        lpf = None
        fI = torch.zeros(N, device=dev)
        alive = np.ones(N, dtype=bool)
        Pp = np.full((T + 1, N, 3), np.nan); Vv = np.full((T + 1, N, 3), np.nan); Qq = np.full((T + 1, N, 4), np.nan)
        F = np.full((T + 1, N), np.nan); FE = np.full((T + 1, N), np.nan); FI = np.full((T + 1, N), np.nan)
        Pp[0] = env.state_joint_q[:, 0:3].cpu().numpy(); Vv[0] = env.state_joint_qd[:, 3:6].cpu().numpy()
        Qq[0] = env.state_joint_q[:, 3:7].cpu().numpy(); F[0] = env.actions[:, 3].cpu().numpy(); FI[0] = 0.0
        end_step = np.full(N, T)
        end_reason = [""] * N
        t0 = time.time()
        for k in range(T):
            mu = torch.empty(N, env.num_actions, device=dev)
            zl = torch.empty(N, env.num_latent, device=dev)
            for pname, idx in PIDX.items():             # 每組用自己的 actor、觀測正規化、VAE
                ck = CK[pname]
                mu[idx] = ck[0](ck[3].normalize(obs[idx]), vlm[idx], deterministic=True)[0]
                zl[idx] = ck[4].encode(hist[idx])[0]
            act = torch.tanh(mu)
            if lpf is None:
                lpf = torch.where(WARM.unsqueeze(1), 0.5 * act + 0.5 * A_HOVER, act)
            else:
                lpf = 0.5 * act + 0.5 * lpf
            if k * DT >= a.freeze:
                e = H0 - env.state_joint_q[:, 2]
                if a.eclip > 0:
                    e = torch.clamp(e, -a.eclip, a.eclip)
                fI = torch.clamp(fI + KI * DT * e, -a.fmax, a.fmax)
            env._probe_fI = fI
            obs, priv, hist, _, rew, done, vlm, _ = env.step(lpf, zl)
            obs, vlm, hist = obs.clone(), vlm.clone(), hist.clone()
            S = {kk: v.cpu().numpy() for kk, v in SNAP.items()}
            live = alive.copy()
            Pp[k + 1, live] = S["pos"][live]; Vv[k + 1, live] = S["vel"][live]; Qq[k + 1, live] = S["quat"][live]
            F[k + 1, live] = S["cmd"][live, 3]
            FI[k + 1, live] = fI.cpu().numpy()[live]
            if env.cmd_latency is not None:
                FE[k + 1, live] = env.cmd_latency.last["f_eff"].cpu().numpy()[live]
            else:
                FE[k + 1, live] = np.clip(S["cmd"][live, 3] + FI[k + 1, live], 0.0, 0.5)
            ended = live & (S["reset"] > 0)
            for i in np.nonzero(ended)[0]:
                z_, r_ = S["pos"][i, 2], float(np.linalg.norm(S["pos"][i, 0:2] - C_np))
                w_ = float(np.linalg.norm(S["w"][i]))
                why = []
                if z_ < env.min_height or z_ > env.max_height:
                    why.append(f"height {z_:.2f} m")
                if r_ < env.min_radius or r_ > env.max_radius:
                    why.append(f"radius {r_:.2f} m")
                if w_ > env.body_rate_threshold:
                    why.append(f"body rate {w_:.1f}")
                if not why and k + 1 >= env.episode_length:
                    continue
                end_step[i] = k + 1
                end_reason[i] = ", ".join(why) or "other"
            if ended.any():
                fI[torch.as_tensor(ended, device=dev)] = 0.0          # 提前結束的架被環境重設：積分器也歸零
            alive &= ~ended
            if not alive.any():
                break
        el = time.time() - t0
        env._probe_fI = None
    tt = np.arange(T + 1) * DT
    rows = []
    for i in range(N):
        n_ok = int(end_step[i]) + 1
        p, q, v = Pp[:n_ok, i], Qq[:n_ok, i], Vv[:n_ok, i]
        d = p[:, :2] - C_np
        r = np.linalg.norm(d, axis=1)
        th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        swept = np.degrees(th - th[0])
        lap = np.nonzero(np.abs(swept) >= 360)[0]
        look = np.degrees(np.abs(wrap(yaw_of(q) - np.arctan2(-d[:, 1], -d[:, 0]))))
        s = slice(min(WARM_STEPS, n_ok - 1), n_ok)
        vz = v[:, 2]
        over = np.nonzero(np.abs(vz) > 0.8)[0]
        f = F[:n_ok, i]
        rows.append(dict(
            env=i, group=GROUPS[i // n2][0], policy=GPOL[i // n2], task=0 if dirs[i] < 0 else 1, mass=float(mass[i]), max_thrust=float(thr[i]),
            hover_pct=float((mass[i] * 9.81 / thr[i]) / F_HOVER * 100 - 100),
            z0=float(p[0, 2]), vz0=float(vz[0]), steps=int(end_step[i]), full=bool(end_step[i] >= T and not end_reason[i]),
            end=end_reason[i] or f"full {T} steps",
            lap_time_s=float(lap[0] * DT) if len(lap) else None, swept_deg=float(swept[-1]),
            radius_rms_cm=float(np.sqrt(np.mean((r[s] - R0) ** 2)) * 100), radius_bias_cm=float(np.mean(r[s] - R0) * 100),
            height_rms_cm=float(np.sqrt(np.mean((p[s, 2] - H0) ** 2)) * 100), height_bias_cm=float(np.mean(p[s, 2] - H0) * 100),
            look_mean_deg=float(np.mean(look[s])),
            frac_vz03=float(np.mean(np.abs(vz) <= 0.3)), frac_vz03_after1s=float(np.mean(np.abs(vz[tt[:n_ok] >= 1.0]) <= 0.3)),
            vz_absmax=float(np.max(np.abs(vz))), vz_absmax_after2s=float(np.max(np.abs(vz[s]))),
            t_over_08=float(tt[over[0]]) if len(over) else None,
            df_mean=float(np.mean(np.abs(np.diff(f)))), fI_end=float(FI[n_ok - 1, i]),
            fI_absmax=float(np.nanmax(np.abs(FI[:n_ok, i]))),
        ))
    np.savez_compressed(os.path.join(OUT, f"series_{setting}.npz"), t=tt, z=Pp[:, :, 2], vz=Vv[:, :, 2], f=F, f_eff=FE, fI=FI,
                        x=Pp[:, :, 0], y=Pp[:, :, 1], groups=np.array([g[0] for g in GROUPS]))
    summs = []
    for gi, (gname, k, w) in enumerate(GROUPS):
        R = rows[gi * n2:(gi + 1) * n2]
        laps = [x["lap_time_s"] for x in R if x["lap_time_s"] is not None]
        hb = np.array([x["height_bias_cm"] for x in R])
        hp = np.array([x["hover_pct"] for x in R])
        slope = float(np.polyfit(hp, hb, 1)[0]) if len(R) > 2 else float("nan")
        sm = dict(setting=setting, group=gname, policy=GPOL[gi], k_I=k, warm=w, wall_s=round(el, 1),
                  n_full=sum(x["full"] for x in R), n_lap=len(laps), lap_mean_s=float(np.mean(laps)) if laps else None,
                  frac_vz03_mean=float(np.mean([x["frac_vz03"] for x in R])), frac_vz03_min=float(min(x["frac_vz03"] for x in R)),
                  frac_vz03_after1s_min=float(min(x["frac_vz03_after1s"] for x in R)),
                  height_rms_cm=float(np.mean([x["height_rms_cm"] for x in R])), height_bias_cm=float(hb.mean()),
                  height_bias_absmax_cm=float(np.abs(hb).max()), height_slope_cm_per_pct=slope,
                  radius_rms_cm=float(np.mean([x["radius_rms_cm"] for x in R])),
                  vz_absmax=float(max(x["vz_absmax"] for x in R)), vz_absmax_after2s=float(max(x["vz_absmax_after2s"] for x in R)),
                  n_over_08=sum(x["t_over_08"] is not None for x in R), df_mean=float(np.mean([x["df_mean"] for x in R])),
                  fI_absmax=float(max(x["fI_absmax"] for x in R)))
        summs.append(sm)
        print(f"== {setting:8s} {gname:8s}（policy {GPOL[gi]}、k_I {k:.2f}、暖開頭 {'是' if w else '否'}）撐滿 {sm['n_full']}/{n2}、繞完 {sm['n_lap']}/{n2}、"
              f"|vz|≤0.3 平均 {sm['frac_vz03_mean'] * 100:.1f}%／最差 {sm['frac_vz03_min'] * 100:.1f}%（1 s 後最差 {sm['frac_vz03_after1s_min'] * 100:.1f}%）、"
              f"高度 RMS {sm['height_rms_cm']:.1f} cm（偏差 {sm['height_bias_cm']:+.1f}、最大 {sm['height_bias_absmax_cm']:.1f}、斜率 {slope:+.2f} cm/%）、"
              f"|vz| 最大 {sm['vz_absmax']:.2f}（2 s 後 {sm['vz_absmax_after2s']:.2f}）、>0.8 {sm['n_over_08']} 架、|f_I| 最大 {sm['fI_absmax']:.3f}"
              f"（{el:.0f} s）", flush=True)
    return summs, rows


results = []
for st in a.settings:
    summs, rows = run(st)
    results.append(dict(setting=st, summaries=summs, rows=rows))
json.dump(dict(policies=POLS, group_policy=GPOL, cfg=a.cfg, groups=GROUPS, fmax=a.fmax, freeze=a.freeze, eclip=a.eclip, n=n2, steps=T, seed=a.seed,
               settings={s: SETTINGS[s] for s in a.settings}, results=results),
          open(os.path.join(OUT, "probe.json"), "w"), ensure_ascii=False, indent=1)

lines = [f"探路（{'、'.join(f'{g[0]} = {p}' for g, p in zip(GROUPS, GPOL))}；環境設定 {os.path.basename(a.cfg)}；"
         f"部署條件，每組 {n2} 架 = 順 {a.n} + 逆 {a.n}，{T} 步，種子 {a.seed}，"
         f"質量推力隨機 {'關' if a.no_dr else '開'}、起點擾動 {'關' if a.no_stochastic_init else '開'}；"
         f"外加積分器 |f_I| ≤ {a.fmax}，前 {a.freeze} s 不累加，誤差限制 {a.eclip if a.eclip > 0 else '無'}）",
         f"{'設定':8s} {'組':8s} {'k_I':>5s} {'暖':>2s} {'撐滿':>5s} {'繞完':>5s} {'|vz|≤.3 平均/最差/1s後最差':>22s} {'高度RMS':>7s} {'偏差':>6s} "
         f"{'最大偏差':>7s} {'斜率':>6s} {'|vz|max':>7s} {'2s後':>5s} {'>0.8':>4s} {'|Δf|':>6s} {'|fI|max':>7s}  通過"]
for res in results:
    for s in res["summaries"]:
        ok_vz = s["frac_vz03_min"] >= 0.95
        ok_lap = s["n_lap"] == n2
        ok_h = s["height_rms_cm"] <= 4.7
        osc = s["setting"] != "fix1019" or (s["n_over_08"] == 0 and s["vz_absmax_after2s"] < 0.5)
        tag = "".join(["V" if ok_vz else "v", "L" if ok_lap else "l", "H" if ok_h else "h", "O" if osc else "o"])
        lines.append(f"{s['setting']:8s} {s['group']:8s} {s['k_I']:5.2f} {'是' if s['warm'] else '否':>2s} {s['n_full']:2d}/{n2:<2d} {s['n_lap']:2d}/{n2:<2d} "
                     f"{s['frac_vz03_mean'] * 100:7.1f}/{s['frac_vz03_min'] * 100:5.1f}/{s['frac_vz03_after1s_min'] * 100:5.1f}%  "
                     f"{s['height_rms_cm']:6.1f} {s['height_bias_cm']:+6.1f} {s['height_bias_absmax_cm']:7.1f} {s['height_slope_cm_per_pct']:+6.2f} "
                     f"{s['vz_absmax']:7.2f} {s['vz_absmax_after2s']:5.2f} {s['n_over_08']:4d} {s['df_mean']:6.4f} {s['fI_absmax']:7.3f}  {tag}")
lines.append("")
lines.append("通過欄：V = 每架 |vz|≤0.3 的時間 ≥ 95%；L = 全部在 35 s 內繞完；H = 高度 RMS ≤ 4.7 cm（v2 原評估）；"
             "O = fix1019 沒有任何一架 |vz|>0.8 且 2 s 後 |vz| < 0.5（其他設定恆為 O）。小寫 = 沒過。")
txt = "\n".join(lines)
open(os.path.join(OUT, "probe_table.txt"), "w").write(txt + "\n")
print("\n" + txt)
