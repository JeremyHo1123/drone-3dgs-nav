#!/usr/bin/env python3
"""
重現 2026-10-19 實飛的上下振盪：拿繞箱子 policy（預設 v2），在加了真機延遲的模擬器裡飛（不訓練）。
本專案新增（2026-10-19，pro 6000）。延遲模型：repos/grad_nav/envs/assets/command_latency.py；
紀錄：notes/11-orbit-latency-sim.md。

條件（和部署相同）：Actor 確定性輸出 μ → tanh → 低通濾波 0.5（第一步用原值）；VAE 用平均值；觀測不加雜訊；
質量、推力用標稱值（3.15 kg、126.75，不隨機化）；物理雜訊照原本（推力、角速度各 0.01）；矩陣乘法完整 FP32。
起點：圓上（半徑 2.5 m）、懸停（速度 0）、機頭對著箱子；--n 架 = 順時針、逆時針各一半，
起點角度平均分布，高度 1.00～1.10 m 平均分配（10/19 兩次實飛接手時 1.01、1.10 m）。
每架飛 --seconds 秒，每步記錄 z、vz、f（混合後的推力比例，= 機上程式算的）、換算給 PX4 的油門、ω，
以及（延遲模型開啟時）實際生效的推力比例、馬達油門狀態、推力/重量。

組合（--combos，預設 A B C D E F）：
  A 延遲模型全關（原本的模擬器，對照組）
  B 全開，10/19 的固定值：d 55 ms、τ_up 30 ms、τ_dn 100 ms、p_real 1.3、u_hover 0.65、P_PROG 1.67
  C 只開延遲 d 55 ms
  D 只開推力的馬達反應（τ 30/100 ms、p_real 1.3、P_PROG 1.67）
  E B ＋ 開頭 0.49 s 指令不生效（懸停推力、角速度 0；模擬 PX4 還沒切成角速度控制，10/19 11:50 晚 0.485 s）
  F B ＋ VLM 特徵晚 2 步（機上 CLIP 在背景算，新特徵晚 2～3 步才用上）
另可用 --extra-json 加自訂組合（名稱: LATENCY_MODEL dict），例如第 4 步驗收用的範圍兩端。

指標（每架，只算回合提前結束之前）：
  vz 的極值：正負交替、|vz| ≥ 0.1 m/s 的峰（遲滯 0.05 m/s）
  週期 = 相鄰極值間隔 × 2 的中位數（前 6 個極值）；每半圈放大倍數 = 相鄰極值 |vz| 比的中位數（前 5 對，> 1 = 越擺越大）
  第一次 |vz| > 0.8 m/s 的時間（機上安全檢查的門檻）、|vz| ≤ 0.3 m/s 的時間比例
疊圖：Jetson orbit_policy/logs/ 的實飛逐步紀錄（11:50、11:52 兩次 active），時間 0 = policy 第一步。

用法（pro 6000）：
  ~/anaconda3/envs/droneenv/bin/python ~/drone/tools/orbit_latency_repro.py --out ~/drone/runs/orbit_latency/repro_<時間>
輸出：<out>/repro.json、repro_vz.png、repro_thrust.png、repro_detail_B.png、run.log（stdout）
"""
import argparse
import csv
import glob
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
V2_CKPT = f"{GN}/examples/logs/DroneVLAOrbitEnv/gradnav_MoE/sunny_baseball_field/09-26-2026-17-05-22/final_policy.pt"
V2_CFG = "examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml"
REAL_DIR = f"{ROOT}/runs/orbit_latency/real_flights"

FIX = dict(enabled=True, delay=True, delay_ms=55.0, jitter_ms=0.0, motor=True, tau_up_ms=30.0, tau_dn_ms=100.0,
           p_real=1.3, u_hover=0.65, p_prog=1.67, t_hover_prog=0.65, f_hover_prog=0.2438, hist_len=6, hold_start_s=0.0)
COMBOS = {   # 圖上的文字用英文（使用者 2026-10-19 要求）
    "A": dict(label="A: latency model off (original sim)", lat=None),
    "B": dict(label="B: all on, 10/19 values (d 55 ms, tau 30/100 ms, p 1.3, prog 1.67)", lat=dict(FIX)),
    "C": dict(label="C: command delay only (55 ms)", lat=dict(FIX, motor=False)),
    "D": dict(label="D: motor response only (tau 30/100 ms, p 1.3, prog 1.67)", lat=dict(FIX, delay=False)),
    "E": dict(label="E: B + first 0.49 s not applied (PX4 switch)", lat=dict(FIX, hold_start_s=0.49)),
    "F": dict(label="F: B + VLM feature 2 steps late", lat=dict(FIX), vlm_lag=2),
}

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=V2_CKPT)
ap.add_argument("--cfg", default=V2_CFG)
ap.add_argument("--combos", nargs="+", default=list(COMBOS))
ap.add_argument("--extra-json", default=None, help='自訂組合：{"名稱": {LATENCY_MODEL...}, ...}；值可加 "vlm_lag"')
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--h0", type=float, default=1.00)
ap.add_argument("--h1", type=float, default=1.10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--display-p-prog", type=float, default=1.67, help="圖上換算油門用的次方（10/19 機上 1.67）")
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="", help="圖的標題前綴（例如 policy 名稱）")
a = ap.parse_args()
OUT = os.path.abspath(os.path.expanduser(a.out))
os.makedirs(OUT, exist_ok=True)
if a.extra_json:
    for k, v in json.loads(a.extra_json).items():
        v = dict(v)
        lag = int(v.pop("vlm_lag", 0))
        label = v.pop("label", k)
        COMBOS[k] = dict(label=label, lat=(dict(FIX, **v) if v.get("enabled", True) else None), vlm_lag=lag)
        if k not in a.combos:
            a.combos.append(k)

sys.path.insert(0, GN)
os.chdir(GN)
import envs  # noqa: E402
import models.actor_vla_moe  # noqa: E402,F401
import models.critic_vla_mlp  # noqa: E402,F401
from envs.assets.command_latency import CommandLatency  # noqa: E402

cfg = yaml.safe_load(open(a.cfg))
dev = "cuda:0"
N, T = a.n, int(round(a.seconds / 0.05))
ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
actor, obs_rms, vae = ck[0].to(dev), ck[3].to(dev), ck[4].to(dev)
for m in (actor, vae):
    m.eval()
env_hyper = dict(cfg["params"]["env_hyper"])
env = envs.DroneVLAOrbitEnv(render=False, device=dev, num_envs=N, seed=a.seed, episode_length=700, no_grad=True,
                            stochastic_init=False, MM_caching_frequency=cfg["params"]["diff_env"]["MM_caching_frequency"],
                            map_name=cfg["params"]["config"]["map_name"], eval_task_id=0, env_hyper=env_hyper)
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
env.visual_net = ck[5].to(dev)
env.vlm.img_proj, env.vlm.txt_proj, env.vlm.fc = ck[6].to(dev), ck[7].to(dev), ck[8].to(dev)
env.obs_noise_level = 0.0
env.domain_randomization = False
names = list(env.task_table.keys())
half = N // 2
C_t = env.orbit_center
print(f"policy {a.ckpt}\n設定 {a.cfg}（env_hyper 裡的 LATENCY_MODEL 由各組合覆寫）；{N} 架 × {T} 步；"
      f"標稱質量 {float(env.mass[0]):.3f} kg、max_thrust {float(env.max_thrust[0]):.2f}、懸停 f {float(env.hover_thrust[0] / env.max_thrust[0]):.4f}")


def start_state():
    """圓上、懸停、機頭對著箱子：順時針 half 架、逆時針 N−half 架，角度平均分布，高度 h0～h1。"""
    th, hh = [], []
    for g, cnt in ((0, half), (1, N - half)):
        for i in range(cnt):
            th.append(2 * math.pi * i / cnt + (math.pi / cnt if g else 0.0))
            hh.append(a.h0 + (a.h1 - a.h0) * (i / max(cnt - 1, 1)))
    th = torch.tensor(th, device=dev)
    hh = torch.tensor(hh, device=dev)
    env.task_list = [names[0]] * half + [names[1]] * (N - half)
    env.orbit_dir = torch.tensor([env.task_table[s] for s in env.task_list], device=dev)
    env.state_joint_q[:, 0] = C_t[0] + env.orbit_radius * torch.cos(th)
    env.state_joint_q[:, 1] = C_t[1] + env.orbit_radius * torch.sin(th)
    env.state_joint_q[:, 2] = hh
    psi = th + math.pi
    env.state_joint_q[:, 3:7] = torch.stack([torch.zeros_like(psi), torch.zeros_like(psi),
                                             torch.sin(psi / 2), torch.cos(psi / 2)], 1)
    env.state_joint_qd[:] = 0.
    env.state_joint_qdd[:] = 0.
    env.prev_lin_vel[:] = 0.
    return th, hh


def to_throttle(f, p):
    return np.minimum(0.65 * (np.maximum(f, 0.0) / 0.2438) ** (1.0 / p), 1.0)


def extrema(t, v, thr=0.1, hyst=0.05):
    """正負交替的極值（|v| ≥ thr）。回傳 [(t, v)]。"""
    out = []
    sign, best = 0, None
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


def osc_metrics(t, v):
    ex = extrema(t, v)
    per = [2 * (ex[i + 1][0] - ex[i][0]) for i in range(min(len(ex), 6) - 1)]
    grow = [abs(ex[i + 1][1]) / abs(ex[i][1]) for i in range(min(len(ex), 6) - 1)]
    over = np.nonzero(np.abs(v) > 0.8)[0]
    # 第一圈（實飛只看得到前 1～2 圈就被叫停）：第 1～3 個極值的間隔、第 2 個比第 1 個大幾倍
    p_first = (ex[2][0] - ex[0][0]) if len(ex) >= 3 else (2 * (ex[1][0] - ex[0][0]) if len(ex) == 2 else None)
    g_first = abs(ex[1][1]) / abs(ex[0][1]) if len(ex) >= 2 else None
    return dict(n_extrema=len(ex), extrema=[(round(float(x), 3), round(float(y), 3)) for x, y in ex[:8]],
                period_first_s=float(p_first) if p_first is not None else None,
                growth_first=float(g_first) if g_first is not None else None,
                period_s=float(np.median(per)) if per else None, growth=float(np.median(grow)) if grow else None,
                t_over_08=float(t[over[0]]) if len(over) else None,
                frac_in_03=float(np.mean(np.abs(v) <= 0.3)), vz_absmax=float(np.max(np.abs(v))))


def run_combo(key):
    spec = COMBOS[key]
    lat = spec["lat"]
    torch.manual_seed(a.seed)
    env.cmd_latency = None if lat is None else CommandLatency(lat, N, dev, env.dt, env.start_joint_q,
                                                              quad=env.quad_dynamics)
    if env.cmd_latency is not None:
        env.cmd_latency.record = True
    with torch.no_grad():
        env.reset()
        th, hh = start_state()
        if env.cmd_latency is not None:      # 起點改過，指令紀錄與油門狀態照重設的規則再設一次
            env.cmd_latency.reset(torch.arange(N, device=dev), env.actions, env.prev_actions, quad=env.quad_dynamics)
        env.calculateObservations()
        obs, vlm = env.obs_buf.clone(), env.vlm_feature.clone()
        hist = torch.zeros(N, env.num_obs * env.num_history, device=dev)
        lag = int(spec.get("vlm_lag", 0))
        vlm_q = [vlm.clone() for _ in range(lag + 1)]       # 最舊的在前；actor 用 vlm_q[0]
        lpf = None
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        R = {k: np.full((T + 1, N), np.nan) for k in ("z", "vz", "f", "a3", "f_eff", "y", "tw", "wx", "wy", "wz", "r")}
        R["z"][0] = env.state_joint_q[:, 2].cpu().numpy()
        R["vz"][0] = env.state_joint_qd[:, 5].cpu().numpy()
        R["f"][0] = env.actions[:, 3].cpu().numpy()
        end = np.full(N, T)
        ended = np.zeros(N, dtype=bool)
        t0 = time.time()
        for k in range(T):
            mu, _, _, _ = actor(obs_rms.normalize(obs), vlm_q[0], deterministic=True)
            act = torch.tanh(mu)
            lpf = act.clone() if lpf is None else 0.5 * act + 0.5 * lpf
            z_mu = vae.encode(hist)[0]
            obs, priv, hist, _, rew, done, vlm, _ = env.step(lpf, z_mu)
            obs, vlm, hist = obs.clone(), vlm.clone(), hist.clone()
            vlm_q = vlm_q[1:] + [vlm.clone()]
            done_b = done.bool()
            live = alive & ~done_b
            ln = live.cpu().numpy()
            R["z"][k + 1, ln] = env.state_joint_q[live, 2].cpu().numpy()
            R["vz"][k + 1, ln] = env.state_joint_qd[live, 5].cpu().numpy()
            R["r"][k + 1, ln] = torch.norm(env.state_joint_q[live, 0:2] - C_t, dim=1).cpu().numpy()
            R["f"][k + 1, ln] = env.actions[live, 3].cpu().numpy()
            R["a3"][k + 1, ln] = lpf[live, 3].cpu().numpy()
            for j, nm in enumerate(("wx", "wy", "wz")):
                R[nm][k + 1, ln] = env.actions[live, j].cpu().numpy()
            if env.cmd_latency is not None:
                L = env.cmd_latency.last
                R["f_eff"][k + 1, ln] = L["f_eff"][live].cpu().numpy()
                R["tw"][k + 1, ln] = L["thrust_over_weight"][live].cpu().numpy()
                if env.cmd_latency.motor:
                    R["y"][k + 1, ln] = L["y"][live].cpu().numpy()
            else:
                R["f_eff"][k + 1, ln] = R["f"][k + 1, ln]
                R["tw"][k + 1, ln] = (env.actions[live, 3] * env.max_thrust[live] / (env.mass[live] * 9.81)).cpu().numpy()
            for i in (alive & done_b).nonzero().flatten().tolist():
                end[i] = k + 1               # 有效的紀錄是第 0～k 筆（共 k+1 筆）
                ended[i] = True
            alive &= ~done_b
            if not alive.any():
                break
        el = time.time() - t0
    tt = np.arange(T + 1) * 0.05
    rows = []
    for i in range(N):
        n_ok = int(end[i]) if ended[i] else T + 1
        m = osc_metrics(tt[:n_ok], R["vz"][:n_ok, i])
        m.update(env=i, task=0 if i < half else 1, start_deg=round(math.degrees(float(th[i])) % 360, 1),
                 h0=round(float(hh[i]), 3), steps=int(end[i]), ended_early=bool(ended[i]))
        rows.append(m)
    per = [r["period_s"] for r in rows if r["period_s"]]
    grw = [r["growth"] for r in rows if r["growth"]]
    t08 = [r["t_over_08"] for r in rows if r["t_over_08"] is not None]
    p1 = [r["period_first_s"] for r in rows if r["period_first_s"]]
    g1 = [r["growth_first"] for r in rows if r["growth_first"]]
    ex1 = [r["extrema"][0] for r in rows if r["extrema"]]
    ex2 = [r["extrema"][1] for r in rows if len(r["extrema"]) > 1]
    summ = dict(key=key, label=spec["label"], latency=lat, vlm_lag=int(spec.get("vlm_lag", 0)),
                period_first_median_s=float(np.median(p1)) if p1 else None,
                period_first_range_s=[float(min(p1)), float(max(p1))] if p1 else None,
                growth_first_median=float(np.median(g1)) if g1 else None,
                first_extremum_median=[float(np.median([e[0] for e in ex1])), float(np.median([e[1] for e in ex1]))] if ex1 else None,
                second_extremum_median=[float(np.median([e[0] for e in ex2])), float(np.median([e[1] for e in ex2]))] if ex2 else None,
                n=N, steps=T, n_over_08=len(t08), t_over_08_min=min(t08) if t08 else None,
                t_over_08_median=float(np.median(t08)) if t08 else None,
                period_median_s=float(np.median(per)) if per else None,
                period_range_s=[float(min(per)), float(max(per))] if per else None,
                growth_median=float(np.median(grw)) if grw else None,
                growth_range=[float(min(grw)), float(max(grw))] if grw else None,
                frac_in_03_mean=float(np.mean([r["frac_in_03"] for r in rows])),
                n_ended_early=int(sum(r["ended_early"] for r in rows)), seconds_wall=round(el, 1))
    print(f"\n== {spec['label']}（{el:.0f} s）")
    print(f"   第一圈：週期中位 {summ['period_first_median_s']} s {summ['period_first_range_s']}；第 2 極值/第 1 極值 中位 {summ['growth_first_median']}；"
          f"第 1 極值中位 {summ['first_extremum_median']}、第 2 極值中位 {summ['second_extremum_median']}")
    print(f"   |vz|>0.8：{summ['n_over_08']}/{N} 架，最早 {summ['t_over_08_min']} s、中位 {summ['t_over_08_median']} s；"
          f"週期中位 {summ['period_median_s']} s {summ['period_range_s']}；每半圈放大 中位 {summ['growth_median']} {summ['growth_range']}；"
          f"|vz|≤0.3 的時間 {summ['frac_in_03_mean'] * 100:.0f}%；提前結束 {summ['n_ended_early']} 架")
    for r in rows:
        print(f"   台{r['env']:2d} {'順' if r['task'] == 0 else '逆'} {r['start_deg']:5.1f}° h0 {r['h0']:.2f}  "
              f"週期 {r['period_s'] if r['period_s'] is None else round(r['period_s'], 2)}  放大 {r['growth'] if r['growth'] is None else round(r['growth'], 2)}  "
              f"|vz|>0.8 於 {r['t_over_08']}  最大 |vz| {r['vz_absmax']:.2f}  存活 {r['steps']} 步  前幾個極值 {r['extrema'][:5]}")
    return summ, rows, R


def load_real():
    out = []
    for f in sorted(glob.glob(os.path.join(REAL_DIR, "orbit_20261019-*_active.csv"))):
        rr = list(csv.DictReader(open(f)))
        rr = [x for x in rr if x["phase"] == "ORBIT"]
        if len(rr) < 5:
            continue
        t0 = float(rr[0]["t"])
        out.append(dict(name=os.path.basename(f)[15:19], t=np.array([float(x["t"]) - t0 for x in rr]),
                        vz=np.array([float(x["s_vz"]) for x in rr]), z=np.array([float(x["s_z"]) for x in rr]),
                        f=np.array([float(x["thrust_frac"]) for x in rr]), u=np.array([float(x["thrust_px4"]) for x in rr])))
    return out


results, all_rows, series = {}, {}, {}
for key in a.combos:
    s, rows, R = run_combo(key)
    results[key], all_rows[key], series[key] = s, rows, R
real = load_real()
for r in real:
    m = osc_metrics(r["t"], r["vz"])
    print(f"實飛 {r['name']}：{len(r['t'])} 步，極值 {m['extrema']}、第一圈週期 {m['period_first_s']}、"
          f"第 2/第 1 極值 {m['growth_first']}、|vz|>0.8 於 {m['t_over_08']}（紀錄在叫停前結束）")
    r["metrics"] = m
json.dump(dict(ckpt=a.ckpt, cfg=a.cfg, n=N, seconds=a.seconds, seed=a.seed, h=[a.h0, a.h1], summary=results, rows=all_rows,
               real=[dict(name=r["name"], metrics=r["metrics"]) for r in real],
               series={k: {kk: np.round(vv, 5).tolist() for kk, vv in R.items() if kk in ("z", "vz", "f", "f_eff", "tw", "y")}
                       for k, R in series.items()}),
          open(os.path.join(OUT, "repro.json"), "w"), ensure_ascii=False, indent=1, allow_nan=True)

# ---------------- 圖
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
tt = np.arange(T + 1) * 0.05
keys = a.combos
ncol = 3
nrow = math.ceil(len(keys) / ncol)
RC = ["#111111", "#c62828"]


def grid(ylabel, getter, real_getter, ylim, hlines, fname, title):
    fig, axs = plt.subplots(nrow, ncol, figsize=(7 * ncol, 4.2 * nrow), squeeze=False)
    for idx, key in enumerate(keys):
        ax = axs[idx // ncol][idx % ncol]
        R = series[key]
        y = getter(R)
        for i in range(N):
            ax.plot(tt, y[:, i], color="#1e88e5" if i < half else "#ef6c00", lw=0.8, alpha=0.55)
        for c, r in zip(RC, real):
            ax.plot(r["t"], real_getter(r), color=c, lw=2.0, ls="--", label=f"real flight {r['name'][:2]}:{r['name'][2:]}")
        for hv in hlines:
            ax.axhline(hv, color="#888", lw=0.8, ls=":")
        s = results[key]
        tmin = s["t_over_08_min"]
        per = s["period_first_median_s"]
        grw = s["growth_median"]
        ax.set_title(f"{s['label']}\n|vz|>0.8: {s['n_over_08']}/{N} drones (first {tmin if tmin is None else f'{tmin:.2f}'} s); "
                     f"1st-cycle period {per if per is None else f'{per:.2f}'} s; per half-cycle x{grw if grw is None else f'{grw:.2f}'}",
                     fontsize=10)
        ax.set_xlim(0, min(a.seconds, 6.0))
        ax.set_ylim(*ylim)
        ax.set_xlabel("time (s), 0 = first policy step")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        if idx == 0:
            ax.plot([], [], color="#1e88e5", label="sim, clockwise"); ax.plot([], [], color="#ef6c00", label="sim, counter-clockwise")
            ax.legend(fontsize=8, loc="lower left")
    for idx in range(len(keys), nrow * ncol):
        axs[idx // ncol][idx % ncol].axis("off")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=90)
    plt.close(fig)
    print(f"圖 → {os.path.join(OUT, fname)}")


pfx = (a.tag + " | ") if a.tag else ""
grid("vertical speed vz (m/s)", lambda R: R["vz"], lambda r: r["vz"], (-2.0, 2.0), (0.8, -0.8, 0.3, -0.3), "repro_vz.png",
     f"{pfx}Vertical speed: {N} simulated drones (thin) vs 10/19 real flights (thick dashed); dotted = +-0.8 (safety stop), +-0.3")
grid(f"throttle sent to PX4 (exponent {a.display_p_prog:g})", lambda R: to_throttle(R["f"], a.display_p_prog), lambda r: r["u"],
     (0.0, 1.05), (0.65,), "repro_thrust.png", f"{pfx}Policy thrust command converted to throttle: sim vs real; dotted = hover 0.65")

# B 的細節：一架的指令、實際生效、馬達、推力/重量
for key in [k for k in ("B", "E") if k in series]:
    R = series[key]
    i = int(np.nanargmax(np.nanmax(np.abs(R["vz"][:61]), axis=0)))      # 前 3 秒擺最大的一架
    fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    ax[0].plot(tt, R["f"][:, i], label="f: policy thrust command (after blending)")
    ax[0].plot(tt, R["f_eff"][:, i], label="f actually applied (after delay, step mean)")
    ax[0].axhline(0.2438, color="#888", ls=":", lw=0.8)
    ax[0].set_ylabel("thrust fraction"); ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)
    ax[1].plot(tt, to_throttle(R["f"][:, i], COMBOS[key]["lat"]["p_prog"]), label="throttle command u_cmd")
    if not np.all(np.isnan(R["y"][:, i])):
        ax[1].plot(tt, R["y"][:, i], label="motor throttle state y (end of step)")
    ax[1].plot(tt, R["tw"][:, i], label="thrust / weight (step mean)")
    ax[1].axhline(1.0, color="#888", ls=":", lw=0.8)
    ax[1].set_ylabel("throttle, thrust/weight"); ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)
    ax[2].plot(tt, R["vz"][:, i], label="vz")
    ax[2].plot(tt, R["z"][:, i] - 1.0, label="height - 1.0 m")
    for hv in (0.8, -0.8):
        ax[2].axhline(hv, color="#888", ls=":", lw=0.8)
    ax[2].set_ylabel("m/s, m"); ax[2].set_xlabel("time (s)"); ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3)
    ax[2].set_xlim(0, 4)
    fig.suptitle(f"{pfx}{COMBOS[key]['label']}: drone {i} in detail", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"repro_detail_{key}.png"), dpi=90)
    plt.close(fig)
    print(f"圖 → {os.path.join(OUT, f'repro_detail_{key}.png')}")
print(f"JSON → {os.path.join(OUT, 'repro.json')}")
