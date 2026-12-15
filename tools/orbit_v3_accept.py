#!/usr/bin/env python3
"""
第 4 步驗收：v3（加真機延遲、從 v2 接著訓練）和 v2 在幾種模擬器設定下各飛 --n×2 架（順、逆時針各 --n），並排比較。
本專案新增（2026-10-20，pro 6000）。不訓練、不改訓練程式。紀錄：notes/11-orbit-latency-sim.md。

條件（--protocol deploy，預設 = 部署條件）：確定性 μ → tanh → LPF 0.5（第一步用原值）；VAE 用平均值；觀測無雜訊；FP32。
  --protocol orig：VAE 抽樣、觀測雜訊 0.1（= tools/eval_orbit_policy.py 的條件，對照 notes/10 §10.6 v2 的 4.7 cm）。
起點與機體照原本的評估（eval_orbit_policy.py --dr --stochastic-init）：質量推力隨機化、起點擾動、圓上隨機角度，
前 --n 架順時針、後 --n 架逆時針。每個（policy, 設定）都在回合前 torch.manual_seed(--seed) → 同一組機體、起點、任務
（延遲模型的固定值不抽亂數；抖動在飛行中才抽）。

設定（--settings；LATENCY_MODEL，全部 thrust_ref max_thrust、p_prog 1.3 = v3 訓練用的推力公式與機上換算）：
  off       延遲模型全關（原本的模擬器）
  fix1019   10/19 的固定值（第 2 步的 B），但 p_prog 1.3：d 55 ms、抖動 0、τ 30/100 ms、p_real 1.3、u_hover 0.65
  mid       訓練範圍的中間值：d 65、抖動 0～30（每步隨機，= 訓練）、τ 32.5/115、p_real 1.35、u_hover 0.655
  d30 / d100        mid，但 d 30（抖動 0：最短）／d 100（抖動 0～30：最長，到 130 ms）
  tdn50 / tdn180    mid，但 τ_dn 50／180
  p1.1 / p1.6       mid，但 p_real 1.1／1.6
  hard      d 100＋抖動、τ 50/180、p_real 1.6（延遲最長、馬達最慢、推力對油門最敏感 → 最容易振盪）
  weak      d 100＋抖動、τ 50/180、p_real 1.1、u_hover 0.69（延遲最長、馬達最慢、推力餘裕最小）

指標（每架；只算提前結束之前；「穩態」= 2 秒後，和 eval_orbit_policy.py 相同）：
  撐滿步數與結束原因、35 s 內繞滿一圈的時間、繞了幾度、方向是否正確、半徑與高度的 RMS／平均偏差（穩態）、
  機頭偏離箱子（穩態平均）、繞行速度（穩態）；上下：|vz| ≤ 0.3 m/s 的時間比例（從第一步起 = 接手後；也算 1 秒後）、
  |vz| 最大（全程、2 秒後）、第一次 |vz| > 0.8 m/s、vz 極值（|vz| ≥ 0.1、遲滯 0.05）的每半圈放大倍數與週期；
  推力：|Δf| 平均（f = 混合後的推力比例）、送 PX4 的油門（p_prog 1.3 換算）範圍。
通過標準（使用者任務第 4 步）：|vz| ≤ 0.3 的時間 ≥ 95%；16/16 在 35 s 內繞完；高度誤差和 v2 差不多（v2 原評估 4.7 cm）；
  fix1019 不振盪。

用法（pro 6000）：
  ~/anaconda3/envs/droneenv/bin/python ~/drone/tools/orbit_v3_accept.py --out ~/drone/runs/orbit_latency/accept_<時間>
  只跑幾種：--settings off fix1019 mid --policies v3 v2；對照原評估：--protocol orig --policies v2 --settings off
輸出：<out>/accept.json（每架與每組的指標）、<out>/accept_table.txt、<out>/accept_vz_main.png、<out>/accept_vz_range.png、
     <out>/accept_metrics.png、<out>/series_<policy>_<設定>.npz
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
CKPTS = {
    "v2": f"{GN}/examples/logs/DroneVLAOrbitEnv/gradnav_MoE/sunny_baseball_field/09-26-2026-17-05-22/final_policy.pt",
    "v3": f"{GN}/examples/logs/DroneVLAOrbitEnv_v3_latency/gradnav_MoE/sunny_baseball_field/10-20-2026-00-47-40/final_policy.pt",
    "v3best": f"{GN}/examples/logs/DroneVLAOrbitEnv_v3_latency/gradnav_MoE/sunny_baseball_field/10-20-2026-00-47-40/best_policy.pt",
}
V2_CFG = "examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml"
V3_CFG = "examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v3_latency.yaml"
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
    "hard": dict(MID, delay_ms=100.0, tau_up_ms=50.0, tau_dn_ms=180.0, p_real=1.6),
    "weak": dict(MID, delay_ms=100.0, tau_up_ms=50.0, tau_dn_ms=180.0, p_real=1.1, u_hover=0.69),
}
MAIN = ["off", "fix1019", "mid"]

ap = argparse.ArgumentParser()
ap.add_argument("--policies", nargs="+", default=["v3", "v2"], help=f"名稱（{list(CKPTS)}）或 名稱=checkpoint 路徑")
ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
ap.add_argument("--protocol", choices=["deploy", "orig"], default="deploy")
ap.add_argument("--n", type=int, default=8, help="每個方向幾架")
ap.add_argument("--steps", type=int, default=700)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-dr", action="store_true", help="質量推力不隨機（標稱機體）")
ap.add_argument("--no-stochastic-init", action="store_true", help="起點不擾動")
ap.add_argument("--out", required=True)
ap.add_argument("--plot-policies", nargs="+", default=None, help="畫 vz 圖的 policy（預設：3 個以內全畫，否則前兩個＋v2）")
a = ap.parse_args()
OUT = os.path.abspath(os.path.expanduser(a.out))
os.makedirs(OUT, exist_ok=True)
for s in a.settings:
    if s not in SETTINGS:
        raise SystemExit(f"不認得的設定 {s}（可用：{list(SETTINGS)}）")
POL = {}
for p in a.policies:
    name, _, path = p.partition("=")
    POL[name] = os.path.abspath(os.path.expanduser(path)) if path else CKPTS[name]

sys.path.insert(0, GN)
os.chdir(GN)
import envs  # noqa: E402
import models.actor_vla_moe  # noqa: E402,F401
import models.critic_vla_mlp  # noqa: E402,F401
from envs.assets.command_latency import CommandLatency  # noqa: E402
from utils.hist_obs_buffer import ObsHistBuffer  # noqa: E402

cfg3 = yaml.safe_load(open(V3_CFG))
cfg2 = yaml.safe_load(open(V2_CFG))
eh = dict(cfg3["params"]["env_hyper"])
eh.pop("LATENCY_MODEL")
assert eh == cfg2["params"]["env_hyper"], "v2、v3 的 env_hyper 除了 LATENCY_MODEL 應該完全相同"
dev = "cuda:0"
n, N, T = a.n, 2 * a.n, a.steps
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
WARM = 40
CK = {}
for name, path in POL.items():
    ck = torch.load(path, map_location=dev, weights_only=False)
    for x in (ck[0], ck[4]):
        x.eval()
    CK[name] = ck
    print(f"policy {name}: {path}")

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


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def yaw_of(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


def to_throttle(f, p=1.3):
    return np.minimum(0.65 * (np.maximum(f, 0.0) / 0.2438) ** (1.0 / p), 1.0)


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


def run(pol, setting):
    ck = CK[pol]
    actor, obs_rms, vae = ck[0], ck[3], ck[4]
    env.visual_net = ck[5]
    env.vlm.img_proj, env.vlm.txt_proj, env.vlm.fc = ck[6], ck[7], ck[8]
    env.obs_noise_level = 0.1 if a.protocol == "orig" else 0.0
    env.obs_hist_buf = ObsHistBuffer(batch_size=N, vector_dim=env.num_latent_obs, buffer_size=env.num_history, device=dev)
    lat = SETTINGS[setting]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    env.cmd_latency = None if lat is None else CommandLatency(lat, N, dev, env.dt, env.start_joint_q, quad=env.quad_dynamics)
    if env.cmd_latency is not None:
        env.cmd_latency.record = True
    with torch.no_grad():
        env.reset()
        names = list(env.task_table.keys())
        env.task_list = [names[0]] * n + [names[1]] * n
        env.orbit_dir = torch.tensor([env.task_table[s] for s in env.task_list], device=dev)
        env.calculateObservations()                 # 用指定的指令重算 VLM 特徵（progress = 0 時全部更新）
        dirs = env.orbit_dir.cpu().numpy().copy()
        mass, thr = env.mass.cpu().numpy().copy(), env.max_thrust.cpu().numpy().copy()
        obs, vlm = env.obs_buf.clone(), env.vlm_feature.clone()
        hist = torch.zeros(N, env.num_obs * env.num_history, device=dev)
        lpf = None
        alive = np.ones(N, dtype=bool)
        Pp = np.full((T + 1, N, 3), np.nan); Vv = np.full((T + 1, N, 3), np.nan); Qq = np.full((T + 1, N, 4), np.nan)
        F = np.full((T + 1, N), np.nan); FE = np.full((T + 1, N), np.nan); TW = np.full((T + 1, N), np.nan)
        Pp[0] = env.state_joint_q[:, 0:3].cpu().numpy(); Vv[0] = env.state_joint_qd[:, 3:6].cpu().numpy()
        Qq[0] = env.state_joint_q[:, 3:7].cpu().numpy(); F[0] = env.actions[:, 3].cpu().numpy()
        end_step = np.full(N, T)
        end_reason = [""] * N
        t0 = time.time()
        for k in range(T):
            mu, _, _, _ = actor(obs_rms.normalize(obs), vlm, deterministic=True)
            act = torch.tanh(mu)
            lpf = act.clone() if lpf is None else 0.5 * act + 0.5 * lpf
            zl = vae(hist)[0] if a.protocol == "orig" else vae.encode(hist)[0]
            obs, priv, hist, _, rew, done, vlm, _ = env.step(lpf, zl)
            obs, vlm, hist = obs.clone(), vlm.clone(), hist.clone()
            S = {kk: v.cpu().numpy() for kk, v in SNAP.items()}
            live = alive.copy()
            Pp[k + 1, live] = S["pos"][live]; Vv[k + 1, live] = S["vel"][live]; Qq[k + 1, live] = S["quat"][live]
            F[k + 1, live] = S["cmd"][live, 3]
            if env.cmd_latency is not None:
                L = env.cmd_latency.last
                FE[k + 1, live] = L["f_eff"].cpu().numpy()[live]
                TW[k + 1, live] = L["thrust_over_weight"].cpu().numpy()[live]
            else:
                FE[k + 1, live] = S["cmd"][live, 3]
                TW[k + 1, live] = (S["cmd"][live, 3] * thr[live]) / (mass[live] * 9.81)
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
                    continue                                   # 正常滿回合
                end_step[i] = k + 1
                end_reason[i] = ", ".join(why) or "other"
            alive &= ~ended
            if not alive.any():
                break
        el = time.time() - t0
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
        speed = r[1:] * np.abs(np.diff(th)) / DT
        s = slice(min(WARM, n_ok - 1), n_ok)
        vz = v[:, 2]
        ex = extrema(tt[:n_ok], vz)
        grow = [abs(ex[j + 1][1]) / abs(ex[j][1]) for j in range(min(len(ex), 6) - 1)]
        per = [2 * (ex[j + 1][0] - ex[j][0]) for j in range(min(len(ex), 6) - 1)]
        over = np.nonzero(np.abs(vz) > 0.8)[0]
        f = F[:n_ok, i]
        u = to_throttle(f)
        rows.append(dict(
            env=i, task=0 if dirs[i] < 0 else 1, mass=float(mass[i]), max_thrust=float(thr[i]),
            z0=float(p[0, 2]), vz0=float(vz[0]), steps=int(end_step[i]), full=bool(end_step[i] >= T and not end_reason[i]),
            end=end_reason[i] or f"full {T} steps",
            lap_time_s=float(lap[0] * DT) if len(lap) else None, swept_deg=float(swept[-1]),
            dir_ok=bool(np.sign(swept[-1]) == np.sign(dirs[i]) and abs(swept[-1]) > 30),
            radius_rms_cm=float(np.sqrt(np.mean((r[s] - R0) ** 2)) * 100), radius_bias_cm=float(np.mean(r[s] - R0) * 100),
            height_rms_cm=float(np.sqrt(np.mean((p[s, 2] - H0) ** 2)) * 100), height_bias_cm=float(np.mean(p[s, 2] - H0) * 100),
            look_mean_deg=float(np.mean(look[s])),
            speed_mean=float(np.mean(speed[s.start:])) if n_ok > WARM + 1 else float("nan"),
            frac_vz03=float(np.mean(np.abs(vz) <= 0.3)), frac_vz03_after1s=float(np.mean(np.abs(vz[tt[:n_ok] >= 1.0]) <= 0.3)),
            vz_absmax=float(np.max(np.abs(vz))), vz_absmax_after2s=float(np.max(np.abs(vz[s]))),
            t_over_08=float(tt[over[0]]) if len(over) else None,
            n_extrema=len(ex), growth_median=float(np.median(grow)) if grow else None,
            period_s=float(np.median(per)) if per else None,
            df_mean=float(np.mean(np.abs(np.diff(f)))), f_min=float(np.min(f[1:])), f_max=float(np.max(f[1:])),
            u_min=float(np.min(u[1:])), u_max=float(np.max(u[1:])),
            u_p05=float(np.percentile(u[1:], 5)), u_p95=float(np.percentile(u[1:], 95)),
        ))
    np.savez_compressed(os.path.join(OUT, f"series_{pol}_{setting}.npz"), t=tt, z=Pp[:, :, 2], vz=Vv[:, :, 2], f=F, f_eff=FE, tw=TW,
                        x=Pp[:, :, 0], y=Pp[:, :, 1])
    laps = [x["lap_time_s"] for x in rows if x["lap_time_s"] is not None]
    g = [x["growth_median"] for x in rows if x["growth_median"] is not None]
    summ = dict(policy=pol, setting=setting, latency=lat, n=N, wall_s=round(el, 1),
                n_full=sum(x["full"] for x in rows), n_lap=len(laps), lap_mean_s=float(np.mean(laps)) if laps else None,
                n_dir_ok=sum(x["dir_ok"] for x in rows),
                height_rms_cm=float(np.mean([x["height_rms_cm"] for x in rows])),
                height_rms_range=[float(min(x["height_rms_cm"] for x in rows)), float(max(x["height_rms_cm"] for x in rows))],
                height_bias_cm=float(np.mean([x["height_bias_cm"] for x in rows])),
                radius_rms_cm=float(np.mean([x["radius_rms_cm"] for x in rows])),
                radius_bias_cm=float(np.mean([x["radius_bias_cm"] for x in rows])),
                look_mean_deg=float(np.mean([x["look_mean_deg"] for x in rows])),
                speed_mean=float(np.nanmean([x["speed_mean"] for x in rows])),
                frac_vz03_mean=float(np.mean([x["frac_vz03"] for x in rows])),
                frac_vz03_min=float(min(x["frac_vz03"] for x in rows)),
                frac_vz03_after1s_mean=float(np.mean([x["frac_vz03_after1s"] for x in rows])),
                vz_absmax=float(max(x["vz_absmax"] for x in rows)), vz_absmax_after2s=float(max(x["vz_absmax_after2s"] for x in rows)),
                n_over_08=sum(x["t_over_08"] is not None for x in rows),
                growth_median=float(np.median(g)) if g else None,
                df_mean=float(np.mean([x["df_mean"] for x in rows])),
                u_p05=float(np.median([x["u_p05"] for x in rows])), u_p95=float(np.median([x["u_p95"] for x in rows])),
                u_min=float(min(x["u_min"] for x in rows)), u_max=float(max(x["u_max"] for x in rows)))
    print(f"== {pol:6s} {setting:8s}（{el:.0f} s）撐滿 {summ['n_full']}/{N}、繞完一圈 {summ['n_lap']}/{N}"
          f"（平均 {summ['lap_mean_s'] if summ['lap_mean_s'] is None else round(summ['lap_mean_s'], 1)} s）、"
          f"|vz|≤0.3 {summ['frac_vz03_mean'] * 100:.1f}%（最差一架 {summ['frac_vz03_min'] * 100:.1f}%）、"
          f"高度 RMS {summ['height_rms_cm']:.1f} cm（偏差 {summ['height_bias_cm']:+.1f}）、半徑 RMS {summ['radius_rms_cm']:.1f}、"
          f"|vz| 最大 {summ['vz_absmax']:.2f}（2 s 後 {summ['vz_absmax_after2s']:.2f}）、>0.8 {summ['n_over_08']} 架、"
          f"放大 {summ['growth_median'] if summ['growth_median'] is None else round(summ['growth_median'], 2)}、"
          f"|Δf| {summ['df_mean']:.4f}、油門 5–95% {summ['u_p05']:.2f}–{summ['u_p95']:.2f}", flush=True)
    for x in rows:
        if not x["full"] or x["lap_time_s"] is None:
            print(f"     台{x['env']:2d} {'順' if x['task'] == 0 else '逆'} 存活 {x['steps']} 步 {x['end']}、繞了 {x['swept_deg']:+.0f}°", flush=True)
    return summ, rows


results = []
for pol in POL:
    for setting in a.settings:
        summ, rows = run(pol, setting)
        results.append(dict(summary=summ, rows=rows))
json.dump(dict(policies=POL, settings={s: SETTINGS[s] for s in a.settings}, protocol=a.protocol, n=N, steps=T, seed=a.seed,
               dr=not a.no_dr, stochastic_init=not a.no_stochastic_init, results=results),
          open(os.path.join(OUT, "accept.json"), "w"), ensure_ascii=False, indent=1)

# ---------------- 表與通過判斷
lines = [f"驗收（protocol {a.protocol}，{N} 架 = 順 {n} + 逆 {n}，{T} 步，種子 {a.seed}，"
         f"質量推力隨機 {'開' if not a.no_dr else '關'}、起點擾動 {'開' if not a.no_stochastic_init else '關'}）",
         f"{'policy':7s} {'設定':8s} {'撐滿':>5s} {'繞完':>5s} {'一圈s':>6s} {'|vz|≤.3 平均/最差':>16s} {'高度RMS':>7s} {'偏差':>6s} "
         f"{'半徑RMS':>7s} {'|vz|max':>7s} {'2s後':>5s} {'>0.8':>4s} {'放大':>5s} {'|Δf|':>6s} {'油門5–95%':>10s}"]
for res in results:
    s = res["summary"]
    lines.append(f"{s['policy']:7s} {s['setting']:8s} {s['n_full']:2d}/{N:<2d} {s['n_lap']:2d}/{N:<2d} "
                 f"{(s['lap_mean_s'] or float('nan')):6.1f} {s['frac_vz03_mean'] * 100:7.1f}/{s['frac_vz03_min'] * 100:5.1f}%  "
                 f"{s['height_rms_cm']:6.1f} {s['height_bias_cm']:+6.1f} {s['radius_rms_cm']:7.1f} {s['vz_absmax']:7.2f} "
                 f"{s['vz_absmax_after2s']:5.2f} {s['n_over_08']:4d} {(s['growth_median'] or float('nan')):5.2f} {s['df_mean']:6.4f} "
                 f"{s['u_p05']:.2f}–{s['u_p95']:.2f}")
lines.append("")
lines.append(f"通過判斷（v2 以外的每個 policy；標準：每架 |vz|≤0.3 的時間 ≥ 95%、{N}/{N} 在 35 s 內繞完、"
             f"高度誤差 ≈ v2（v2 原評估 4.7 cm）、fix1019 不振盪）")
ref = {r["summary"]["setting"]: r["summary"] for r in results if r["summary"]["policy"] == "v2"}
for res in results:
    s = res["summary"]
    if s["policy"] == "v2":
        continue
    ok_vz = s["frac_vz03_min"] >= 0.95
    ok_lap = s["n_lap"] == N
    v2h = ref.get(s["setting"], ref.get("off", {})).get("height_rms_cm") if ref else None
    osc = s["setting"] != "fix1019" or (s["n_over_08"] == 0 and s["vz_absmax_after2s"] < 0.5)
    lines.append(f"  {s['policy']:7s} {s['setting']:8s} |vz|≤0.3 每架≥95%：{'通過' if ok_vz else '沒通過'}（最差 {s['frac_vz03_min'] * 100:.1f}%）；"
                 f"繞完：{'通過' if ok_lap else '沒通過'}（{s['n_lap']}/{N}）；高度 RMS {s['height_rms_cm']:.1f} cm"
                 + (f"（同設定 v2 {v2h:.1f}）" if v2h is not None else "")
                 + (f"；不振盪：{'通過' if osc else '沒通過'}" if s["setting"] == "fix1019" else ""))
txt = "\n".join(lines)
open(os.path.join(OUT, "accept_table.txt"), "w").write(txt + "\n")
print("\n" + txt)

# ---------------- 圖（文字用英文；dataviz 參考色盤：類別色固定順序、只用前兩色）
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"text.color": "#0b0b0b", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "axes.edgecolor": "#8a8984", "grid.color": "#e6e5e1",
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]   # 參考色盤固定順序
PCOL = {pol: CAT[j % len(CAT)] for j, pol in enumerate(POL)}
if a.plot_policies:
    PPOL = [p for p in a.plot_policies if p in POL]
elif len(POL) <= 3:
    PPOL = list(POL)
else:
    PPOL = [p for p in POL if p != "v2"][:2] + (["v2"] if "v2" in POL else [])
SER = {(r["summary"]["policy"], r["summary"]["setting"]): np.load(os.path.join(OUT, f"series_{r['summary']['policy']}_{r['summary']['setting']}.npz"))
       for r in results}
SUM = {(r["summary"]["policy"], r["summary"]["setting"]): r["summary"] for r in results}


def vz_grid(sets, fname, title, tmax):
    sets = [s for s in sets if any((p, s) in SER for p in PPOL)]
    if not sets:
        return
    fig, axs = plt.subplots(len(sets), len(PPOL), figsize=(6.5 * len(PPOL), 2.9 * len(sets)), squeeze=False, sharex=True)
    for i, st in enumerate(sets):
        for j, pol in enumerate(PPOL):
            ax = axs[i][j]
            if (pol, st) not in SER:
                ax.axis("off")
                continue
            S = SER[(pol, st)]
            for e in range(N):
                ax.plot(S["t"], S["vz"][:, e], color=PCOL[pol], lw=0.7, alpha=0.6)
            for hv in (0.3, -0.3):
                ax.axhline(hv, color="#52514e", lw=0.8, ls=":")
            for hv in (0.8, -0.8):
                ax.axhline(hv, color="#52514e", lw=0.8, ls="--")
            s = SUM[(pol, st)]
            ax.set_title(f"{pol} | {st}: |vz|<=0.3 {s['frac_vz03_mean'] * 100:.1f}% (worst {s['frac_vz03_min'] * 100:.1f}%), "
                         f"laps {s['n_lap']}/{N}, flew full {s['n_full']}/{N}", fontsize=9)
            ax.set_ylim(-1.5, 1.5)
            ax.set_xlim(0, tmax)
            ax.grid(alpha=0.6)
            if j == 0:
                ax.set_ylabel("vz (m/s)")
            if i == len(sets) - 1:
                ax.set_xlabel("time (s), 0 = first policy step")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=80)
    plt.close(fig)
    print(f"圖 → {os.path.join(OUT, fname)}")


vz_grid(MAIN, "accept_vz_main.png", f"Vertical speed, {N} drones each ({a.protocol} conditions); dotted +-0.3, dashed +-0.8 (on-board safety stop)", T * DT)
vz_grid([s for s in a.settings if s not in MAIN], "accept_vz_range.png",
        "Vertical speed at the ends of the training range (first 10 s); dotted +-0.3, dashed +-0.8", 10.0)

# 指標並排：每個設定一組，每個 policy 一根（單一 y 軸；三張子圖分開三種量）
sets = [s for s in a.settings if any((p, s) in SUM for p in POL)]
fig, axs = plt.subplots(3, 1, figsize=(max(8, 1.1 * len(sets) * len(POL)), 10), sharex=True)
xs = np.arange(len(sets))
w = 0.8 / len(POL)
for j, pol in enumerate(POL):
    xo = xs - 0.4 + w * (j + 0.5)
    vals = [[SUM[(pol, s)]["frac_vz03_mean"] * 100 if (pol, s) in SUM else np.nan for s in sets],
            [SUM[(pol, s)]["n_lap"] if (pol, s) in SUM else np.nan for s in sets],
            [SUM[(pol, s)]["height_rms_cm"] if (pol, s) in SUM else np.nan for s in sets]]
    for ax, v in zip(axs, vals):
        ax.bar(xo, v, width=w * 0.92, color=PCOL[pol], label=pol)
axs[0].axhline(95, color="#52514e", lw=0.8, ls="--")
axs[0].set_ylabel("time with |vz| <= 0.3 m/s (%)")
axs[0].set_ylim(0, 100)
axs[1].axhline(N, color="#52514e", lw=0.8, ls="--")
axs[1].set_ylabel(f"laps done in 35 s (of {N})")
axs[2].axhline(4.7, color="#52514e", lw=0.8, ls="--")
axs[2].set_ylabel("height RMS error (cm)")
axs[2].set_xticks(xs)
axs[2].set_xticklabels(sets)
for ax in axs:
    ax.grid(alpha=0.6, axis="y")
axs[0].legend(fontsize=9, loc="lower left")
axs[0].set_title(f"Acceptance metrics per simulator setting ({a.protocol} conditions); dashed = pass line (height: v2's 4.7 cm)", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "accept_metrics.png"), dpi=80)
plt.close(fig)
print(f"圖 → {os.path.join(OUT, 'accept_metrics.png')}\nJSON → {os.path.join(OUT, 'accept.json')}")
