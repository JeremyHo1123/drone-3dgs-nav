#!/usr/bin/env python3
"""
確認這台機器的訓練環境和「訓練 v2 時」相同：用 deploy/orbit_policy/export_bundle.py 產生 reference.pt 的
同一套步驟重跑兩段 40 步（順、逆時針），逐步和 deploy/orbit_policy/bundle/reference.pt 比對。

本專案新增（2026-10-19，pro 6000）。背景：繞箱子 policy 第一次實飛上下振盪，要在訓練模擬器加入真機延遲
（notes/11-orbit-latency-sim.md）。動手前先確認 pro 6000 的程式與 v2 訓練時一致；改完再確認延遲模型關閉時
與改之前逐步完全相同（--save／--compare-to）。

步驟與 export_bundle.py 相同（建立順序、精度設定、亂數使用順序都一樣），只是不寫部署包。兩種模式：

  --mode forced（預設）：每一步把狀態（z、四元數、速度）與 3DGS 畫面強制換成 reference 記下的值，
      其他全部用這台的環境程式算（混合指令、觀測、影像特徵、VLM、歷史、VAE、Actor）。和 deploy/parity_check.py
      同一個想法，只是用真正的訓練環境。不經過物理模擬，所以和隨機雜訊無關，換一張顯示卡也比得起來。
      物理模擬（envs/assets/quadrotor_dynamics_advanced.py）不在這個比對裡（reference 沒記角速度，也還原不了雜訊）。
  --mode closed：照 export_bundle.py 整段重跑（物理照算）。物理每小步的雜訊（推力、角速度各 0.01）來自亂數，
      而**建立環境的過程中有套件用系統亂數重設了種子**（2026-10-19 實測：每次執行的 CPU、GPU 種子都不同），
      所以 reference.pt 的雜訊序列沒有人能重現：第 1 步完全相同（指令差 3e-8），第 1 步的物理之後就分岔
      （上下速度差約 0.01 m/s，就是兩組不同雜訊的差），同一台機器跑兩次也一樣。
      加 --seed N（回合開始前 torch.manual_seed）後同一台機器兩次逐步完全相同（差 0），
      用來確認改程式前後物理沒變（--save／--compare-to）。

比對：影像、狀態（z、四元數、速度）、觀測、VAE 觀測、VLM 特徵、視覺特徵、Actor 原始輸出、濾波後動作、
VAE latent、歷史、處理後的動作（= 送飛控的角速度與推力指令）。
判定：送飛控的指令最大差 < --tol（預設 1e-3）且 Actor 原始輸出最大差 < --tol → PASS。

用法（pro 6000）：
  ~/anaconda3/envs/droneenv/bin/python ~/drone/tools/check_v2_reference.py                  # forced，完整 FP32
  加 --tf32：矩陣乘法用訓練時的 TF32（utils/gs_local.py 匯入時設 'high'）；export 時是完整 FP32
  加 --mode closed --save <檔>：存下整段重跑的逐步結果；--compare-to <檔>：和另一次重跑逐步比（應完全相同）
  加 --latency-off-explicit：env_hyper 明寫 LATENCY_MODEL: {enabled: False}（確認「明寫關閉」也和原本相同）
  加 --env-hyper-json：再加進 env_hyper 的其他設定（2026-10-29，v4 的 HEIGHT_INTEGRATOR、ORBIT_START_MODE 明寫關閉的檢查用）
"""
import argparse
import hashlib
import math
import os
import sys

import torch
import yaml

ROOT = os.path.expanduser("~/drone")
GN = f"{ROOT}/repos/grad_nav"
V2_CKPT = "repos/grad_nav/examples/logs/DroneVLAOrbitEnv/gradnav_MoE/sunny_baseball_field/09-26-2026-17-05-22/final_policy.pt"
V2_CFG = "examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml"
V2_SHA = "8fc440b8df443337536af18bddc0edf736f378937f05eb1981b077361c33aa77"
KEYS = ["images", "obs", "vae_obs", "vlm", "visual", "mu", "act", "z", "hist", "proc"]
KEY_ZH = {"images": "影像", "obs": "觀測", "vae_obs": "VAE 觀測", "vlm": "VLM 特徵", "visual": "視覺特徵",
          "mu": "Actor 原始輸出", "act": "濾波後動作", "z": "VAE latent", "hist": "歷史", "proc": "送飛控的指令",
          "state_z": "狀態 z", "state_quat": "狀態四元數", "state_vel": "狀態速度"}

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=V2_CKPT)
ap.add_argument("--cfg", default=V2_CFG)
ap.add_argument("--reference", default=f"{ROOT}/deploy/orbit_policy/bundle/reference.pt")
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--start-deg", type=float, default=270.0)
ap.add_argument("--tf32", action="store_true")
ap.add_argument("--tol", type=float, default=1e-3)
ap.add_argument("--save")
ap.add_argument("--compare-to")
ap.add_argument("--latency-off-explicit", action="store_true")
ap.add_argument("--latency-json", default=None,
                help='env_hyper 的 LATENCY_MODEL，JSON 字串，例如 \'{"enabled": true, "delay": true, "delay_ms": 0, '
                     '"jitter_ms": 0, "motor": false}\'（延遲 0 時應和原本逐步完全相同）')
ap.add_argument("--env-hyper-json", default=None,
                help='（2026-10-29 加，v4）再加進 env_hyper 的設定，JSON 字串，例如 \'{"HEIGHT_INTEGRATOR": {"enabled": false}, '
                     '"ORBIT_START_MODE": "upstream"}\'（明寫關閉時應和原本逐步完全相同）')
ap.add_argument("--mode", choices=["forced", "closed"], default="forced")
ap.add_argument("--seed", type=int, default=None,
                help="回合開始前 torch.manual_seed(N)。closed 模式在同一台機器前後比對時要設（不設時每次執行的物理雜訊不同）")
a = ap.parse_args()
ckpt = a.ckpt if os.path.isabs(a.ckpt) else os.path.join(ROOT, a.ckpt)
cfg_path = a.cfg if os.path.isabs(a.cfg) else os.path.join(GN, a.cfg)
cfg = yaml.safe_load(open(cfg_path))
env_hyper = dict(cfg["params"]["env_hyper"])
if a.latency_off_explicit:
    env_hyper["LATENCY_MODEL"] = {"enabled": False}
if a.latency_json:
    import json
    env_hyper["LATENCY_MODEL"] = json.loads(a.latency_json)
if a.env_hyper_json:
    import json
    env_hyper.update(json.loads(a.env_hyper_json))

sha = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
print(f"checkpoint {ckpt}\n  sha256 {sha}（{'= v2' if sha == V2_SHA else '不是 v2！'}）")
bundle_w = os.path.join(os.path.dirname(a.reference), "weights.pt")
if os.path.exists(bundle_w):
    src_sha = torch.load(bundle_w, map_location="cpu", weights_only=True)["meta"].get("source_sha256")
    print(f"部署包 weights.pt 的來源 sha256 {src_sha}（{'= 這個 checkpoint' if src_sha == sha else '和這個 checkpoint 不同！'}）")
ref = torch.load(a.reference, map_location="cpu", weights_only=True)
print(f"模式 {a.mode}；精度：{'TF32（訓練時）' if a.tf32 else '完整 FP32（export_bundle.py 產生 reference 時）'}；env_hyper：{env_hyper}")

# ---------------- 以下照 export_bundle.py 的順序
sys.path.insert(0, GN)
os.chdir(GN)
import envs  # noqa: E402
import models.actor_vla_moe  # noqa: E402,F401
import models.critic_vla_mlp  # noqa: E402,F401

dev = "cuda:0"
ck = torch.load(ckpt, map_location=dev, weights_only=False)
actor, obs_rms, vae, visual_net, img_proj, txt_proj, vlm_fc = ck[0], ck[3], ck[4], ck[5], ck[6], ck[7], ck[8]
for m in (actor, vae, visual_net, img_proj, txt_proj, vlm_fc):
    m.eval()

env = envs.DroneVLAOrbitEnv(render=False, device=dev, num_envs=1, seed=0, episode_length=700, no_grad=True,
                            stochastic_init=False, MM_caching_frequency=cfg["params"]["diff_env"]["MM_caching_frequency"],
                            map_name=cfg["params"]["config"]["map_name"], eval_task_id=0,
                            env_hyper=env_hyper)
if not a.tf32:
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
env.visual_net = visual_net
env.vlm.img_proj, env.vlm.txt_proj, env.vlm.fc = img_proj, txt_proj, vlm_fc
env.obs_noise_level = 0.0
task_names = list(env.task_table.keys())

# export_bundle.py 這裡算文字向量（CLIP 文字編碼，不用亂數）；照樣算一次，讓 GPU 上的執行順序也相同
with torch.no_grad():
    dummy = torch.zeros(2, 3, 224, 224, device=dev)
    inp = env.vlm.processor(text=task_names, images=dummy, return_tensors="pt", do_rescale=False, padding=True)
    inp = {k: v.to(dev) for k, v in inp.items()}
    out = env.vlm.model(**inp)
    for i, n in enumerate(task_names):
        i1 = env.vlm.processor(text=[n], images=dummy[:1], return_tensors="pt", do_rescale=False, padding=True)
        env.vlm.model(**{k: v.to(dev) for k, v in i1.items()})

stash = {}
_orig = env.process_GS_data


def _hook(depth_list, nerf_img):
    stash["img"] = nerf_img[0].detach().clone()
    return _orig(depth_list, nerf_img)


env.process_GS_data = _hook

# ---------------- forced 模式：畫面與物理換成 reference 記下的值
forced = {"ep": None, "t": 0, "img": 0}


class _RefRenderer:
    """取代 env.gs：render() 回傳 reference 第 forced["img"] 張畫面（深度只進 critic 的特權觀測，給常數）。"""

    def render(self, gs_pose):
        img = forced["ep"]["images"][forced["img"]].to(dev).unsqueeze(0)
        return torch.ones(img.shape[:3] + (1,), device=dev), img


def _ref_dynamics(position, velocity, orientation, angular_velocity, control_input):
    """取代 QuadrotorSimulator.run_simulation：下一步的狀態直接用 reference 記的（x、y 不變，角速度給 0：
    policy 的觀測沒有 x、y 與角速度）。四元數 reference 是 (x,y,z,w)，這裡要回傳 (w,x,y,z)。"""
    s = forced["ep"]["states"][forced["t"] + 1]
    pos = position.clone()
    pos[:, 2] = s["z"]
    vel = torch.tensor([s["vel"]], device=dev, dtype=velocity.dtype)
    q = s["quat"]
    quat_wxyz = torch.tensor([[q[3], q[0], q[1], q[2]]], device=dev, dtype=orientation.dtype)
    zeros = torch.zeros_like(velocity)
    return pos, vel, zeros, quat_wxyz, zeros, zeros


if a.mode == "forced":
    env.gs = _RefRenderer()
    env.quad_dynamics.run_simulation = _ref_dynamics


def state_now():
    q = env.state_joint_q[0]
    return dict(z=float(q[2]), quat=[float(x) for x in q[3:7]], vel=[float(x) for x in env.state_joint_qd[0, 3:6]])


_rs = torch.cuda.get_rng_state()
print(f"回合開始前的亂數狀態：CPU 種子 {torch.initial_seed()}、GPU 種子 {torch.cuda.initial_seed()}、"
      f"GPU 狀態 {hashlib.md5(_rs.numpy().tobytes()).hexdigest()[:12]}")
if a.seed is not None:
    torch.manual_seed(a.seed)
    print(f"已設定 torch.manual_seed({a.seed})")

episodes = []
with torch.no_grad():
    for task in (0, 1):
        forced["ep"] = ref["episodes"][task]
        forced["t"], forced["img"] = 0, 0
        env.reset()
        env.task_list[0] = task_names[task]
        env.orbit_dir = torch.tensor([env.task_table[task_names[task]]], device=dev)
        th0 = math.radians(a.start_deg)
        C = env.orbit_center
        env.state_joint_q[0, 0] = C[0] + env.orbit_radius * math.cos(th0)
        env.state_joint_q[0, 1] = C[1] + env.orbit_radius * math.sin(th0)
        env.state_joint_q[0, 2] = env.orbit_height
        psi = th0 + math.pi
        env.state_joint_q[0, 3:7] = torch.tensor([0, 0, math.sin(psi / 2), math.cos(psi / 2)], device=dev)
        env.state_joint_qd[:] = 0
        env.prev_lin_vel[:] = 0
        env.calculateObservations()
        env.obs_hist_buf.buffer.zero_()
        ep = dict(task=task, images=[stash["img"].cpu()], states=[state_now()], obs=[env.obs_buf[0].cpu().clone()],
                  vae_obs=[env.vae_obs_buf[0].cpu().clone()], vlm=[env.vlm_feature[0].cpu().clone()],
                  visual=[env.visual_info[0].cpu().clone()], mu=[], act=[], z=[], hist=[], proc=[])
        obs, vlm = env.obs_buf.clone(), env.vlm_feature.clone()
        hist = torch.zeros(1, env.num_obs * env.num_history, device=dev)
        lpf = None
        for t in range(a.steps):
            mu, _, _, _ = actor(obs_rms.normalize(obs), vlm, deterministic=True)
            act = torch.tanh(mu)
            lpf = act.clone() if lpf is None else 0.5 * act + 0.5 * lpf
            z_mu = vae.encode(hist)[0]
            forced["t"], forced["img"] = t, t + 1    # forced：這一步的物理回傳第 t+1 步的狀態，渲染用第 t+1 張畫面
            obs, priv, hist, _, rew, done, vlm, _ = env.step(lpf, z_mu)
            assert int(done[0]) == 0, "回合中途結束"
            obs, vlm, hist = obs.clone(), vlm.clone(), hist.clone()
            ep["mu"].append(mu[0].cpu()); ep["act"].append(lpf[0].cpu().clone()); ep["z"].append(z_mu[0].cpu())
            ep["hist"].append(hist[0].cpu()); ep["proc"].append(env.actions[0].cpu().clone())
            ep["images"].append(stash["img"].cpu()); ep["states"].append(state_now())
            ep["obs"].append(obs[0].cpu()); ep["vae_obs"].append(env.vae_obs_buf[0].cpu().clone())
            ep["vlm"].append(vlm[0].cpu()); ep["visual"].append(env.visual_info[0].cpu().clone())
        for k in KEYS:
            ep[k] = torch.stack(ep[k])
        episodes.append(ep)


def state_tensors(ep):
    s = ep["states"]
    return dict(state_z=torch.tensor([x["z"] for x in s]), state_quat=torch.tensor([x["quat"] for x in s]),
                state_vel=torch.tensor([x["vel"] for x in s]))


def compare(eps_a, eps_b, label):
    worst = {}
    per_step = []
    for ea, eb in zip(eps_a, eps_b):
        assert ea["task"] == eb["task"]
        for k in KEYS:
            worst[k] = max(worst.get(k, 0.0), float((ea[k].float() - eb[k].float()).abs().max()))
        sa, sb = state_tensors(ea), state_tensors(eb)
        for k in sa:
            worst[k] = max(worst.get(k, 0.0), float((sa[k] - sb[k]).abs().max()))
        per_step.append((ea["proc"].float() - eb["proc"].float()).abs().amax(dim=1))
    print(f"\n== {label}：各項最大絕對差（兩段 × {a.steps} 步）")
    for k, v in worst.items():
        print(f"  {KEY_ZH[k]:12s} {v:.3e}")
    for ep_i, ps in enumerate(per_step):
        marks = ", ".join(f"第{t + 1}步 {float(ps[t]):.1e}" for t in (0, 9, 19, 29, len(ps) - 1) if t < len(ps))
        print(f"  Task {eps_a[ep_i]['task']} 送飛控指令差隨步數：{marks}")
    return worst


w_ref = compare(episodes, ref["episodes"], f"和 {a.reference} 比")
ok = w_ref["proc"] < a.tol and w_ref["mu"] < a.tol
print(("PASS" if ok else "FAIL") + f"：送飛控的指令最大差 {w_ref['proc']:.2e}、Actor 原始輸出最大差 {w_ref['mu']:.2e}（門檻 {a.tol:g}）")

if a.compare_to:
    other = torch.load(a.compare_to, map_location="cpu", weights_only=False)
    w_o = compare(episodes, other["episodes"], f"和 {a.compare_to} 比")
    same = all(v == 0.0 for v in w_o.values())
    print("逐步完全相同（每一項差都是 0）" if same else "和另一次重跑有差異（見上表）")
    ok = ok and same
if a.save:
    os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
    torch.save(dict(episodes=episodes, ckpt=ckpt, sha256=sha, tf32=a.tf32, env_hyper=env_hyper), a.save)
    print(f"存檔 {a.save}")
sys.exit(0 if ok else 1)
