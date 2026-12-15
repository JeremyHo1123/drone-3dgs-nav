#!/usr/bin/env python3
"""
（桌機執行）把訓練好的繞箱子 policy 轉成機載部署包 bundle/：

  bundle/weights.pt              純張量與設定（state_dict），不含程式物件；任何 PyTorch 版本都能讀
  bundle/clip-vit-base-patch16/  CLIP 影像編碼器（config.json、preprocessor_config.json、model.safetensors）
  bundle/reference.pt            用真正的訓練環境（DroneVLAOrbitEnv）跑兩段 40 步的逐步紀錄，當比對標準答案

reference 的條件：單台、標稱質量推力（不隨機）、不加觀測雜訊、VAE 用平均值、起點方位 270°（箱子南方）、
Task 0（順時針）與 Task 1（逆時針）各一段。逐步記下影像（256×144）、狀態、觀測、VLM 特徵、歷史、
Actor 原始輸出、濾波後動作、VAE latent、處理後的動作。

--cfg 必填（2026-09-29）：訓練這個 checkpoint 用的設定檔。它決定環境的 env_hyper，也就是觀測格式
（v2 的 ORBIT_OBS_FRAME=heading）。meta["obs_frame"] 寫進 weights.pt，機上 orbit_runtime.py 依它組觀測；
reference 也用同一個環境產生，parity_check.py 才驗得出觀測格式對不對。
checkpoint 旁邊有訓練時存的 cfg.yaml 時，會比對兩者的 env_hyper，不一致就停下（v2 權重配 v1 設定不會報錯、只會飛錯）。

用法：
  v2（2026-09-27）：~/anaconda3/envs/droneenv/bin/python deploy/orbit_policy/export_bundle.py \
        --ckpt repos/grad_nav/examples/logs/DroneVLAOrbitEnv/gradnav_MoE/sunny_baseball_field/09-26-2026-17-05-22/final_policy.pt \
        --cfg examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml
  v1（2026-09-22）：--ckpt repos/grad_nav/examples/logs/DroneVLAOrbitEnv/from_pro6000/final_policy.pt \
        --cfg examples/cfg/gradnav_vla_moe/drone_orbit_sunny.yaml --out deploy/orbit_policy/bundle_v1
  v3（2026-10-20，pro 6000；加真機延遲重新訓練，見 notes/11-orbit-latency-sim.md）：
        --ckpt <v3 選定的 checkpoint> --cfg examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v3_latency.yaml \
        --out ~/drone/runs/bundle_v3 --reference-latency off

延遲模型（2026-10-20 加）：--cfg 的 env_hyper 有 LATENCY_MODEL 時（v3），meta 另外寫入 thrust_exponent（= LATENCY_MODEL 的
p_prog，機上程式把推力比例換成油門的次方，v3 是 1.3）、t_hover_prog、latency_model（整份設定）與 reference_latency。
**機上程式 orbit_runtime.py 目前不讀這些 meta**（thrust_exponent 是建構參數，預設 1.67）：部署 v3 前機上要另外改成 1.3。
--reference-latency：reference 用不用延遲模型。cfg（預設 = 原本的行為：照 --cfg 的 env_hyper，v3 會開、每段隨機抽參數）；
off：關掉延遲模型，用原本的物理錄 reference。parity_check.py 每步把記下的影像與狀態餵給機上程式比對，物理怎麼算不影響比對，
off 的 reference 不含隨機的延遲參數、比較好重現。沒有 LATENCY_MODEL 的設定（v1、v2）兩者相同。

v4（2026-10-30，notes/12-orbit-v4-height-integrator.md）：--cfg 的 env_hyper 有 HEIGHT_INTEGRATOR、ORBIT_START_MODE 時，
meta 另外寫入 height_integrator（整份設定）、start_mode、start_cmd（回合開頭的指令）；reference 照同樣的開頭錄
（deploy_warm：VAE 歷史放 5 份開頭的觀測、LPF 從懸停動作開始），每步多記 fI（積分器的推力修正）與 thrust_total
（送進物理的推力 = clamp(proc 的推力 + fI, 0, 0.5)），parity_check.py 比對機上程式算的一樣不一樣。
  v4：--ckpt <v4 選定的 checkpoint> --cfg examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v4_integrator.yaml \
        --out ~/drone/runs/bundle_v4 --reference-latency off
"""
import argparse
import hashlib
import math
import os
import shutil
import sys

import torch
import yaml

ROOT = os.path.expanduser("~/drone")
GN = f"{ROOT}/repos/grad_nav"
HERE = os.path.dirname(os.path.abspath(__file__))
CLIP_SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--openai--clip-vit-base-patch16/snapshots")

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--cfg", required=True, help="訓練這個 checkpoint 用的設定檔（相對於 repos/grad_nav 或絕對路徑）")
ap.add_argument("--out", default=os.path.join(HERE, "bundle"))
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--start-deg", type=float, default=270.0)
ap.add_argument("--reference-latency", choices=["cfg", "off"], default="cfg",
                help="reference 用不用延遲模型：cfg = 照 --cfg（原本的行為），off = 關掉（見檔頭）")
a = ap.parse_args()
ckpt = a.ckpt if os.path.isabs(a.ckpt) else os.path.join(ROOT, a.ckpt)
cfg_path = a.cfg if os.path.isabs(a.cfg) else os.path.join(GN, a.cfg)
cfg = yaml.safe_load(open(cfg_path))
train_cfg = os.path.join(os.path.dirname(ckpt), "cfg.yaml")        # 訓練時 algorithms/gradnav_vla_moe.py 存的


class _SkipPythonTags(yaml.SafeLoader):
    """訓練時存的 cfg.yaml 夾著 Python 物件（例如 !!python/object/apply:torch.device）；只讀 env_hyper，其餘當 None。"""


_SkipPythonTags.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)
if os.path.exists(train_cfg):
    eh_train = yaml.load(open(train_cfg), Loader=_SkipPythonTags)["params"]["env_hyper"]
    if eh_train != cfg["params"]["env_hyper"]:
        sys.exit(f"停止：--cfg 的 env_hyper 和訓練時存的 {train_cfg} 不一致\n  --cfg ：{cfg['params']['env_hyper']}\n"
                 f"  訓練時：{eh_train}\n觀測格式會對不上（不會報錯、只會飛錯），請改用訓練時的設定檔")
    print(f"env_hyper 與訓練時存的 cfg.yaml 一致：{eh_train}")
else:
    print(f"注意：{os.path.dirname(ckpt)} 沒有訓練時的 cfg.yaml，無法自動確認 --cfg 對不對；"
          f"這次用 {cfg_path} 的 env_hyper：{cfg['params']['env_hyper']}")
os.makedirs(a.out, exist_ok=True)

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
                            env_hyper=cfg["params"]["env_hyper"])
# utils/gs_local.py 匯入時設了 set_float32_matmul_precision('high')（TF32，約 3 位有效數字）。
# 機上推論用完整 FP32，reference 也改回完整精度，比對時才分得出「程式邏輯錯」與「浮點誤差」。
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
env.visual_net = visual_net
env.vlm.img_proj, env.vlm.txt_proj, env.vlm.fc = img_proj, txt_proj, vlm_fc
env.obs_noise_level = 0.0
lat_cfg = cfg["params"]["env_hyper"].get("LATENCY_MODEL", None)
if a.reference_latency == "off" and getattr(env, "cmd_latency", None) is not None:
    env.cmd_latency = None                  # reference 用原本的物理（step() 走 run_simulation）
print(f"延遲模型：設定檔 {'有' if lat_cfg else '沒有'} LATENCY_MODEL；reference 錄製時 "
      f"{'開' if getattr(env, 'cmd_latency', None) is not None else '關'}（--reference-latency {a.reference_latency}）")
hint = getattr(env, "height_integrator", None)          # v4：高度積分器（沒有 = None）
start_mode = getattr(env, "start_mode", "upstream")      # v4：回合開頭方式
print(f"v4：高度積分器 {'有 ' + str(hint.cfg) if hint is not None else '沒有'}；回合開頭 {start_mode}")
task_names = list(env.task_table.keys())

# ---------------- 文字向量：與訓練時 VLM.forward 同一條路（processor + CLIPModel，兩句一起 padding）
with torch.no_grad():
    dummy = torch.zeros(2, 3, 224, 224, device=dev)
    inp = env.vlm.processor(text=task_names, images=dummy, return_tensors="pt", do_rescale=False, padding=True)
    inp = {k: v.to(dev) for k, v in inp.items()}
    out = env.vlm.model(**inp)
    text_embeds = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
    # 單句算（不 padding）要相同，確認 padding 不影響
    for i, n in enumerate(task_names):
        i1 = env.vlm.processor(text=[n], images=dummy[:1], return_tensors="pt", do_rescale=False, padding=True)
        o1 = env.vlm.model(**{k: v.to(dev) for k, v in i1.items()})
        t1 = o1.text_embeds / o1.text_embeds.norm(dim=-1, keepdim=True)
        print(f"text embed「{n[:9]}」單句 vs 兩句一起：最大差 {float((t1[0] - text_embeds[i]).abs().max()):.2e}")

# ---------------- weights.pt
nom_frac = float((env.hover_thrust / env.max_thrust)[0])
sha = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
weights = dict(
    meta=dict(source_ckpt=ckpt, source_sha256=sha, task_names=task_names,
              orbit_center=list(env.ORBIT_CENTER), orbit_radius=env.orbit_radius, orbit_height=env.orbit_height,
              orbit_speed=env.orbit_speed, dt=env.dt, vlm_every=10, lpf_alpha=0.5, text_alpha=float(env.vlm.text_alpha),
              br_delay_factor=float(env.br_delay_factor), thrust_delay_factor=float(env.thrust_delay_factor),
              hover_thrust_frac=nom_frac, mass_nominal=float(env.mass[0]), max_thrust_nominal=float(env.max_thrust[0]),
              render_hw=[144, 256], camera_fx_fy_cx_cy_640x360=[344.704, 344.737, 319.146, 180.512],
              obs_frame=env.obs_frame, source_cfg=cfg_path, env_hyper=dict(cfg["params"]["env_hyper"]),
              obs_layout=("z, vz, tilt_quat(x,y,z,w; yaw removed, w>=0), actions(4), prev_actions(4), "
                          "heading_frame_vel(fwd,left,up), visual(32), latent(24)") if env.obs_frame == "heading" else
                         "z, vz, quat(x,y,z,w), actions(4), prev_actions(4), lin_vel(3), visual(32), latent(24)",
              **(dict(thrust_exponent=float(lat_cfg.get("p_prog", 1.3)), t_hover_prog=float(lat_cfg.get("t_hover_prog", 0.65)),
                      latency_model=dict(lat_cfg), reference_latency=a.reference_latency) if lat_cfg else {}),
              **(dict(height_integrator=dict(hint.cfg, enabled=True)) if hint is not None else {}),
              **(dict(start_mode=start_mode, start_cmd=[float(x) for x in env.start_cmd_deploy])
                 if start_mode != "upstream" else {})),
    dims=dict(num_obs=env.num_obs, num_history=env.num_history, num_latent=env.num_latent,
              vlm_dim=env.vlm_feature_dim, visual_dim=env.visual_feature_size, num_actions=env.num_actions),
    cfg_network=cfg["params"]["network"], vae_cfg=cfg["params"]["vae"],
    actor={k: v.detach().cpu() for k, v in actor.state_dict().items()},
    vae={k: v.detach().cpu() for k, v in vae.state_dict().items()},
    visual_net={k: v.detach().cpu() for k, v in visual_net.state_dict().items()},
    img_proj={k: v.detach().cpu() for k, v in img_proj.state_dict().items()},
    txt_proj={k: v.detach().cpu() for k, v in txt_proj.state_dict().items()},
    vlm_fc={k: v.detach().cpu() for k, v in vlm_fc.state_dict().items()},
    obs_rms_mean=obs_rms.mean.detach().cpu(), obs_rms_var=obs_rms.var.detach().cpu(),
    text_embeds=text_embeds.detach().cpu(),
)
torch.save(weights, os.path.join(a.out, "weights.pt"))
print(f"weights.pt：num_obs {env.num_obs}、觀測格式 obs_frame={env.obs_frame}、hover_thrust_frac {nom_frac:.4f}、"
      f"來源 sha256 {sha[:12]}…" + (f"、thrust_exponent {weights['meta']['thrust_exponent']}" if lat_cfg else ""))

# ---------------- CLIP 影像編碼器檔案
cdst = os.path.join(a.out, "clip-vit-base-patch16")
os.makedirs(cdst, exist_ok=True)
for fn in ("config.json", "preprocessor_config.json", "model.safetensors"):
    src = [os.path.join(CLIP_SNAP, s, fn) for s in os.listdir(CLIP_SNAP) if os.path.exists(os.path.join(CLIP_SNAP, s, fn))][0]
    shutil.copyfile(os.path.realpath(src), os.path.join(cdst, fn))

# ---------------- reference：逐步紀錄
stash = {}
_orig = env.process_GS_data


def _hook(depth_list, nerf_img):
    stash["img"] = nerf_img[0].detach().clone()
    return _orig(depth_list, nerf_img)


env.process_GS_data = _hook


def state_now():
    q = env.state_joint_q[0]
    return dict(z=float(q[2]), quat=[float(x) for x in q[3:7]], vel=[float(x) for x in env.state_joint_qd[0, 3:6]])


episodes = []
with torch.no_grad():
    for task in (0, 1):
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
        # 程式剛建立時 ObsHistBuffer 是 0；第二段之前把它清掉，兩段都從同樣的初始條件開始
        env.obs_hist_buf.buffer.zero_()
        lpf = None
        if start_mode == "deploy_warm":
            # v4：和訓練的回合開頭、機上 reset() 一樣：歷史放 5 份開頭的觀測、LPF 從懸停動作開始
            env.obs_hist_buf.buffer = env.vae_obs_buf.detach().unsqueeze(1).repeat(1, env.num_history, 1).clone()
            lpf = torch.tensor([[0.0, 0.0, 0.0, float(env.start_cmd_deploy[3]) / 0.25 - 1.0]], device=dev)
        ep = dict(task=task, images=[stash["img"].cpu()], states=[state_now()], obs=[env.obs_buf[0].cpu().clone()],
                  vae_obs=[env.vae_obs_buf[0].cpu().clone()], vlm=[env.vlm_feature[0].cpu().clone()],
                  visual=[env.visual_info[0].cpu().clone()], mu=[], act=[], z=[], hist=[], proc=[], fI=[], thrust_total=[])
        obs, vlm = env.obs_buf.clone(), env.vlm_feature.clone()
        hist = env.obs_hist_buf.get_concatenated().clone()      # 全 0（v1～v3、deploy）或 5 份開頭的觀測（deploy_warm）
        for t in range(a.steps):
            mu, _, _, _ = actor(obs_rms.normalize(obs), vlm, deterministic=True)
            act = torch.tanh(mu)
            lpf = act.clone() if lpf is None else 0.5 * act + 0.5 * lpf
            z_mu = vae.encode(hist)[0]
            obs, priv, hist, _, rew, done, vlm, _ = env.step(lpf, z_mu)
            assert int(done[0]) == 0, "reference 回合中途結束"
            obs, vlm, hist = obs.clone(), vlm.clone(), hist.clone()
            ep["mu"].append(mu[0].cpu()); ep["act"].append(lpf[0].cpu().clone()); ep["z"].append(z_mu[0].cpu())
            ep["hist"].append(hist[0].cpu()); ep["proc"].append(env.actions[0].cpu().clone())
            fI = float(hint.f_I[0]) if hint is not None else 0.0            # 這一步用的積分器修正
            ep["fI"].append(torch.tensor(fI)); ep["thrust_total"].append(torch.tensor(min(max(float(env.actions[0, 3]) + fI, 0.0), 0.5)))
            ep["images"].append(stash["img"].cpu()); ep["states"].append(state_now())
            ep["obs"].append(obs[0].cpu()); ep["vae_obs"].append(env.vae_obs_buf[0].cpu().clone())
            ep["vlm"].append(vlm[0].cpu()); ep["visual"].append(env.visual_info[0].cpu().clone())
        for k in ("images", "obs", "vae_obs", "vlm", "visual", "mu", "act", "z", "hist", "proc", "fI", "thrust_total"):
            ep[k] = torch.stack(ep[k])
        th = [math.degrees(math.atan2(s["quat"][2], s["quat"][3]) * 2) for s in ep["states"]]
        print(f"reference Task {task}：{a.steps} 步，影像 {tuple(ep['images'].shape)}，"
              f"最後推力指令 {float(ep['proc'][-1, 3]):.3f}，四元數 w 範圍 {min(s['quat'][3] for s in ep['states']):+.3f}"
              f"～{max(s['quat'][3] for s in ep['states']):+.3f}")
        episodes.append(ep)

# CLIPProcessor 對 224×224 張量的處理 = 只做正規化？（Jetson 端用手寫正規化取代 processor）
with torch.no_grad():
    img = episodes[0]["images"][0].to(dev).permute(2, 0, 1).unsqueeze(0)
    img224 = torch.nn.functional.adaptive_avg_pool2d(img, (224, 224))
    pv = env.vlm.processor(text=[task_names[0]], images=img224, return_tensors="pt", do_rescale=False,
                           padding=True)["pixel_values"].to(dev)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
    manual = (img224 - mean) / std
    pv_diff = float((pv - manual).abs().max())
    m = env.vlm.model
    clip_embeds = m.visual_projection(m.vision_model(pixel_values=pv).pooler_output)   # = CLIPModel 的 image_embeds
print(f"CLIPProcessor vs 手寫正規化：最大差 {pv_diff:.2e}")
torch.save(dict(episodes=episodes, pixel_values_processor=pv.cpu(), pixel_values_manual=manual.cpu(),
                image224=img224.cpu(), clip_image_embeds=clip_embeds.cpu()), os.path.join(a.out, "reference.pt"))
sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(a.out) for f in fs)
print(f"寫出 {a.out}（{sz / 1e6:.0f} MB）")
