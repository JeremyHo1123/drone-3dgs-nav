#!/usr/bin/env python3
"""
比對：orbit_runtime.OrbitPolicy 重播 bundle/reference.pt，逐步算出的數值要與訓練環境記下的一樣。

reference.pt 是 export_bundle.py 用真正的 DroneVLAOrbitEnv 跑出來的（兩段 40 步：順時針、逆時針）。
這裡把同樣的影像與狀態餵給部署程式，比較每一步的：觀測、視覺特徵、VLM 特徵、Actor 原始輸出、
濾波後動作、VAE latent、歷史、處理後的動作（= 送給飛控的角速度與推力）。另外量每一步的耗時。

判定：送給飛控的指令（處理後的動作）最大差 < 1e-3 且 Actor 輸出最大差 < 1e-3 → PASS。
v4 部署包（有高度積分器，2026-10-30）另外比對積分器的 f_I 與送進物理的總推力，總推力也要 < 1e-3。
（桌機與 Jetson 的 GPU、PyTorch、transformers 版本不同，浮點誤差在 1e-5～1e-4 是正常的。）

用法：python parity_check.py [--bundle bundle] [--device cuda|cpu]
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from orbit_runtime import OrbitPolicy, SceneState  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default=os.path.join(HERE, "bundle_v4"), help="預設 bundle_v4（2026-10-30 起飛行預設用 v4；v2 在 bundle）")
ap.add_argument("--device", default=None)
ap.add_argument("--tol", type=float, default=1e-3)
ap.add_argument("--tf32", action="store_true", help="矩陣乘法用 TF32（診斷用；reference 是完整 FP32 產生的）")
a = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = a.tf32
torch.backends.cudnn.allow_tf32 = a.tf32        # PyTorch 預設卷積會用 TF32，這裡明確關掉（與 reference 相同）
ref = torch.load(os.path.join(a.bundle, "reference.pt"), map_location="cpu", weights_only=True)
# 2026-10-30：v3 起部署包 meta 記了 thrust_exponent／t_hover_prog，OrbitPolicy 要用一樣的值才會建立（不同就報錯，見 orbit_runtime.py）
meta = torch.load(os.path.join(a.bundle, "weights.pt"), map_location="cpu", weights_only=True)["meta"]
t0 = time.time()
pol = OrbitPolicy(a.bundle, instruction=0, device=a.device, canon_quat=False,
                  T_hover=meta.get("t_hover_prog", 0.65), thrust_exponent=meta.get("thrust_exponent", 1.67))
dev = pol.device
print(f"裝置 {dev}（{torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'}），torch {torch.__version__}，"
      f"載入 {time.time() - t0:.1f} s")
_ver = {"heading": "v2 起", "world": "v1"}.get(pol.obs_frame, "?")
_src = pol.meta.get("source_ckpt", "?")
print(f"部署包 {os.path.abspath(a.bundle)}：觀測格式 {pol.obs_frame}（{_ver}），"
      f"來源 {os.path.basename(os.path.dirname(_src))}/{os.path.basename(_src)}")
print(f"推力換算 T_hover {pol.T_hover}、thrust_exponent {pol.p}；高度積分器 {pol.hint if pol.hint is not None else '沒有'}；"
      f"回合開頭 {pol.start_mode}")

# ---- CLIP 單獨檢查（同一張 224×224 影像）
with torch.no_grad():
    px = (ref["image224"].to(dev) - pol.clip_mean) / pol.clip_std
    d_px = float((px.cpu() - ref["pixel_values_processor"]).abs().max())
    e = pol.clip(pixel_values=px).image_embeds.cpu()
    d_clip = float((e - ref["clip_image_embeds"]).abs().max())
print(f"CLIP：前處理差 {d_px:.2e}、影像向量差 {d_clip:.2e}（向量大小約 {float(ref['clip_image_embeds'].abs().max()):.2f}）")


def st(s):
    return SceneState(z=s["z"], quat=tuple(s["quat"]), vel=tuple(s["vel"]))


worst = {}
def upd(k, x, y):
    worst[k] = max(worst.get(k, 0.0), float((x.detach().float().cpu() - y.float()).abs().max()))


times, clip_times = [], []
for ep in ref["episodes"]:
    pol.instruction = ep["task"]
    img = lambda i: ep["images"][i].to(dev)  # noqa: E731
    pol.reset(st(ep["states"][0]), img(0))
    upd("觀測", pol.obs[0], ep["obs"][0]); upd("VAE 觀測", pol.vae_obs[0], ep["vae_obs"][0])
    upd("VLM 特徵", pol.vlm[0], ep["vlm"][0]); upd("視覺特徵", pol.visual_info[0], ep["visual"][0])
    for t in range(len(ep["mu"])):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        cmd = pol.act()
        pol.observe(st(ep["states"][t + 1]), img(t + 1))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t1
        (clip_times if pol.progress % 10 == 0 else times).append(dt)
        upd("Actor 原始輸出", pol.last_mu, ep["mu"][t]); upd("濾波後動作", pol.lpf[0], ep["act"][t])
        upd("VAE latent", pol.last_z, ep["z"][t]); upd("歷史", pol.hist[0], ep["hist"][t])
        upd("送飛控的指令", pol.actions, ep["proc"][t])
        if "thrust_total" in ep:            # v4 部署包：積分器的修正、送進物理的推力（含 f_I）
            upd("積分器 f_I", torch.tensor(pol.f_I), ep["fI"][t])
            upd("總推力含 f_I", torch.tensor(cmd.sim_thrust_frac), ep["thrust_total"][t])
        upd("觀測", pol.obs[0], ep["obs"][t + 1]); upd("VAE 觀測", pol.vae_obs[0], ep["vae_obs"][t + 1])
        upd("VLM 特徵", pol.vlm[0], ep["vlm"][t + 1]); upd("視覺特徵", pol.visual_info[0], ep["visual"][t + 1])
        if t in (0, len(ep["mu"]) - 1):
            print(f"  Task {ep['task']} 第 {t + 1:2d} 步：角速度 FLU = ({cmd.body_rate_flu[0]:+.3f}, {cmd.body_rate_flu[1]:+.3f}, "
                  f"{cmd.body_rate_flu[2]:+.3f}) rad/s，模擬推力 {cmd.sim_thrust_frac:.3f} → PX4 油門 {cmd.px4_thrust:.3f}")

print("各項最大絕對差（兩段、每一步）：")
for k, v in worst.items():
    print(f"  {k:10s} {v:.2e}")
ok = worst["送飛控的指令"] < a.tol and worst["Actor 原始輸出"] < a.tol and worst.get("總推力含 f_I", 0.0) < a.tol
ms = lambda xs: 1000 * sorted(xs)[len(xs) // 2]  # noqa: E731
print(f"耗時（中位數）：一般步 {ms(times):.1f} ms、含 CLIP 的步 {ms(clip_times):.1f} ms（控制週期 50 ms）")
print("PASS" if ok else "FAIL", f"（門檻 {a.tol:g}）")
sys.exit(0 if ok else 1)
