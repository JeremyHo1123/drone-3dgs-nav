"""
繞箱子 policy 的機載推論程式（GRaD-Nav++，sunny_baseball_field，Jetson 用）。

只依賴 torch 與 transformers（CLIP 影像編碼器）；不需要 grad_nav repo、nerfstudio、torchvision。
每一步做的事與訓練環境逐行對應（repos/grad_nav：envs/drone_vla_orbit.py 的 calculateObservations、
envs/drone_vla_long_task.py 的 step/process_GS_data、algorithms/gradnav_vla_moe.py 的 evaluate_policy），
差別只有：不加觀測雜訊、VAE 用平均值（不抽樣）、v1 的四元數統一成訓練時的寫法。

觀測格式由部署包 weights.pt 的 meta["obs_frame"] 決定（2026-09-29 起；export_bundle.py 寫入），
不能由呼叫端選，避免權重與觀測格式配錯（配錯不會報錯，只會飛錯）：
    "world"（v1，沒有這個鍵的舊部署包也是）：obs[2:6] 世界（場景）座標四元數、統一成 w ≤ 0；
             obs[14:17] 場景座標速度。需要正確的 ENU → 場景 yaw 對齊（scene_state_from_enu 的 yaw_offset）
    "heading"（v2，drone_orbit_sunny_v2.yaml）：obs[2:6] 去掉 yaw 的四元數（w ≥ 0）；obs[14:17] 機頭座標系速度
             （前、左、上）。兩者都和世界 yaw 無關，yaw 對齊不影響觀測（只影響飛行節點的幾何判斷）
其他欄位兩版相同：z、vz、動作、上一步動作、視覺特徵 32、VAE latent 24。

v4（2026-10-30，notes/12-orbit-v4-height-integrator.md）：部署包 meta 有 height_integrator、start_mode 時照訓練環境做：
    高度積分器：混合後的推力比例再加 f_I，每步 f_I ← clamp(f_I + k_I·dt·clamp(H − z, ±e_clip), ±f_max)，z = 最新觀測的高度、
        接手時 f_I = 0；送出的推力 = clamp(f + f_I, 0, 0.5)。觀測裡的動作（self.actions）不含 f_I。
    deploy_warm 開頭：起始推力指令 = meta start_cmd；VAE 歷史放 5 份接手時的觀測；LPF 從懸停動作開始（原本全 0、第一步用原值）。
    meta 有 thrust_exponent／t_hover_prog（v3 起）時，和建構參數不同就報錯（啟動時要給一樣的值）。
    沒有這些鍵的部署包（v1、v2）行為和原本完全相同。

使用順序（20 Hz，一步 0.05 s）：
    pol = OrbitPolicy(bundle_dir, instruction=0)          # 0 = 順時針、1 = 逆時針
    pol.reset(state, image)                               # 起飛到位、交給 policy 的那一刻
    loop:
        cmd = pol.act()                                   # 這一步的指令（見 PX4Command）
        ... 送出 cmd，等 0.05 s ...
        pol.observe(state, image)                         # 送出後量到的新狀態與影像

state = SceneState：場景（ArUco）座標下、機體原點（飛控）的量：
    z     離地高度 [m]（場景地面 = 0）
    quat  姿態四元數 (x, y, z, w)，機體 FLU（前、左、上）到場景座標
    vel   世界座標線速度 [m/s]（場景座標，z 朝上）
image = 相機 RGB，float32 [0,1]，形狀 (144, 256, 3)。真機 Gemini 2 的 640×360 畫面先用
        prepare_camera_image() 縮成這個大小（訓練時是直接以 0.4 倍解析度渲染 256×144）。

async_vlm=True（飛行節點用，2026-09-23）：CLIP 影像編碼（Jetson 上約 65 ms）改在背景執行緒、
另一條 CUDA stream 上跑，控制迴圈不等它。每 10 步送一張影像過去，算好後從下一步起使用
（約晚 2～3 步，訓練時是當步就用）。reset() 那一步仍然同步計算，第一步的觀測與訓練相同。
預設 False：parity_check.py 的逐步比對不受影響。

輸出指令（PX4Command）→ MAVROS `/mavros/setpoint_raw/attitude`（mavros_msgs/AttitudeTarget）：
    type_mask = 128（IGNORE_ATTITUDE：只用角速度＋推力）
    body_rate = body_rate_flu [rad/s]，機體 FLU。MAVROS 2.14 會自己轉成 PX4 的 FRD
               （setpoint_raw.cpp attitude_cb：transform_frame_baselink_aircraft）
    thrust    = px4_thrust（0～1）。MAVROS thrust_scaling = 1.0（/opt/ros/humble/share/mavros/launch/px4_config.yaml）
"""
import math
import os
import threading
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from gradnav_models.actor_vla_moe import TaskAwareMoEActor
from gradnav_models.vae import VAE
from gradnav_models.squeeze_net_nodl import VisualPerceptionNet
# 座標換算搬到 orbit_geometry.py（不依賴 torch，2026-09-23）；這裡照舊匯出同樣的名稱
from orbit_geometry import (SceneState, quat_mul, yaw_of,  # noqa: F401
                            scene_state_from_enu, yaw_offset_from_start,
                            tilt_quat, heading_frame_vel)

OBS_FRAMES = ("world", "heading")    # 見檔頭「觀測格式」
START_MODES = ("upstream", "deploy", "deploy_warm")    # 見檔頭「v4」

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)     # clip-vit-base-patch16 preprocessor_config.json
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass
class PX4Command:
    body_rate_flu: tuple     # rad/s，機體 FLU（MAVROS AttitudeTarget.body_rate 的慣例）
    px4_thrust: float        # 0～1，PX4 的正規化推力（油門）
    sim_thrust_frac: float   # 模擬器的推力指令：最大推力 max_thrust 的比例（0～0.5）；有高度積分器時含 f_I（= 訓練時送進物理的值）
    raw_action: tuple        # policy 輸出經 tanh 與低通濾波後的 4 個數（−1～1）
    type_mask: int = 128     # AttitudeTarget.IGNORE_ATTITUDE


def canonical_quat(q):
    """同一個姿態有 q 與 −q 兩種寫法。訓練起點全部是 w ≤ 0，這裡統一成 w ≤ 0。
    （MAVROS／PX4 給的四元數常是 w ≥ 0；不轉的話 policy 看到的是沒學過的輸入。）"""
    return -q if float(q[3]) > 0 else q


def prepare_camera_image(rgb_uint8_hw3, device="cpu"):
    """真機相機 RGB（H×W×3，uint8，RGB 順序）→ policy 要的 (144, 256, 3) float [0,1]。
    用平均池化（面積平均）縮小；訓練時的 3DGS 渲染直接是 256×144。"""
    t = torch.as_tensor(rgb_uint8_hw3, device=device).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    t = F.adaptive_avg_pool2d(t, (144, 256))
    return t[0].permute(1, 2, 0).contiguous()


class AsyncVLM:
    """CLIP 影像編碼的背景執行緒（見檔頭 async_vlm）。

    submit(img224, step)：主執行緒送出 (1, 3, 224, 224) 影像（GPU 上，主 stream 算出來的）。
        背景執行緒在自己的 CUDA stream 上先等主 stream 的事件（影像算好），再跑 CLIP。
        還沒開始算的舊請求直接被新的取代（佇列長度 1）。
    poll()：有新結果時回傳 (特徵 (1, D) CPU 張量, 影像的步數)，否則 None。
    結果一律搬回 CPU 再交出：背景執行緒的 .cpu() 會等自己的 stream 算完，
    主執行緒拿到的是已完成的資料，不會有跨 stream 讀到一半的問題。"""

    def __init__(self, fn, device):
        self._fn = fn
        self._device = device
        self._cuda = device.type == "cuda"
        self._stream = torch.cuda.Stream(device=device) if self._cuda else None
        self._cv = threading.Condition()
        self._pending = None
        self._result = None
        self._epoch = 0          # clear() 之後，之前送出的請求算完也不採用
        self._stop = False
        self.busy = False
        self.n_done = 0
        self.last_ms = float("nan")
        self.error = None
        self._th = threading.Thread(target=self._run, name="orbit_vlm", daemon=True)
        self._th.start()

    def submit(self, img224, step):
        ev = None
        if self._cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self._device))
        with self._cv:
            self._pending = (img224, ev, int(step), self._epoch)
            self._cv.notify()

    def poll(self):
        with self._cv:
            r, self._result = self._result, None
        return r

    def clear(self):
        with self._cv:
            self._pending = None
            self._result = None
            self._epoch += 1

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify()

    def _run(self):
        while True:
            with self._cv:
                while self._pending is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                img, ev, step, epoch = self._pending
                self._pending = None
                self.busy = True
            t0 = time.perf_counter()
            try:
                if self._cuda:
                    with torch.cuda.stream(self._stream):
                        self._stream.wait_event(ev)
                        out = self._fn(img).to("cpu")
                else:
                    out = self._fn(img).to("cpu")
            except Exception as e:          # 交給主執行緒判斷（見 OrbitPolicy.vlm_error）
                self.error = repr(e)
                out = None
            self.last_ms = (time.perf_counter() - t0) * 1e3
            with self._cv:
                self.busy = False
                if out is not None and epoch == self._epoch:
                    self._result = (out, step)
                    self.n_done += 1


class OrbitPolicy:
    def __init__(self, bundle_dir, instruction=0, device=None, vae_mode="mean", canon_quat=True,
                 T_hover=0.65, thrust_exponent=1.67, async_vlm=False):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        w = torch.load(os.path.join(bundle_dir, "weights.pt"), map_location="cpu", weights_only=True)
        self.meta = w["meta"]
        m, d = self.meta, w["dims"]
        self.num_obs, self.num_hist, self.num_latent = d["num_obs"], d["num_history"], d["num_latent"]

        self.actor = TaskAwareMoEActor(d["num_obs"], d["vlm_dim"], d["num_actions"], w["cfg_network"],
                                       device=str(self.device))
        self.actor.load_state_dict(w["actor"])
        vc = w["vae_cfg"]
        self.vae = VAE(d["num_obs"], d["num_history"], d["num_latent"], kld_weight=vc["kl_weight"],
                       activation="elu", decoder_hidden_dims=vc["decoder_units"],
                       encoder_hidden_dims=vc["encoder_units"])
        self.vae.load_state_dict(w["vae"])
        self.visual = VisualPerceptionNet(3, d["visual_dim"])
        self.visual.load_state_dict(w["visual_net"])
        self.img_proj = nn.Sequential(nn.Linear(512, 64), nn.LayerNorm(64), nn.Tanh())      # models/clip.py
        self.txt_proj = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512), nn.Tanh())
        self.vlm_fc = nn.Linear(64 + 512, d["vlm_dim"])
        self.img_proj.load_state_dict(w["img_proj"]); self.txt_proj.load_state_dict(w["txt_proj"])
        self.vlm_fc.load_state_dict(w["vlm_fc"])
        for mod in (self.actor, self.vae, self.visual, self.img_proj, self.txt_proj, self.vlm_fc):
            mod.to(self.device).eval()
        self.rms_mean = w["obs_rms_mean"].to(self.device)
        self.rms_std = torch.sqrt(w["obs_rms_var"].to(self.device) + 1e-5)
        self.text_embeds = w["text_embeds"].to(self.device)      # (2, 512)，已正規化

        from transformers import CLIPVisionModelWithProjection
        self.clip = CLIPVisionModelWithProjection.from_pretrained(
            os.path.join(bundle_dir, "clip-vit-base-patch16")).to(self.device).eval()
        self.clip_mean = torch.tensor(CLIP_MEAN, device=self.device).view(1, 3, 1, 1)
        self.clip_std = torch.tensor(CLIP_STD, device=self.device).view(1, 3, 1, 1)

        self.instruction = int(instruction)
        self.task_name = m["task_names"][self.instruction]
        self.vae_mode = vae_mode
        self.canon_quat = canon_quat            # 只影響 v1（world）；v2 的 tilt_quat 本身就統一成 w ≥ 0
        self.obs_frame = m.get("obs_frame", "world")       # 2026-09-29 以前的部署包沒有這個鍵 = v1
        if self.obs_frame not in OBS_FRAMES:
            raise ValueError(f"部署包的觀測格式 obs_frame={self.obs_frame!r} 不認得（只支援 {OBS_FRAMES}）")
        self.T_hover, self.p = float(T_hover), float(thrust_exponent)
        # 2026-10-30（v4，notes/12）：部署包 meta 有 thrust_exponent／t_hover_prog（v3 起）時要和啟動參數相同，不同就停下
        # （10/19 實飛時機上 1.67、訓練的換算不同：不會報錯、只會飛錯）。飛行程式在起飛前檢查時載入，停在地上是安全的。
        for key, have, arg in (("thrust_exponent", self.p, "thrust_exponent"), ("t_hover_prog", self.T_hover, "T_hover")):
            if key in m and abs(float(m[key]) - have) > 1e-6:
                raise ValueError(f"部署包要求 {key} = {float(m[key])}，啟動參數是 {have}：啟動時加 {arg}:={float(m[key])}")
        # v4：高度積分器與回合開頭（訓練環境 envs/assets/height_integrator.py、envs/drone_vla_orbit.py 的 ORBIT_START_MODE）。
        # 部署包沒有這些鍵 = 原本的行為（v1～v3）。
        hi = m.get("height_integrator") or {}
        self.hint = None
        if hi.get("enabled", False) is True:
            self.hint = dict(k_I=float(hi["k_I"]), f_max=float(hi["f_max"]), freeze_s=float(hi.get("freeze_s", 0.0)),
                             e_clip=None if hi.get("e_clip") is None else float(hi["e_clip"]),
                             H=float(m["orbit_height"]), dt=float(m["dt"]))
        self.start_mode = m.get("start_mode", "upstream")
        if self.start_mode not in START_MODES:
            raise ValueError(f"部署包的開頭方式 start_mode={self.start_mode!r} 不認得（只支援 {START_MODES}）")
        start_f = float(m["start_cmd"][3]) if self.start_mode != "upstream" else float(m["hover_thrust_frac"])
        self.start_action = torch.tensor([0.0, 0.0, 0.0, start_f], device=self.device)
        self.lpf_start = torch.tensor([[0.0, 0.0, 0.0, start_f / 0.25 - 1.0]], device=self.device)   # 混合後推力 = start_f 的動作
        self.f_I = 0.0              # 高度積分器的推力修正（推力比例；接手時 0）
        self.z_obs = None           # 最新觀測的高度（積分器用）
        self.vlm_async = AsyncVLM(self._vlm_feature, self.device) if async_vlm else None
        self.vlm_step = -1          # 目前使用的 VLM 特徵來自第幾步的影像

    def vlm_lag(self):
        """目前使用的 VLM 特徵比這一步晚幾步（同步模式在 0～9 之間）。"""
        return self.progress - self.vlm_step

    def vlm_error(self):
        return None if self.vlm_async is None else self.vlm_async.error

    def close(self):
        if self.vlm_async is not None:
            self.vlm_async.close()

    # ---------------------------------------------------------------- 感知
    @torch.no_grad()
    def _vlm_feature(self, img224):
        px = (img224 - self.clip_mean) / self.clip_std          # CLIPProcessor：224 輸入時 resize/crop 為恆等，只剩正規化
        e = self.clip(pixel_values=px).image_embeds
        e = e / e.norm(dim=-1, keepdim=True)
        t = self.text_embeds[self.instruction:self.instruction + 1]
        fused = torch.cat([self.img_proj(e), self.txt_proj(t) * self.meta["text_alpha"]], dim=-1)
        return self.vlm_fc(fused)

    @torch.no_grad()
    def _build_obs(self, st, image):
        img = torch.as_tensor(image, device=self.device, dtype=torch.float32)
        img224 = F.adaptive_avg_pool2d(img.permute(2, 0, 1).unsqueeze(0), (224, 224))   # process_GS_data
        self.visual_info = self.visual(img224)
        if self.vlm_async is not None and self.progress > 0:
            r = self.vlm_async.poll()
            if r is not None:
                self.vlm, self.vlm_step = r[0].to(self.device), r[1]
            if self.progress % self.meta["vlm_every"] == 0:
                self.vlm_async.submit(img224, self.progress)
        elif self.progress % self.meta["vlm_every"] == 0:        # mask = progress_buf % 10 == 0
            self.vlm = self._vlm_feature(img224)
            self.vlm_step = self.progress
        if self.obs_frame == "heading":       # v2：與世界 yaw 無關的姿態與速度（envs/drone_vla_orbit.py）
            q = torch.tensor(tilt_quat(st.quat), device=self.device, dtype=torch.float32)
            v = torch.tensor(heading_frame_vel(st.vel, st.quat), device=self.device, dtype=torch.float32)
        else:                                 # v1：場景座標的四元數與速度
            q = torch.tensor(st.quat, device=self.device, dtype=torch.float32)
            if self.canon_quat:
                q = canonical_quat(q)
            v = torch.tensor(st.vel, device=self.device, dtype=torch.float32)
        self.z_obs = float(st.z)
        head = [torch.tensor([st.z, st.vel[2]], device=self.device), q, self.actions, self.prev_actions, v,
                self.visual_info[0]]
        self.obs = torch.cat(head + [self.latent]).unsqueeze(0)
        self.vae_obs = torch.cat(head + [torch.zeros_like(self.latent)]).unsqueeze(0)

    # ---------------------------------------------------------------- 流程
    def reset(self, state, image):
        self.actions = self.start_action.clone()
        self.prev_actions = self.start_action.clone()
        self.prev_prev_actions = self.start_action.clone()
        self.latent = torch.zeros(self.num_latent, device=self.device)
        self.hist_buf = torch.zeros(self.num_hist, self.num_obs, device=self.device)
        self.hist = torch.zeros(1, self.num_hist * self.num_obs, device=self.device)
        self.lpf = None
        self.f_I = 0.0
        self.progress = 0
        if self.vlm_async is not None:
            self.vlm_async.clear()          # 丟掉上一次（例如暖機）還沒取走的結果
        self._build_obs(state, image)
        if self.start_mode == "deploy_warm":
            # v4：和訓練的回合開頭一樣，VAE 歷史放 5 份接手時的觀測、LPF 從懸停動作開始（deploy 與 upstream：全 0、第一步用原值）
            self.hist_buf = self.vae_obs[0].unsqueeze(0).repeat(self.num_hist, 1).clone()
            self.hist = self.hist_buf.reshape(1, -1).clone()
            self.lpf = self.lpf_start.clone()

    @torch.no_grad()
    def act(self):
        norm = (self.obs - self.rms_mean) / self.rms_std
        mu, _, _, _ = self.actor(norm, self.vlm, deterministic=True)
        self.last_mu = mu[0].clone()
        a = torch.tanh(mu)
        self.lpf = a.clone() if self.lpf is None else 0.5 * a + 0.5 * self.lpf
        z, (z_mu, _) = self.vae.forward(self.hist)
        self.last_z = (z_mu if self.vae_mode == "mean" else z)[0].clone()
        # ---- 以下對應 env.step（物理之前的部分）
        self.latent = self.last_z
        self.hist_buf = torch.roll(self.hist_buf, shifts=-1, dims=0)
        self.hist_buf[-1] = self.vae_obs[0]
        self.hist = self.hist_buf.reshape(1, -1).clone()
        a0 = torch.clamp(self.lpf[0], -1.0, 1.0)
        br = self.meta["br_delay_factor"] * (a0[:3] * 0.5) + (1 - self.meta["br_delay_factor"]) * self.prev_actions[:3]
        br = torch.clamp(br, -0.5, 0.5)
        th = self.meta["thrust_delay_factor"] * ((a0[3:] + 1) * 0.25) + (1 - self.meta["thrust_delay_factor"]) * self.prev_actions[3:]
        new = torch.cat([br, th])
        self.prev_prev_actions = self.prev_actions.clone()
        self.prev_actions = self.actions.clone()
        self.actions = new
        frac = float(th[0])
        if self.hint is not None:
            # v4：推力再加高度積分 f_I（= envs/assets/height_integrator.py；觀測裡的動作 self.actions 不含 f_I）
            h = self.hint
            if self.progress * h["dt"] >= h["freeze_s"]:
                e = h["H"] - self.z_obs
                if h["e_clip"] is not None:
                    e = min(max(e, -h["e_clip"]), h["e_clip"])
                self.f_I = min(max(self.f_I + h["k_I"] * h["dt"] * e, -h["f_max"]), h["f_max"])
            frac = min(max(frac + self.f_I, 0.0), 0.5)
        self.progress += 1
        return PX4Command(body_rate_flu=tuple(float(x) for x in br), px4_thrust=self.px4_thrust(frac),
                          sim_thrust_frac=frac, raw_action=tuple(float(x) for x in self.lpf[0]))

    def observe(self, state, image):
        self._build_obs(state, image)

    # ---------------------------------------------------------------- 推力換算
    def px4_thrust(self, frac):
        """模擬：力 = frac × max_thrust（與指令成正比），懸停 frac = m g / max_thrust。
        真機（THR_MDL_FAC = 0、MC_BAT_SCALE_EN = 0）：力 ∝ 油門^p，懸停油門 T_hover。
        所以 油門 = T_hover × (frac / frac_hover)^(1/p)。預設 T_hover 0.65、p 1.67（configs/drone/airframe.md）。"""
        r = max(frac, 0.0) / self.meta["hover_thrust_frac"]
        return float(min(1.0, self.T_hover * r ** (1.0 / self.p)))
