"""
渲染「繞箱子檢查」任務的簡報用影片（1920x1080、30 fps、H.264）。

  左上  機載相機畫面（3DGS 渲染，Gemini 2 同視角，1280x720）
  左下  語言指令、飛行數據、繞圈進度
  右側  俯視圖：密集點雲正上方投影當底圖，疊上預定路線、已飛軌跡、無人機與相機視野扇形

控制來源（--source）：
  scripted  手寫控制器：繞滿 360° 後減速回到起點、對著箱子懸停（示範完整任務；
            部署時「停下」由機上程式判斷，policy 只負責繞圈）
  policy    訓練好的 GRaD-Nav++ policy（--checkpoint 指定 .pt）。輸出用平均 μ（不取樣）
            → tanh → 低通濾波 α 0.5，與訓練 / tools/eval_orbit_policy.py 一致。
            policy 只學連續繞圈，**不含**「繞完一圈回到起點懸停」——那是部署時機上程式的工作
            （尚未實作），所以影片飛完一圈多一點就結束，不會有懸停收尾

模擬器每步 0.05 s；影片在步與步之間對位置線性插值、對姿態球面插值，輸出 30 fps。
相機姿態與訓練時相同（位置 y、z 取負，四元數 (x,-y,-z,w)，見 envs/drone_vla_orbit.py）。

用法（在任何目錄）：
  python tools/render_orbit_video.py --task 0 --out presentation/orbit_cw_scripted.mp4
  python tools/render_orbit_video.py --task 1 --out presentation/orbit_ccw_scripted.mp4
  python tools/render_orbit_video.py --task 0 --source policy \\
      --checkpoint repos/grad_nav/examples/logs/DroneVLAOrbitEnv/from_pro6000/final_policy.pt \\
      --out presentation/orbit_cw_policy.mp4
  v2 policy（2026-09-27，notes/10 §10）要加 --cfg，觀測格式不同，用錯設定檔不會報錯、只會飛錯：
  python tools/render_orbit_video.py --task 0 --source policy \\
      --cfg examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml \\
      --checkpoint repos/grad_nav/examples/logs/DroneVLAOrbitEnv/gradnav_MoE/sunny_baseball_field/09-26-2026-17-05-22/final_policy.pt \\
      --max-sec 35 --out /home/jeremy/drone/presentation/orbit_cw_policy_v2.mp4
"""
import argparse, math, os, subprocess, sys
import numpy as np, torch, cv2
from PIL import Image, ImageDraw, ImageFont

GN = os.path.expanduser("~/drone/repos/grad_nav")
DENSE = os.path.expanduser("~/drone/repos/SousVide/gsplats/workspace/exports/sunny_baseball_field_dense.ply")
FFMPEG = os.path.expanduser("~/anaconda3/envs/sfmtools/bin/ffmpeg")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
W, H = 1920, 1080
CAM_W, CAM_H = 1280, 720
MAP = 640                      # 俯視圖邊長（像素）
SPAN = 4.2                     # 俯視圖半寬（公尺）
FPS = 30

ap = argparse.ArgumentParser()
ap.add_argument("--task", type=int, required=True, help="0 = 順時針，1 = 逆時針")
ap.add_argument("--source", choices=["scripted", "policy"], default="scripted")
ap.add_argument("--checkpoint", default=None)
ap.add_argument("--start-deg", type=float, default=270.0, help="起點方位角（度），270 = 箱子南方，背景有大樓")
ap.add_argument("--hold-sec", type=float, default=3.0, help="scripted：繞完一圈後懸停秒數")
ap.add_argument("--max-sec", type=float, default=40.0, help="policy：最長秒數")
ap.add_argument("--cfg", default=None, help="訓練設定檔（相對於 repos/grad_nav），env_hyper 從它讀；預設 = v1 的 HYPER")
ap.add_argument("--out", required=True)
a = ap.parse_args()

sys.path.insert(0, GN); os.chdir(GN)
import envs
from utils.gs_local import get_gs

HYPER = dict(VLM_FEATURE_SIZE=512, SINGLE_VISUAL_INPUT_SIZE=32, HISTORY_BUFFER_NUM=5, LATENT_VECT_NUM=24, DEPTH_DATA=False)
CFG_TAG = ""
if a.cfg:
    import yaml
    HYPER = yaml.safe_load(open(a.cfg))["params"]["env_hyper"]
    CFG_TAG = os.path.splitext(os.path.basename(a.cfg))[0].replace("drone_orbit_sunny", "").strip("_")
    print(f"env_hyper 來自 {a.cfg}：{HYPER}")
env = envs.DroneVLAOrbitEnv(render=False, device="cuda:0", num_envs=1, episode_length=2000, no_grad=True,
                            stochastic_init=False, eval_task_id=a.task, env_hyper=HYPER)
env.set_task_eval(a.task)
dev = env.device; C = env.orbit_center.cpu().numpy(); R0 = env.orbit_radius
task_name = env.task_list[0]
gs_hi = get_gs("sunny_baseball_field", "assets/gs_data", CAM_W / 640)     # 1280x720，內參等比例放大

# ---------- 起點（固定方位角） ----------
env.reset()
# ★ env.reset() 在 self.visualize=False（本腳本 render=False）時，一律隨機重抽任務方向——
#   這是訓練時故意要的行為（論文：每次 reset 都重新隨機分配任務），但單機示範影片不要這樣。
#   實測：12 次呼叫有 7 次把 set_task_eval 指定的方向蓋掉。這裡重新指定一次，並重算觀測。
task_names_ = list(env.task_table.keys())
env.task_list[0] = task_names_[a.task]
env.orbit_dir = torch.tensor([env.task_table[task_names_[a.task]]], device=dev)
th0 = math.radians(a.start_deg)
pos0 = torch.tensor([C[0] + R0 * math.cos(th0), C[1] + R0 * math.sin(th0), env.orbit_height], device=dev)
psi0 = th0 + math.pi
env.state_joint_q[0, 0:3] = pos0
env.state_joint_q[0, 3:7] = torch.tensor([0, 0, math.sin(psi0 / 2), math.cos(psi0 / 2)], device=dev)
env.state_joint_qd[:] = 0; env.prev_lin_vel[:] = 0
env.calculateObservations()

def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi

def euler_proper(q):
    x, y, z, w = q.unbind(-1)
    return (torch.atan2(2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
            torch.asin(torch.clamp(-2 * (x * z - w * y), -1, 1)),
            torch.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)))

def scripted_action(hold):
    p = env.state_joint_q[:, 0:3]; q = env.state_joint_q[:, 3:7]; v = env.state_joint_qd[:, 3:6]
    d = p[:, :2] - env.orbit_center; r = torch.norm(d, dim=1, keepdim=True); r_hat = d / r
    t_hat = torch.stack([-r_hat[:, 1], r_hat[:, 0]], 1) * env.orbit_dir.unsqueeze(1)
    th = torch.atan2(d[:, 1], d[:, 0])
    if hold:   # 停止繞行，拉回起點方位
        v_t = torch.clamp(0.8 * R0 * torch.tensor([wrap(th0 - float(th))], device=dev), -0.3, 0.3) * env.orbit_dir
    else:
        v_t = torch.full((1,), env.orbit_speed, device=dev)
    v_des = torch.cat([v_t.unsqueeze(1) * t_hat + torch.clamp(1.0 * (R0 - r), -0.5, 0.5) * r_hat,
                       torch.clamp(1.0 * (env.orbit_height - p[:, 2:3]), -0.5, 0.5)], 1)
    acc = 1.5 * (v_des - v)
    if not hold:
        acc[:, :2] += -(env.orbit_speed ** 2 / R0) * r_hat
    roll, pitch, yaw = euler_proper(q)
    hv = torch.stack([torch.cos(yaw), torch.sin(yaw)], 1); lv = torch.stack([-torch.sin(yaw), torch.cos(yaw)], 1)
    pitch_des = torch.atan((acc[:, :2] * hv).sum(1) / 9.81); roll_des = -torch.atan((acc[:, :2] * lv).sum(1) / 9.81)
    yaw_des = torch.atan2(-r_hat[:, 1], -r_hat[:, 0])
    yaw_ff = (d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0]) / (r[:, 0] ** 2)   # 實際繞箱子的角速度（切換到懸停時不會落後）
    w_cmd = torch.stack([2.0 * (roll_des - roll), 2.0 * (pitch_des - pitch), 1.5 * wrap(yaw_des - yaw) + yaw_ff], 1)
    T = env.mass * (9.81 + acc[:, 2]) / (torch.cos(roll) * torch.cos(pitch))
    return torch.cat([torch.clamp(w_cmd / 0.5, -1, 1), (T / env.max_thrust * 4 - 1).unsqueeze(1)], 1)

actor = obs_rms = vae = None
obs = vlm = hist = lpf_act = None
if a.source == "policy":
    if not a.checkpoint:
        raise SystemExit("--source policy 需要 --checkpoint")
    ck_path = a.checkpoint if os.path.isabs(a.checkpoint) else os.path.abspath(os.path.join(os.path.expanduser("~/drone"), a.checkpoint))
    import models.actor_vla_moe  # noqa: F401  torch.load 解開存檔需要這些類別
    import models.critic_vla_mlp  # noqa: F401
    ck = torch.load(ck_path, map_location=dev, weights_only=False)
    actor, obs_rms, vae = ck[0].to(dev), ck[3].to(dev), ck[4].to(dev)
    env.visual_net = ck[5].to(dev)
    env.vlm.img_proj, env.vlm.txt_proj, env.vlm.fc = ck[6].to(dev), ck[7].to(dev), ck[8].to(dev)
    print(f"已載入 policy：{ck_path}")
    # 前面的 calculateObservations() 是用環境建立時「隨機初始化」的 SqueezeNet 投影層與 CLIP 投影層算的；
    # 換成存檔裡的之後要重算，否則前 10 步（VLM 特徵每 10 步才更新）policy 拿到的語言特徵是錯的
    env.calculateObservations()
    obs, vlm = env.obs_buf.clone(), env.vlm_feature.clone()
    hist = torch.zeros(1, env.num_obs * env.num_history, device=dev)

# ---------- 飛行，逐步記錄狀態 ----------
lat = torch.zeros(1, env.num_latent, device=dev)
P, Q, V = [], [], []
unwrapped, prev_th, hold_steps, k = 0.0, th0, 0, 0
lap_done_step = None
while True:
    s = env.state_joint_q[0].detach().cpu().numpy(); P.append(s[0:3].copy()); Q.append(s[3:7].copy())
    V.append(env.state_joint_qd[0, 3:6].detach().cpu().numpy().copy())
    th = math.atan2(s[1] - C[1], s[0] - C[0]); unwrapped += wrap(th - prev_th); prev_th = th
    if a.source == "scripted":
        hold = abs(unwrapped) >= 2 * math.pi
        if hold and lap_done_step is None:
            lap_done_step = k
        if hold:
            hold_steps += 1
            if hold_steps * env.dt >= a.hold_sec + 2.0:     # 減速約 2 s + 懸停
                break
        act = scripted_action(hold)
        with torch.no_grad():
            env.step(act, lat)
    else:
        if lap_done_step is None and abs(unwrapped) >= 2 * math.pi:
            lap_done_step = k                                # policy 不學「停下」，記錄但繼續飛，見檔頭說明
        with torch.no_grad():
            mu, _, _, _ = actor(obs_rms.normalize(obs), vlm, deterministic=True)
            act = torch.tanh(mu)
            lpf_act = act.clone() if lpf_act is None else 0.5 * act + 0.5 * lpf_act
            z, _ = vae.forward(hist)
            obs, _, hist, _, _, done, vlm, _ = env.step(lpf_act, z)
            obs, vlm, hist = obs.clone(), vlm.clone(), hist.clone()
        if k * env.dt >= a.max_sec or (lap_done_step is not None and k - lap_done_step >= int(3.0 / env.dt)):
            break                                            # 飛完一圈多 3 秒就收尾，不做懸停
    if int(env.progress_buf[0]) == 0:
        raise SystemExit(f"回合在第 {k} 步（{k*env.dt:.1f} s）被提前結束（見 envs/drone_vla_orbit.py 的終止條件），檢查控制器或起點角度")
    k += 1
    if k * env.dt > 80:
        break
P, Q, V = np.array(P), np.array(Q), np.array(V)
lap_msg = f"{lap_done_step * env.dt:.1f} s" if lap_done_step is not None else "在限制時間內未繞滿一圈"
print(f"模擬 {len(P)} 步（{len(P) * env.dt:.1f} s），繞滿一圈於 {lap_msg}")

# ---------- 俯視圖底圖：密集點雲正上方投影 ----------
import open3d as o3d
pts = o3d.io.read_point_cloud(DENSE); X = np.asarray(pts.points); Cc = (np.asarray(pts.colors) * 255).astype(np.uint8)
m = (np.abs(X[:, 0] - C[0]) < SPAN) & (np.abs(X[:, 1] - C[1]) < SPAN) & (X[:, 2] < 2.2)
X, Cc = X[m], Cc[m]
order = np.argsort(X[:, 2]); X, Cc = X[order], Cc[order]            # 高的後畫，蓋在上面
s_ = MAP / (2 * SPAN)
def to_px(x, y):
    return (MAP / 2 + (x - C[0]) * s_, MAP / 2 - (y - C[1]) * s_)
u, v = to_px(X[:, 0], X[:, 1]); u = u.astype(int); v = v.astype(int)
ok = (u >= 0) & (u < MAP) & (v >= 0) & (v < MAP)
base = np.zeros((MAP, MAP, 3), np.uint8); base[:] = (40, 70, 40)
base[v[ok], u[ok]] = Cc[ok]
base = cv2.dilate(base, np.ones((3, 3), np.uint8))
base = cv2.addWeighted(base, 0.75, np.zeros_like(base), 0.25, 0)        # 壓暗讓疊圖清楚
# 箱子外框：箱色點的主軸方向與 5~95% 範圍（點雲裡箱頂沒被拍到，從正上方看不出箱子）
bx_m = (Cc[:, 0].astype(int) > Cc[:, 1]) & (Cc[:, 1] > Cc[:, 2]) & (Cc[:, 0].astype(int) - Cc[:, 2] > 30) \
       & (np.hypot(X[:, 0] - C[0], X[:, 1] - C[1]) < 0.5) & (X[:, 2] > 0.2) & (X[:, 2] < 1.5)
BXY = X[bx_m, :2] - X[bx_m, :2].mean(0)
_, _, Vt = np.linalg.svd(BXY, full_matrices=False)
proj = BXY @ Vt.T; lo_, hi_ = np.percentile(proj, 5, 0), np.percentile(proj, 95, 0)
corners = np.array([[lo_[0], lo_[1]], [hi_[0], lo_[1]], [hi_[0], hi_[1]], [lo_[0], hi_[1]]]) @ Vt + X[bx_m, :2].mean(0)
BOX_POLY = np.array([to_px(x, y) for x, y in corners], np.int32)
BOX_LABEL = (int(BOX_POLY[:, 0].max()) + 8, int(BOX_POLY[:, 1].mean()) - 14)
ovb = base.copy(); cv2.fillPoly(ovb, [BOX_POLY], (205, 160, 95)); base = cv2.addWeighted(ovb, 0.85, base, 0.15, 0)
cv2.polylines(base, [BOX_POLY], True, (60, 35, 10), 2, cv2.LINE_AA)
print(f"箱子外框（點雲估計）：{(hi_ - lo_)[0]*100:.0f} x {(hi_ - lo_)[1]*100:.0f} cm")
for g in np.arange(-4, 5):                                                 # 1 m 格線
    x0, _ = to_px(C[0] + g, 0); _, y0 = to_px(0, C[1] + g)
    cv2.line(base, (int(x0), 0), (int(x0), MAP), (90, 110, 90), 1)
    cv2.line(base, (0, int(y0)), (MAP, int(y0)), (90, 110, 90), 1)

# ---------- 逐格合成 ----------
f_title = ImageFont.truetype(FONT_B, 34); f_big = ImageFont.truetype(FONT_B, 30); f_mid = ImageFont.truetype(FONT, 26)
f_small = ImageFont.truetype(FONT, 21); f_tiny = ImageFont.truetype(FONT, 18)
direction_zh = "順時針" if a.task == 0 else "逆時針"
C_ORANGE, C_CYAN, C_GREEN, C_WHITE = (255, 170, 40), (60, 220, 255), (90, 230, 110), (240, 240, 240)

def slerp(q0, q1, t):
    d = float(np.dot(q0, q1))
    if d < 0: q1, d = -q1, -d
    if d > 0.9995: q = q0 + t * (q1 - q0); return q / np.linalg.norm(q)
    th = math.acos(d); return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)

proc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                         "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
n_frames = int((len(P) - 1) * env.dt * FPS)
unw = np.unwrap(np.arctan2(P[:, 1] - C[1], P[:, 0] - C[0])); unw -= unw[0]
first_frame = None
for fi in range(n_frames):
    t = fi / FPS; i = min(int(t / env.dt), len(P) - 2); al = t / env.dt - i
    p = (1 - al) * P[i] + al * P[i + 1]; q = slerp(Q[i], Q[i + 1], al); vel = (1 - al) * V[i] + al * V[i + 1]
    # 機載畫面
    gp = torch.tensor([[p[0], -p[1], -p[2], 0, 0, 0, q[0], -q[1], -q[2], q[3]]], dtype=torch.float32, device=dev)
    with torch.no_grad():
        _, img = gs_hi.render(gp)
    cam = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    cam = cv2.resize(cam, (CAM_W, CAM_H)) if cam.shape[:2] != (CAM_H, CAM_W) else cam
    frame = np.zeros((H, W, 3), np.uint8); frame[:] = (18, 20, 24)
    frame[0:CAM_H, 0:CAM_W] = cam
    cv2.line(frame, (CAM_W // 2 - 14, CAM_H // 2), (CAM_W // 2 + 14, CAM_H // 2), (255, 255, 255), 1)
    cv2.line(frame, (CAM_W // 2, CAM_H // 2 - 14), (CAM_W // 2, CAM_H // 2 + 14), (255, 255, 255), 1)
    # 俯視圖
    mp = base.copy()
    cv2.circle(mp, tuple(int(x) for x in to_px(C[0], C[1])), int(R0 * s_), (230, 230, 230), 1, cv2.LINE_AA)
    trail = np.array([to_px(x, y) for x, y in P[:i + 1, :2]] + [to_px(p[0], p[1])], np.int32)
    cv2.polylines(mp, [trail], False, C_ORANGE, 3, cv2.LINE_AA)
    sx, sy = to_px(P[0, 0], P[0, 1]); cv2.circle(mp, (int(sx), int(sy)), 8, C_GREEN, -1, cv2.LINE_AA)
    x_, y_, z_, w_ = q; yaw = math.atan2(2 * (x_ * y_ + w_ * z_), 1 - 2 * (y_ * y_ + z_ * z_))
    dx, dy = to_px(p[0], p[1]); hf = math.radians(85.7 / 2); Lf = 2.3 * s_
    wedge = [(dx, dy)] + [(dx + Lf * math.cos(yaw + e), dy - Lf * math.sin(yaw + e)) for e in np.linspace(-hf, hf, 20)]
    ov = mp.copy(); cv2.fillPoly(ov, [np.array(wedge, np.int32)], C_CYAN); mp = cv2.addWeighted(ov, 0.22, mp, 0.78, 0)
    cv2.polylines(mp, [np.array(wedge, np.int32)], True, C_CYAN, 1, cv2.LINE_AA)
    tip = (dx + 0.45 * s_ * math.cos(yaw), dy - 0.45 * s_ * math.sin(yaw))
    cv2.arrowedLine(mp, (int(dx), int(dy)), (int(tip[0]), int(tip[1])), C_WHITE, 3, cv2.LINE_AA, tipLength=0.4)
    cv2.circle(mp, (int(dx), int(dy)), 9, C_WHITE, -1, cv2.LINE_AA); cv2.circle(mp, (int(dx), int(dy)), 9, (30, 30, 30), 2, cv2.LINE_AA)
    frame[140:140 + MAP, CAM_W:CAM_W + MAP] = mp
    # 文字（PIL，支援中文）
    im = Image.fromarray(frame); dr = ImageDraw.Draw(im)
    dr.rectangle([12, 12, 560, 52], fill=(0, 0, 0))
    dr.text((22, 14), "機載相機畫面（Gemini 2 視角，3DGS 渲染）", font=f_small, fill=C_WHITE)
    dr.text((CAM_W + 24, 22), "俯視圖（北方朝上，格線 1 m）", font=f_title, fill=C_WHITE)
    dr.text((CAM_W + 24, 76), "底圖：重建場景的點雲從正上方投影", font=f_tiny, fill=(180, 180, 180))
    dr.text((CAM_W + BOX_LABEL[0], 140 + BOX_LABEL[1]), "箱子", font=f_small, fill=(255, 225, 170))
    ly = 140 + MAP + 18
    for col, txt in [((230, 230, 230), "○ 預定路線：半徑 2.5 m、高度 1.0 m"), (C_ORANGE, "━ 已飛軌跡"),
                     (C_CYAN, "◢ 相機水平視野 86°（機頭一直對著箱子）"), (C_GREEN, "● 起點")]:
        dr.text((CAM_W + 24, ly), txt, font=f_small, fill=col); ly += 34
    th_deg = math.degrees(abs((1 - al) * unw[i] + al * unw[i + 1]))
    lap_done = lap_done_step is not None and t >= lap_done_step * env.dt
    if lap_done and a.source == "scripted":
        th_deg = 360.0                                    # scripted 繞完後真的停在起點；policy 會繼續繞，數字照實顯示
    r_now = math.hypot(p[0] - C[0], p[1] - C[1])
    look = abs(math.degrees(wrap(yaw - math.atan2(C[1] - p[1], C[0] - p[0]))))
    y0 = CAM_H + 22
    dr.text((28, y0), "語言指令", font=f_small, fill=(170, 170, 170))
    dr.text((28, y0 + 28), f"“{task_name.split('] ')[1]}”", font=f_big, fill=C_WHITE)
    dr.text((28, y0 + 76), f"（{direction_zh}繞箱子一圈，相機始終對著箱子，檢查箱子外圍）", font=f_mid, fill=(200, 200, 200))
    stats = f"時間 {t:5.1f} s    速度 {np.linalg.norm(vel[:2]):.2f} m/s    離箱子 {r_now:.2f} m    高度 {p[2]:.2f} m    機頭偏離箱子 {look:.1f}°"
    dr.text((28, y0 + 128), stats, font=f_mid, fill=C_WHITE)
    bx, by, bw = 28, y0 + 182, 900
    dr.rounded_rectangle([bx, by, bx + bw, by + 26], radius=13, outline=(120, 120, 120), width=2)
    frac = min(th_deg / 360.0, 1.0)
    if frac > 0.02:
        dr.rounded_rectangle([bx + 3, by + 3, bx + 3 + int((bw - 6) * frac), by + 23], radius=10, fill=C_GREEN if lap_done else C_ORANGE)
    dr.text((bx + bw + 20, by - 2), f"已繞 {min(th_deg, 360):3.0f}° / 360°", font=f_mid, fill=C_WHITE)
    if lap_done and a.source == "scripted":
        dr.text((28, y0 + 222), "✓ 已繞完一圈 → 回到起點、對著箱子懸停（部署時由機上程式判斷，見流程圖）", font=f_small, fill=C_GREEN)
    elif lap_done:
        dr.text((28, y0 + 222), "✓ 已繞完一圈，policy 持續繞圈（「繞完就懸停」尚未接上機上判斷程式，此處僅示範持續繞圈本身）",
                 font=f_small, fill=C_GREEN)
    src = "手寫控制器（示範任務，非訓練後的 policy）" if a.source == "scripted" else \
        ("GRaD-Nav++ policy" + (f"（{CFG_TAG}）" if CFG_TAG else ""))
    dr.text((28, H - 34), f"控制：{src}　｜　模擬：四旋翼動力學 20 Hz、影片 30 fps 插值　｜　場景：sunny_baseball_field", font=f_tiny, fill=(150, 150, 150))
    fr = np.asarray(im)
    if first_frame is None:
        first_frame = fr.copy()
    proc.stdin.write(fr.tobytes())
proc.stdin.close(); proc.wait()
Image.fromarray(first_frame).save(os.path.splitext(a.out)[0] + "_first.png")
print(f"輸出 {a.out}（{n_frames} 格，{n_frames / FPS:.1f} s）")
