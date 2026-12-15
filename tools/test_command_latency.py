#!/usr/bin/env python3
"""
單元測試：envs/assets/command_latency.py（真機延遲模型，2026-10-19 新增）。

用假的四旋翼（只記下每一小步拿到的角速度、推力指令、推力大小，狀態不變）逐小步檢查：
  1. 延遲選哪一筆：d = 55 ms、30 ms、0 ms，和 j = clamp(ceil((d − t_in)/dt), 0, H−1) 比
  2. 有抖動時：生效的指令只會往新的走，不會倒退回舊的
  3. 馬達反應：τ_up 30 ms 的階躍 30 ms 後到 63.2%；τ_dn 100 ms 時減小比加大慢
  4. 穩態：p_real = p_prog、u_hover = t_hover_prog 時推力 = m·g·f / f_hover_prog
  5. 開頭不生效（hold_start_s）：這段角速度 0、油門 = 懸停油門
  6. 梯度：這一步的推力對「上一步的指令」有梯度（延遲時）；回合重設、detach_state 不會讓反向傳播出錯
  7. thrust_ref: max_thrust（(b)，2026-10-20）：標稱機體和 weight 相同；p_real = p_prog、u_hover = t_hover_prog 時
     穩態推力 = f × max_thrust（任何質量、max_thrust）；起始、重設、開頭不生效時推力 = m·g；沒給 quad、拼錯會報錯
不需要 GPU、3DGS、checkpoint。用法：~/anaconda3/envs/droneenv/bin/python ~/drone/tools/test_command_latency.py
"""
import math
import sys

import torch

sys.path.insert(0, "/home/jeremy/drone/repos/grad_nav")
from envs.assets.command_latency import CommandLatency  # noqa: E402

DEV = "cpu"
DT = 0.05
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"：{detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


class FakeQuad:
    """和 QuadrotorSimulator 同樣的介面；update() 只記錄輸入，狀態原樣傳回。"""

    def __init__(self, n, mass=3.15, max_thrust=126.75):
        """mass、max_thrust：一個數（每架相同）或長度 n 的串列。"""
        self.n_steps = 10
        self.dt = torch.tensor(0.005)
        per = lambda v: torch.tensor(v, dtype=torch.float32) if isinstance(v, (list, tuple)) else torch.full((n,), float(v))  # noqa: E731
        self.m = per(mass)
        self.max_thrust = per(max_thrust)
        self.log = []

    def update(self, position, velocity, orientation, angular_velocity, omega_desired_body, thrust, motor_speeds,
               thrust_force=None):
        self.log.append(dict(rates=omega_desired_body.detach().clone(), f=thrust.detach().clone(),
                             force=None if thrust_force is None else thrust_force.detach().clone(),
                             force_t=thrust_force))
        z3 = torch.zeros_like(position)
        return position, velocity, orientation, angular_velocity, z3, z3, motor_speeds


def make(cfg, n=1, init=(0.0, 0.0, 0.0, 0.2438), quad=None):
    full = dict(enabled=True)
    full.update(cfg)
    return CommandLatency(full, n, DEV, DT, torch.tensor(init), quad=quad)


def run_steps(lat, quad, cmds, n=1):
    """cmds: 每一步的推力比例 f（角速度用 f 的負值，方便分辨）。回傳每一小步拿到的 f。"""
    z = torch.zeros(n, 3)
    q = torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1)
    got = []
    for k, f in enumerate(cmds):
        cmd = torch.tensor([[-f, -f, -f, f]]).repeat(n, 1)
        quad.log.clear()
        lat.simulate(quad, z, z, q, z, cmd, torch.full((n,), k, dtype=torch.long))
        got.append([float(e["f"][0]) for e in quad.log])
    return got


# ---------------------------------------------------------------- 1. 延遲選哪一筆
for d_ms in (55.0, 30.0, 0.0, 100.0):
    lat = make(dict(delay=True, delay_ms=d_ms, jitter_ms=0.0, motor=False))
    quad = FakeQuad(1)
    cmds = [1.0 + k for k in range(8)]                   # 第 k 步的指令 f = k + 1；重設前的指令 = 0.2438
    got = run_steps(lat, quad, cmds)
    ok = True
    first_bad = ""
    for k in range(3, 8):
        for i in range(10):
            t_in = i * 0.005
            j = min(max(math.ceil((d_ms / 1000.0 - t_in) / DT - 1e-9), 0), lat.H - 1)
            want = cmds[k - j]
            if abs(got[k][i] - want) > 1e-6:
                ok = False
                first_bad = first_bad or f"第 {k} 步 t_in {t_in * 1000:.0f} ms 拿到 {got[k][i]:g}，應為 {want:g}"
    pattern = [int(round(cmds[5] - g)) for g in got[5]]   # 第 5 步每小步用的是幾步前的指令
    check(f"延遲 {d_ms:g} ms 每小步選的指令", ok, f"第 5 步每小步用 j = {pattern}" + (f"；{first_bad}" if first_bad else ""))

# ---------------------------------------------------------------- 2. 抖動：生效的指令不倒退
torch.manual_seed(0)
lat = make(dict(delay=True, delay_ms=[30.0, 100.0], jitter_ms=[0.0, 30.0], motor=False), n=64)
quad = FakeQuad(64)
z = torch.zeros(64, 3)
q = torch.tensor([[1.0, 0, 0, 0]]).repeat(64, 1)
lat.reset(torch.arange(64), torch.tensor([[0, 0, 0, 0.0]]).repeat(64, 1), torch.tensor([[0, 0, 0, 0.0]]).repeat(64, 1))
seq = []
for k in range(200):
    cmd = torch.full((64, 4), float(k + 1))
    quad.log.clear()
    lat.simulate(quad, z, z, q, z, cmd, torch.full((64,), k, dtype=torch.long))
    seq += [e["f"] for e in quad.log]
seq = torch.stack(seq)                                   # (小步, 64)，值 = 生效指令的步數 + 1
back = int((seq[1:] < seq[:-1]).sum())
age = (torch.arange(seq.shape[0]).unsqueeze(1) * 0.005 - (seq - 1) * DT)    # 生效的指令送出多久了（秒）
check("抖動 0～30 ms：生效的指令從不倒退回舊的", back == 0, f"倒退次數 {back}；生效指令的年齡 {age[200:].min() * 1000:.0f}～{age[200:].max() * 1000:.0f} ms")

# ---------------------------------------------------------------- 3. 馬達反應
f_up = 0.2438 * (0.75 / 0.65) ** 1.3                    # u_cmd 剛好 0.75
z = torch.zeros(1, 3)
q = torch.tensor([[1.0, 0, 0, 0]])
lat2 = make(dict(delay=False, motor=True, tau_up_ms=30.0, tau_dn_ms=100.0, p_real=1.3, u_hover=0.65, p_prog=1.3,
                 f_hover_prog=0.2438, t_hover_prog=0.65))
quad2 = FakeQuad(1)
lat2.simulate(quad2, z, z, q, z, torch.tensor([[0, 0, 0, f_up]]), torch.zeros(1, dtype=torch.long))
u_from_force = [0.65 * (float(e["force"][0]) / (3.15 * 9.81)) ** (1 / 1.3) for e in quad2.log]
y30 = u_from_force[5]                                    # 第 6 小步結束 = 30 ms
want30 = 0.65 + 0.10 * (1 - math.exp(-1))
check("推力加大 τ_up 30 ms：30 ms 後走完 63.2%", abs(y30 - want30) < 1e-4, f"y(30 ms) = {y30:.4f}，應為 {want30:.4f}")
lat3 = make(dict(delay=False, motor=True, tau_up_ms=30.0, tau_dn_ms=100.0, p_real=1.3, u_hover=0.65, p_prog=1.3,
                 f_hover_prog=0.2438, t_hover_prog=0.65))
quad3 = FakeQuad(1)
f_dn = 0.2438 * (0.55 / 0.65) ** 1.3                    # u_cmd 0.55
lat3.simulate(quad3, z, z, q, z, torch.tensor([[0, 0, 0, f_dn]]), torch.zeros(1, dtype=torch.long))
u_dn = [0.65 * (float(e["force"][0]) / (3.15 * 9.81)) ** (1 / 1.3) for e in quad3.log]
frac_up, frac_dn = (y30 - 0.65) / 0.10, (0.65 - u_dn[5]) / 0.10
want_dn = 1 - math.exp(-0.3)
check("推力減小 τ_dn 100 ms：30 ms 後只走 25.9%（比加大慢）", abs(frac_dn - want_dn) < 1e-3 and frac_dn < frac_up,
      f"加大 {frac_up * 100:.1f}%、減小 {frac_dn * 100:.1f}%")

# ---------------------------------------------------------------- 4. 穩態
for p in (1.3, 1.67):
    lat = make(dict(delay=False, motor=True, tau_up_ms=1e-3, tau_dn_ms=1e-3, p_real=p, u_hover=0.65, p_prog=p,
                    f_hover_prog=0.2438, t_hover_prog=0.65))
    quad = FakeQuad(1)
    errs = []
    f_sat = 0.2438 * (1 / 0.65) ** p                     # 油門到 1 的推力比例（p 1.3：0.427；1.67：0.500）
    for f in (0.10, 0.2438, 0.30, 0.40):
        quad.log.clear()
        lat.simulate(quad, z, z, q, z, torch.tensor([[0, 0, 0, f]]), torch.zeros(1, dtype=torch.long))
        errs.append(abs(float(quad.log[-1]["force"][0]) - 3.15 * 9.81 * f / 0.2438))
    check(f"穩態（p_real = p_prog = {p}）推力 = m·g·f / f_hover（油門 < 1）", max(errs) < 1e-3, f"最大差 {max(errs):.2e} N")
    quad.log.clear()
    lat.simulate(quad, z, z, q, z, torch.tensor([[0, 0, 0, 0.5]]), torch.zeros(1, dtype=torch.long))
    sat = float(quad.log[-1]["force"][0]) / (3.15 * 9.81)
    want_sat = min((1 / 0.65) ** p, 0.5 / 0.2438)          # 飽和時 = 油門 1 的推力；不飽和時照比例
    check(f"f 0.5（p = {p}）：油門限制在 1 以內", abs(sat - want_sat) < 1e-4,
          f"f 超過 {f_sat:.3f} 油門就到 1；f 0.5 → 推力/重量 {sat:.3f}（模擬器原本 {0.5 / 0.2438:.3f}）")
lat = make(dict(delay=False, motor=True, tau_up_ms=1e-3, tau_dn_ms=1e-3, p_real=1.3, u_hover=0.65, p_prog=1.67,
                f_hover_prog=0.2438, t_hover_prog=0.65))
quad = FakeQuad(1)
quad.log.clear()
lat.simulate(quad, z, z, q, z, torch.tensor([[0, 0, 0, 0.30]]), torch.zeros(1, dtype=torch.long))
ratio = float(quad.log[-1]["force"][0]) / (3.15 * 9.81)
want = (0.30 / 0.2438) ** (1.3 / 1.67)
check("p_real 1.3、程式 1.67：推力比 policy 想要的小", abs(ratio - want) < 1e-4 and ratio < 0.30 / 0.2438,
      f"f 0.30 → 推力/重量 {ratio:.3f}（policy 以為 {0.30 / 0.2438:.3f}，修正量少 {(1 - (ratio - 1) / (0.30 / 0.2438 - 1)) * 100:.0f}%）")

# ---------------------------------------------------------------- 5. 開頭不生效
lat = make(dict(delay=True, delay_ms=55.0, jitter_ms=0.0, motor=True, tau_up_ms=30.0, tau_dn_ms=100.0, p_real=1.3,
                u_hover=0.66, p_prog=1.67, hold_start_s=0.49))
quad = FakeQuad(1)
rates_log, u_log = [], []
for k in range(14):
    quad.log.clear()
    lat.simulate(quad, z, z, q, z, torch.tensor([[0.3, 0.3, 0.3, 0.40]]), torch.full((1,), k, dtype=torch.long))
    for e in quad.log:
        rates_log.append(float(e["rates"][0, 0]))
        u_log.append(0.66 * (float(e["force"][0]) / (3.15 * 9.81)) ** (1 / 1.3))
n_hold = next(i for i, r in enumerate(rates_log) if r != 0.0)        # 開頭角速度 0 的小步數
u_hold_err = max(abs(u - 0.66) for u in u_log[:n_hold])
check("開頭 0.49 s 不生效：角速度 0、油門停在懸停 0.66", n_hold == 98 and u_hold_err < 1e-5
      and abs(rates_log[n_hold] - 0.3) < 1e-6 and u_log[n_hold] > 0.66,
      f"不生效 {n_hold} 小步（{n_hold * 5} ms），期間油門最大偏離 {u_hold_err:.1e}；之後第一小步角速度 {rates_log[n_hold]:.3f}、油門 {u_log[n_hold]:.4f}")

# ---------------------------------------------------------------- 6. 梯度
lat = make(dict(delay=True, delay_ms=55.0, jitter_ms=0.0, motor=True, tau_up_ms=30.0, tau_dn_ms=100.0, p_real=1.3,
                u_hover=0.65, p_prog=1.3), n=2)
quad = FakeQuad(2)
z2 = torch.zeros(2, 3)
q2 = torch.tensor([[1.0, 0, 0, 0]]).repeat(2, 1)
leaves, forces = [], []
for k in range(4):
    c = torch.tensor([[0.1, 0.0, 0.0, 0.25], [0.0, 0.1, 0.0, 0.26]], requires_grad=True)
    leaves.append(c)
    quad.log.clear()
    lat.simulate(quad, z2, z2, q2, z2, c * 1.0, torch.full((2,), k, dtype=torch.long))
    forces.append(torch.stack([e["force_t"] for e in quad.log]))
    if k == 1:
        lat.reset(torch.tensor([1]), torch.tensor([[0, 0, 0, 0.2438]] * 2), torch.tensor([[0, 0, 0, 0.2438]] * 2))
loss = forces[3].sum()
loss.backward()
g_prev = float(leaves[2].grad[0, 3])     # 第 3 步的推力對第 2 步指令的梯度（55 ms 延遲：第 3 步大部分時間用第 2 步的）
g_now = float(leaves[3].grad[0, 3]) if leaves[3].grad is not None else 0.0
check("梯度從延遲後的推力傳回前一步的指令", g_prev > 0 and math.isfinite(g_prev),
      f"d推力/d上一步指令 = {g_prev:.1f}、d推力/d這一步指令 = {g_now:.1f}（這一步的指令還沒生效 → 0）")
lat.detach_state()
c = torch.tensor([[0.1, 0.0, 0.0, 0.25], [0.0, 0.1, 0.0, 0.26]], requires_grad=True)
quad.log.clear()
lat.simulate(quad, z2, z2, q2, z2, c * 1.0, torch.full((2,), 4, dtype=torch.long))
torch.stack([e["force_t"] for e in quad.log]).sum().backward()
check("detach_state 後可以再算一段（不會重複反傳到上一段）", True)

# ---------------------------------------------------------------- 7. thrust_ref: max_thrust（(b)）
G = 9.81
base = dict(delay=True, delay_ms=55.0, jitter_ms=0.0, motor=True, tau_up_ms=30.0, tau_dn_ms=100.0, p_real=1.4,
            u_hover=0.66, p_prog=1.3)
# 7a. 標稱機體：S = 126.75 × 0.2438 = 30.9017，m·g = 30.9015（差 6e-6），和 weight 逐小步幾乎相同
qa, qb = FakeQuad(1), FakeQuad(1)
la, lb = make(dict(base, thrust_ref="weight"), quad=qa), make(dict(base, thrust_ref="max_thrust"), quad=qb)
fa, fb = [], []
for k, f in enumerate([0.20, 0.30, 0.15, 0.26, 0.40, 0.10, 0.2438, 0.33]):
    for lat, quad, out in ((la, qa, fa), (lb, qb, fb)):
        quad.log.clear()
        lat.simulate(quad, z, z, q, z, torch.tensor([[0.1, 0.0, 0.0, f]]), torch.full((1,), k, dtype=torch.long))
        out += [float(e["force"][0]) for e in quad.log]
rel = max(abs(x - y) / abs(y) for x, y in zip(fb, fa))
check("max_thrust：標稱機體（3.15 kg、126.75）和 weight 相同", rel < 1e-4, f"80 小步推力最大相對差 {rel:.1e}")

# 7b. p_real = p_prog、u_hover = t_hover_prog：穩態推力 = f × max_thrust（輕、標稱、重三架）
masses, thrusts = [2.95, 3.15, 3.35], [142.5, 126.75, 111.0]
quad = FakeQuad(3, masses, thrusts)
lat = make(dict(delay=False, motor=True, tau_up_ms=1e-3, tau_dn_ms=1e-3, p_real=1.3, u_hover=0.65, p_prog=1.3,
                thrust_ref="max_thrust"), n=3, quad=quad)
z3, q3 = torch.zeros(3, 3), torch.tensor([[1.0, 0, 0, 0]]).repeat(3, 1)
errs = []
for f in (0.10, 0.2438, 0.30, 0.40):
    quad.log.clear()
    lat.simulate(quad, z3, z3, q3, z3, torch.tensor([[0, 0, 0, f]]).repeat(3, 1), torch.zeros(3, dtype=torch.long))
    errs.append(float((quad.log[-1]["force"] - f * torch.tensor(thrusts)).abs().max()))
check("max_thrust：p_real = p_prog、u_hover = t_hover_prog 時穩態推力 = f × max_thrust（質量、max_thrust 都不同的三架）",
      max(errs) < 1e-3, f"最大差 {max(errs):.2e} N")

# 7c. 起始、重設、開頭不生效：油門 = 這架的懸停油門，推力 = m·g
cfg_c = dict(delay=True, delay_ms=55.0, jitter_ms=0.0, motor=True, tau_up_ms=30.0, tau_dn_ms=100.0, p_real=[1.1, 1.6],
             u_hover=[0.62, 0.69], p_prog=1.3, thrust_ref="max_thrust", hold_start_s=0.2)
torch.manual_seed(1)
quad = FakeQuad(3, masses, thrusts)
lat = make(cfg_c, n=3, quad=quad)
mg = torch.tensor(masses) * G


def force_at(y):
    return quad.max_thrust * 0.2438 * (y / lat.u_hover) ** lat.p_real


e0 = float((force_at(lat.y) - mg).abs().max())
want_y = lat.u_hover * (mg / (quad.max_thrust * 0.2438)) ** (1 / lat.p_real)
quad.m, quad.max_thrust = torch.tensor([3.35, 2.95, 3.15]), torch.tensor([111.0, 142.5, 126.75])   # 重設時換機體（環境的隨機化）
mg = quad.m * G
lat.reset(torch.tensor([0, 1]), torch.tensor([[0, 0, 0, 0.2438]] * 3), torch.tensor([[0, 0, 0, 0.2438]] * 3), quad=quad)
e1 = float((force_at(lat.y)[0:2] - mg[0:2]).abs().max())
hold_err = 0.0
for k in range(4):                                       # 0.2 s = 4 步，指令推力 0.40（不生效）
    quad.log.clear()
    lat.simulate(quad, z3, z3, q3, z3, torch.tensor([[0.3, 0.3, 0.3, 0.40]]).repeat(3, 1), torch.full((3,), k, dtype=torch.long))
    hold_err = max(hold_err, max(float((e["force"][0:2] - mg[0:2]).abs().max()) for e in quad.log))
check("max_thrust：起始、重設、開頭不生效時推力 = m·g（油門 = 這架的懸停油門）", max(e0, e1, hold_err) < 1e-3,
      f"建立時 {e0:.1e} N、重設後 {e1:.1e} N、不生效期間 {hold_err:.1e} N；懸停油門 {[round(float(v), 3) for v in want_y]}")

# 7d. 錯誤處理
try:
    make(dict(motor=True, thrust_ref="max_thrust"))
    ok = False
except ValueError:
    ok = True
try:
    make(dict(motor=True, thrust_ref="maxthrust"), quad=FakeQuad(1))
    ok2 = False
except ValueError:
    ok2 = True
lat_off = make(dict(motor=False, thrust_ref="max_thrust"))            # 馬達反應沒開：用不到 quad，不報錯
check("max_thrust：沒給 quad、thrust_ref 拼錯會報錯；馬達反應關閉時不需要 quad", ok and ok2 and lat_off is not None)

print("\n全部通過" if not FAILS else f"\n失敗 {len(FAILS)} 項：{FAILS}")
sys.exit(1 if FAILS else 0)
