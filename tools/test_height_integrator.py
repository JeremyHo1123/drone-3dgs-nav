#!/usr/bin/env python3
"""
v4 單元測試（2026-10-29，pro 6000）：envs/assets/height_integrator.py 的高度積分器、
algorithms/gradnav_vla_moe.py 的 BatchLowPassFilter.restart_envs。只用 torch，不建立環境。
用法：cd ~/drone/repos/grad_nav && ~/anaconda3/envs/droneenv/bin/python ~/drone/tools/test_height_integrator.py
"""
import os
import sys

import torch

GN = os.path.expanduser("~/drone/repos/grad_nav")
sys.path.insert(0, GN)
os.chdir(GN)
from envs.assets.height_integrator import HeightIntegrator  # noqa: E402
from algorithms.gradnav_vla_moe import BatchLowPassFilter  # noqa: E402

ok = 0
fail = 0


def check(name, cond, info=""):
    global ok, fail
    if cond:
        ok += 1
        print(f"  通過  {name}")
    else:
        fail += 1
        print(f"  失敗  {name} {info}")


torch.manual_seed(0)
N, dt, H = 5, 0.05, 1.0
print("1. 積分器：一步的數學")
hi = HeightIntegrator(dict(enabled=True, k_I=0.1, f_max=0.06), N, "cpu", dt, H)
cmd = torch.rand(N, 4) * 0.3
cmd0 = cmd.clone()
z = torch.tensor([0.8, 1.0, 1.2, 0.0, 3.0])
out = hi.apply(cmd, z, torch.zeros(N, dtype=torch.long))
fI = (0.1 * dt * (H - z)).clamp(-0.06, 0.06)
check("f_I = k_I·dt·(H − z)", torch.allclose(hi.f_I, fI))
check("角速度不變", torch.equal(out[:, 0:3], cmd[:, 0:3]))
check("推力 = clamp(f + f_I, 0, 0.5)", torch.allclose(out[:, 3], (cmd[:, 3] + fI).clamp(0, 0.5)))
check("不改輸入的 command（觀測用的動作不含 f_I）", torch.equal(cmd, cmd0))

print("2. 累加、上限、歸零")
hi = HeightIntegrator(dict(enabled=True, k_I=0.1, f_max=0.06), N, "cpu", dt, H)
for _ in range(1000):
    hi.apply(cmd, torch.full((N,), 0.5), torch.zeros(N, dtype=torch.long))
check("長時間低 0.5 m → f_I 到上限 0.06", torch.allclose(hi.f_I, torch.full((N,), 0.06)))
hi.reset(torch.tensor([1, 3]))
check("reset 只歸零指定的架", hi.f_I[1] == 0 and hi.f_I[3] == 0 and hi.f_I[0] == 0.06)
out = hi.apply(torch.full((N, 4), 0.49), torch.full((N,), 0.5), torch.zeros(N, dtype=torch.long))
check("總推力不超過 0.5", float(out[:, 3].max()) <= 0.5)

hi = HeightIntegrator(dict(enabled=True, k_I=0.1, f_max=0.06, e_clip=0.1), N, "cpu", dt, H)
hi.apply(cmd, torch.tensor([0.0, 0.95, 1.0, 1.05, 3.0]), torch.zeros(N, dtype=torch.long))
check("e_clip 0.1：誤差先限制在 ±0.1 再累加",
      torch.allclose(hi.f_I, 0.1 * dt * torch.tensor([0.1, 0.05, 0.0, -0.05, -0.1])))

print("3. 開頭不累加（freeze_s）")
hi = HeightIntegrator(dict(enabled=True, k_I=0.1, f_max=0.06, freeze_s=1.0), N, "cpu", dt, H)
steps = torch.tensor([0, 10, 19, 20, 30])
hi.apply(cmd, torch.full((N,), 0.5), steps)
check("步數 × dt < 1 s 的架不累加", torch.equal(hi.f_I[:3], torch.zeros(3)) and bool((hi.f_I[3:] > 0).all()))

print("4. 梯度")
hi = HeightIntegrator(dict(enabled=True, k_I=0.1, f_max=0.06), N, "cpu", dt, H)
z = torch.full((N,), 0.9, requires_grad=True)
out = hi.apply(cmd, z, torch.zeros(N, dtype=torch.long))
out[:, 3].sum().backward()
check("d推力/dz = −k_I·dt", torch.allclose(z.grad, torch.full((N,), -0.1 * dt)))
hi.detach_state()
check("detach_state 後 f_I 不帶計算圖", not hi.f_I.requires_grad)
try:
    HeightIntegrator(dict(k_I=-1.0), N, "cpu", dt, H)
    check("k_I 負的要報錯", False)
except ValueError:
    check("k_I 負的要報錯", True)

print("5. LPF：沒呼叫 restart_envs = 原本的公式")
a = 0.5
f1, f2 = BatchLowPassFilter(alpha=a, batch_size=N), BatchLowPassFilter(alpha=a, batch_size=N)
xs = [torch.rand(N) for _ in range(6)]
last = None
same = True
for x in xs:
    y = f1.filter(x)
    ref = x.clone() if last is None else a * x + (1 - a) * last
    same &= torch.equal(y, ref)
    last = ref
check("逐步和 a·x + (1−a)·上一步 完全相同", same)

print("6. LPF：restart_envs")
f = BatchLowPassFilter(alpha=a, batch_size=N)
f.filter(torch.ones(N))
f.filter(torch.ones(N))
f.restart_envs(torch.tensor([0, 2]))
y = f.filter(torch.zeros(N))
check("start=None：重新開始的架第一步用原值、其他照公式", torch.equal(y, torch.tensor([0.0, 0.5, 0.0, 0.5, 0.5])))
y = f.filter(torch.zeros(N))
check("下一步恢復公式", torch.equal(y, torch.tensor([0.0, 0.25, 0.0, 0.25, 0.25])))
f.restart_envs(torch.tensor([1]), -0.2)
y = f.filter(torch.ones(N))
check("給 start：a·x + (1−a)·start", torch.allclose(y, torch.tensor([0.5, 0.5 + 0.5 * -0.2, 0.5, 0.625, 0.625])))
f.restart_envs(torch.tensor([0]))
f.restart_envs(torch.tensor([4]))
y = f.filter(torch.full((N,), 2.0))
check("兩次 restart 合併", float(y[0]) == 2.0 and float(y[4]) == 2.0 and float(y[1]) != 2.0)
x = torch.rand(N, requires_grad=True)
f.restart_envs(torch.tensor([3]))
f.filter(x).sum().backward()
g = torch.full((N,), a)
g[3] = 1.0
check("梯度：重新開始的架 1、其他 α", torch.allclose(x.grad, g))

print(f"\n結果：{ok} 通過、{fail} 失敗")
sys.exit(1 if fail else 0)
