"""用 KV370 馬達模型 + 槳係數對「螺距/直徑」的關係，推 1355（13x5.5）的推力曲線。"""
import numpy as np
from motor_model2 import M, predict, D, RPM, G
IN = 0.0254
props = {  # 名稱: (直徑 in, 螺距 in)
    "UC1865 18in": (18, 6.5), "UC1651 16in": (16, 5.1), "UP1655 16in": (16, 5.5),
    "UP1555 15in": (15, 5.5), "UC1555 15in": (15, 5.5)}
print("各槳的無因次係數（C_T = kT/D⁴、C_Q = kQ/D⁵，同一馬達模型擬合）")
rows = []
for kv in ("KV370", "KV400"):
    m = M[kv]
    for k in m["kT"]:
        name = " ".join(k.split()[1:]); d, p = props[name]; Dm = d * IN
        ct, cq = m["kT"][k] / Dm ** 4, m["kQ"][k] / Dm ** 5
        rows.append((kv, name, p / d, ct, cq))
        print(f"  {kv} {name:12s} P/D {p/d:.3f}  C_T {ct*1e3:.3f}e-3  C_Q {cq*1e4:.3f}e-4  C_T/C_Q {ct/cq:.1f}")
r = np.array([(x[2], x[3], x[4]) for x in rows])
ct_fit = np.polyfit(r[:, 0], r[:, 1], 1); cq_fit = np.polyfit(r[:, 0], r[:, 2], 1)
pd = 5.5 / 13
print(f"\n線性外推到 1355（P/D {pd:.3f}）：C_T {np.polyval(ct_fit, pd)*1e3:.3f}e-3  C_Q {np.polyval(cq_fit, pd)*1e4:.3f}e-4")
m = M["KV370"]; Dm = 13 * IN
cases = {"係數照 P/D 外推": (np.polyval(ct_fit, pd), np.polyval(cq_fit, pd))}
for name in ("UP1555 15in", "UC1651 16in", "UP1655 16in", "UC1865 18in"):
    k = "KV370 " + name
    d, _ = props[name]; cases[f"{name.split()[0]} 係數（P/D {props[name][1]/d:.2f}）"] = (m["kT"][k] / (d * IN) ** 4, m["kQ"][k] / (d * IN) ** 5)
print("\nKV370 + 13 吋 1355 的預測（23 V）")
for lab, (ct, cq) in cases.items():
    kT, kQ = ct * Dm ** 4, cq * Dm ** 5
    f = lambda d: predict(m, kT, kQ, d)[0]
    p = np.log(f(1.0) / f(0.65)) / np.log(1 / 0.65)
    # 3.15 kg 懸停需要每顆 787.5 g → 找油門
    us = np.linspace(0.3, 1.0, 701); Ts = np.array([f(u) for u in us])
    uh = np.interp(3150 / 4, Ts, us)
    print(f"  {lab:24s} 100% {f(1.0):5.0f} g/顆  65% {f(0.65):5.0f} g  p(65→100) {p:.3f}  → 3.15 kg 懸停油門 {uh:.3f}")
