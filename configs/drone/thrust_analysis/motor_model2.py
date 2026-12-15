"""
改良版：不用粗糙的扭矩欄（只到 0.01 Nm）。
  電氣：ω = Kv (d V − I R)
  電流：I = I0 + Kv · kQ · ω²     （扭矩常數 = 1/Kv，SI 單位；kQ 每支槳一個）
兩式一起擬合：Kv、R 由第一式；I0（共用）與各槳 kQ 由第二式線性最小平方。
"""
import numpy as np
from ea4014_tables import load
D = load(); RPM = 2 * np.pi / 60; G = 9.80665

def fit(kv):
    keys = [k for k in D if k.startswith(kv)]
    A, b = [], []
    for k in keys:
        u, V, T, I, n, *_ = D[k].T
        A += list(np.c_[u / 100 * V, -I]); b += list(n * RPM)
    (Kv, KvR), *_ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
    # I = I0 + sum_k [prop==k] * c_k * ω²，c_k = Kv*kQ_k
    rows, y = [], []
    for j, k in enumerate(keys):
        u, V, T, I, n, *_ = D[k].T
        w2 = (n * RPM) ** 2
        for wi, Ii in zip(w2, I):
            r = np.zeros(1 + len(keys)); r[0] = 1; r[1 + j] = wi; rows.append(r); y.append(Ii)
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(y), rcond=None)
    I0 = sol[0]; kQ = {k: sol[1 + j] / Kv for j, k in enumerate(keys)}
    kT = {k: np.median(D[k][:, 2] / 1000 * G / (D[k][:, 4] * RPM) ** 2) for k in keys}
    Ires = np.array(y) - np.array(rows) @ sol
    return dict(Kv=Kv, R=KvR / Kv, I0=I0, kQ=kQ, kT=kT, Irms=np.sqrt(np.mean(Ires ** 2)))

def predict(m, kT, kQ, d, V=23.0):
    # ω = Kv(dV − R(I0 + Kv kQ ω²)) → Kv² R kQ ω² + ω − Kv(dV − R I0) = 0
    a, b, c = m["Kv"] ** 2 * m["R"] * kQ, 1.0, -m["Kv"] * (d * V - m["R"] * m["I0"])
    w = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    return kT * w ** 2 / G * 1000, w / RPM, m["I0"] + m["Kv"] * kQ * w ** 2

def pseg(f):  # 65%→100% 區段指數
    return np.log(f(1.0) / f(0.65)) / np.log(1 / 0.65)

M = {kv: fit(kv) for kv in ("KV370", "KV400")}
for kv, m in M.items():
    print(f"{kv}：Kv {m['Kv']/RPM:.0f} rpm/V  R {m['R']*1000:.0f} mΩ  I0 {m['I0']:.2f} A  電流擬合誤差 {m['Irms']:.2f} A")
print("\n驗證（16 吋 → 15 吋，槳係數按 D⁴/D⁵ 縮放）")
for kv, src, dst in [("KV400", "KV400 UC1651 16in", "KV400 UC1555 15in"), ("KV370", "KV370 UC1651 16in", "KV370 UP1555 15in"), ("KV400", "KV400 UC1651 16in", "KV400 UP1555 15in")]:
    m = M[kv]; s = 15 / 16; kT, kQ = m["kT"][src] * s ** 4, m["kQ"][src] * s ** 5
    u, V, T = D[dst][:, 0] / 100, D[dst][:, 1], D[dst][:, 2]
    Tp = np.array([predict(m, kT, kQ, d, v)[0] for d, v in zip(u, V)])
    e = (Tp / T - 1) * 100
    print(f"  {src} → {dst}：拉力誤差 {e.min():+.0f}%~{e.max():+.0f}%  p 實際 {np.log(T[-1]/np.interp(.65,u,T))/np.log(1/.65):.3f} 預測 {pseg(lambda d: predict(m,kT,kQ,d)[0]):.3f}")

print("\n13 吋預測（以 15 吋槳的係數按 D⁴/D⁵ 縮放；UP、UC 兩種槳型當上下界）")
for kv, m in M.items():
    for src in [k for k in m["kT"] if "15in" in k]:
        s = 13 / 15; kT, kQ = m["kT"][src] * s ** 4, m["kQ"][src] * s ** 5
        f = lambda d: predict(m, kT, kQ, d)[0]
        Tmax, rpm, Imax = predict(m, kT, kQ, 1.0)
        print(f"  {kv} 以 {src.split()[1]} 縮放：100% 拉力 {Tmax:5.0f} g/顆（{Tmax*4/1000:.2f} kgf 四顆） 電流 {Imax:4.1f} A  "
              f"65% 拉力 {f(0.65):4.0f} g  p(65→100) {pseg(f):.3f}")
