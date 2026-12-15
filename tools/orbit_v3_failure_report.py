#!/usr/bin/env python3
"""
整理 tools/orbit_v3_failure_diag.py 的輸出（v3 提早結束的診斷）：表格與圖。本專案新增（2026-10-20，pro 6000）。
讀 <dir>/<模式>/per_drone.csv 與 series_<模式>_s<種子>.npz（每種模式一個子資料夾，同時跑的輸出）。
同一個（種子, 架）在每種模式下的機體、延遲參數、起點完全相同 → 可以逐架對照「哪些模式在這一架失敗」。

用法：~/anaconda3/envs/droneenv/bin/python ~/drone/tools/orbit_v3_failure_report.py ~/drone/runs/orbit_latency/v3_failures
輸出：<dir>/report.txt、<dir>/fail_scatter.png、<dir>/fail_series.png
"""
import csv
import glob
import math
import os
import sys
from collections import defaultdict

import numpy as np

D = os.path.abspath(os.path.expanduser(sys.argv[1]))
ORDER = ["v3_det", "v3_obsn", "v3_sto", "v2_det", "v3best_det", "pd", "pd_true"]
rows = []
for f in sorted(glob.glob(os.path.join(D, "*", "per_drone.csv"))):
    rows += list(csv.DictReader(open(f)))
modes = [m for m in ORDER if any(r["mode"] == m for r in rows)]
NUM = ("seed", "env", "task", "mass", "max_thrust", "hover_frac", "d_ms", "tau_up_ms", "tau_dn_ms", "p_real", "u_hover", "y_hover",
       "f_need", "f_need_pct", "tw_max", "f0", "f0_tw", "z0", "vz0", "vh0", "tilt0_deg", "w0", "r0", "steps", "t_end", "jit_mean_ms",
       "vz_absmax", "vz_absmax_3s", "z_min", "z_max", "frac_in_03_after1s", "growth_median", "period_s", "tw_min", "tw_max_used",
       "fail_z", "fail_vz", "fail_r", "fail_w", "fail_tilt", "fail_f")
for r in rows:
    for k in NUM:
        v = r.get(k, "")
        r[k] = float(v) if v not in ("", None) else float("nan")
    r["seed"], r["env"] = int(r["seed"]), int(r["env"])
    r["fail"] = r["ended_early"] == "True"
by = {m: [r for r in rows if r["mode"] == m] for m in modes}
unit_fail = defaultdict(set)
for r in rows:
    if r["fail"]:
        unit_fail[(r["seed"], r["env"])].add(r["mode"])
out = []
P = lambda s="": out.append(s)  # noqa: E731

P(f"v3 提早結束診斷：{D}")
n_units = len({(r['seed'], r['env']) for r in rows})
P(f"每種模式 {len(by[modes[0]])} 個回合（{len({r['seed'] for r in rows})} 個種子 × {n_units // max(len({r['seed'] for r in rows}), 1)} 架），每架飛 "
  f"{int(np.nanmax([r['steps'] for r in rows]))} 步；同一個（種子, 架）在每種模式下參數與起點相同。")
P()
P("== 1. 每種模式")
P(f"{'模式':10s} {'失敗':>9s} {'<1.5s':>6s} {'1.5-3s':>6s} {'>3s':>5s}  原因                     1s後|vz|≤0.3(活著的)  |vz|最大(中位)")
for m in modes:
    rr = by[m]
    nf = [r for r in rr if r["fail"]]
    te = np.array([r["t_end"] for r in nf])
    reasons = defaultdict(int)
    for r in nf:
        reasons[r["reason"]] += 1
    alive = [r for r in rr if not r["fail"]]
    P(f"{m:10s} {len(nf):4d}/{len(rr):<4d} {int(np.sum(te < 1.5)):6d} {int(np.sum((te >= 1.5) & (te <= 3))):6d} {int(np.sum(te > 3)):5d}  "
      f"{dict(reasons)!s:24s} {np.nanmean([r['frac_in_03_after1s'] for r in alive]) * 100:8.1f}%   "
      f"{np.median([r['vz_absmax'] for r in rr]):.2f}")
P()
P("== 2. 同一架在別的模式有沒有失敗（列 = 在這個模式失敗的架；欄 = 這些架在其他模式也失敗的數目）")
P(f"{'':10s} " + " ".join(f"{m:>10s}" for m in modes))
for m in modes:
    us = [u for u, s in unit_fail.items() if m in s]
    P(f"{m:10s} " + " ".join(f"{sum(1 for u in us if m2 in unit_fail[u]):10d}" for m2 in modes))
P()
KEYS = [("d_ms", "d ms"), ("jit_mean_ms", "jit ms"), ("tau_up_ms", "tau_up"), ("tau_dn_ms", "tau_dn"), ("p_real", "p_real"),
        ("u_hover", "u_hover"), ("f_need_pct", "hover need %"), ("tw_max", "T/W max"), ("f0_tw", "start cmd T/W"),
        ("z0", "z0"), ("vz0", "vz0"), ("tilt0_deg", "tilt0"), ("mass", "mass"), ("max_thrust", "max_thrust")]
P("== 3. 失敗的架 vs 全部（平均；括號內 = 全部的範圍）")
P(f"{'參數':14s} {'全部':>8s} " + " ".join(f"{m:>10s}" for m in modes))
for k, lab in KEYS:
    allv = np.array([r[k] for r in by[modes[0]]])
    line = f"{lab:14s} {np.mean(allv):8.3f} "
    for m in modes:
        fv = [r[k] for r in by[m] if r["fail"]]
        line += f"{(np.mean(fv) if fv else float('nan')):10.3f} "
    P(line + f" ({np.min(allv):.3f}～{np.max(allv):.3f})")
P()
P("== 4. 失敗率依參數分組（每組約同樣多架；數字 = 失敗數/架數）")
for k, lab in [("tw_max", "T/W max"), ("f0_tw", "start cmd T/W"), ("d_ms", "d ms"), ("tau_dn_ms", "tau_dn ms"),
               ("p_real", "p_real"), ("z0", "z0 m"), ("vz0", "vz0 m/s"), ("f_need_pct", "hover need %")]:
    allv = np.array([r[k] for r in by[modes[0]]])
    edges = np.quantile(allv, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    P(f"  {lab}")
    for b in range(5):
        lo, hi = edges[b], edges[b + 1]
        line = f"    {lo:7.3f}～{hi:7.3f} "
        for m in modes:
            rr = [r for r in by[m] if (r[k] >= lo) and (r[k] <= hi if b == 4 else r[k] < hi)]
            line += f" {m}:{sum(r['fail'] for r in rr):3d}/{len(rr):<4d}"
        P(line)
P()
for m in modes:
    nf = sorted([r for r in by[m] if r["fail"]], key=lambda r: (r["t_end"]))
    if not nf or m.startswith("pd"):
        continue
    P(f"== 5. {m} 失敗的每一架（其他模式：同一架也失敗的模式）")
    P("  種子 架  時間   原因   d   jit  τup  τdn   p    u_h   m    S     懸停需   T/W最大 起始T/W  z0    vz0   傾斜0  失敗時z  vz   |vz|最大  其他模式")
    for r in nf:
        others = ",".join(x for x in modes if x != m and x in unit_fail[(r['seed'], r['env'])]) or "-"
        P(f"  {r['seed']:3d} {r['env']:3d} {r['t_end']:5.2f}s {r['reason']:6s} {r['d_ms']:4.0f} {r['jit_mean_ms']:4.0f} {r['tau_up_ms']:4.0f} "
          f"{r['tau_dn_ms']:4.0f} {r['p_real']:.2f} {r['u_hover']:.3f} {r['mass']:.2f} {r['max_thrust']:5.1f} {r['f_need_pct']:+6.1f}% "
          f"{r['tw_max']:6.2f} {r['f0_tw']:6.2f} {r['z0']:5.2f} {r['vz0']:+.2f} {r['tilt0_deg']:5.1f}° {r['fail_z']:6.2f} {r['fail_vz']:+5.2f} "
          f"{r['vz_absmax']:6.2f}  {others}")
    P()
txt = "\n".join(out)
open(os.path.join(D, "report.txt"), "w").write(txt + "\n")
print(txt)

# ---------------- 圖（文字用英文）
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 配色（dataviz 參考色盤，淺色底）：類別色照固定順序，只用前三色；文字用中性墨色
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#b5b4ae"
plt.rcParams.update({"text.color": "#0b0b0b", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "axes.edgecolor": "#8a8984", "grid.color": "#e6e5e1",
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
fig, axs = plt.subplots(2, len(modes), figsize=(4.2 * len(modes), 8), squeeze=False)
for j, m in enumerate(modes):
    rr = by[m]
    ok = [r for r in rr if not r["fail"]]
    bad = [r for r in rr if r["fail"]]
    for ax, (kx, ky, lx, ly) in zip(axs[:, j], [("tw_max", "d_ms", "max thrust / weight", "base delay d (ms)"),
                                                ("f0_tw", "z0", "start command thrust / weight", "start height z0 (m)")]):
        ax.scatter([r[kx] for r in ok], [r[ky] for r in ok], s=8, color=GRAY, label="flew on")
        ax.scatter([r[kx] for r in bad], [r[ky] for r in bad], s=28, color=BLUE, edgecolor="#fcfcfb", linewidth=0.8,
                   label="ended early")
        ax.set_xlabel(lx)
        ax.set_ylabel(ly)
        ax.grid(alpha=0.3)
    axs[0, j].set_title(f"{m}: {len(bad)}/{len(rr)} ended early")
    axs[0, j].legend(fontsize=8)
fig.suptitle("Which drones ended early (same parameters and start states in every column)", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(D, "fail_scatter.png"), dpi=85)
plt.close(fig)

# 失敗的架：z、vz 時間序列（每種 policy 模式最多 12 架），和同一架在 pd_true 的樣子
pol = [m for m in modes if not m.startswith("pd")]
fig, axs = plt.subplots(2, len(pol), figsize=(5.5 * len(pol), 8), squeeze=False)
ser = {}
for f in glob.glob(os.path.join(D, "*", "series_*_s*.npz")):
    b = os.path.basename(f)[7:-4]
    m, s = b.rsplit("_s", 1)
    ser[(m, int(s))] = np.load(f)
for j, m in enumerate(pol):
    bad = sorted([r for r in by[m] if r["fail"]], key=lambda r: r["t_end"])[:12]
    for r in bad:
        S = ser.get((m, r["seed"]))
        if S is None:
            continue
        t = S["t"]
        axs[0, j].plot(t, S["z"][:, r["env"]], lw=1.2, color=BLUE)
        axs[1, j].plot(t, S["vz"][:, r["env"]], lw=1.2, color=BLUE)
        Sp = ser.get(("pd_true", r["seed"]))
        if Sp is not None:
            axs[0, j].plot(t, Sp["z"][:, r["env"]], lw=1.0, ls="--", color=ORANGE)
            axs[1, j].plot(t, Sp["vz"][:, r["env"]], lw=1.0, ls="--", color=ORANGE)
    for ax, yl in zip(axs[:, j], ("height z (m)", "vertical speed vz (m/s)")):
        ax.set_xlim(0, 4)
        ax.grid(alpha=0.3)
        ax.set_ylabel(yl)
        ax.set_xlabel("time (s)")
    axs[0, j].axhline(0.3, color="#52514e", lw=0.8, ls=":")
    axs[0, j].plot([], [], color=BLUE, lw=1.2, label=f"{m} (policy)")
    axs[0, j].plot([], [], color=ORANGE, lw=1.0, ls="--", label="same drone, pd_true controller")
    axs[0, j].legend(fontsize=8, loc="upper right")
    axs[0, j].set_title(f"{m}: drones that ended early (up to 12, earliest first)\ndotted line = 0.3 m floor (episode ends below it)")
fig.tight_layout()
fig.savefig(os.path.join(D, "fail_series.png"), dpi=85)
plt.close(fig)
print(f"圖 → {os.path.join(D, 'fail_scatter.png')}、{os.path.join(D, 'fail_series.png')}")
