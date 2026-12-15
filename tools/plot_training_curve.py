#!/usr/bin/env python
"""畫 GRaD-Nav++ 訓練曲線（讀 tools/train_orbit.sh 產生的文字紀錄檔）。

紀錄檔裡每一輪有一行 `iter N: ep loss ..., ep len ..., value loss ...`（上游格式）。
ep loss 是「回合總獎勵取負號」，這裡轉回正的總分。
若紀錄檔另有 `reward terms iter N: survive 8.000, look -0.041, ...`（2026-09-26 起的繞圈環境 v2 才有，
由 algorithms/gradnav_vla_moe.py 印出，是該輪 32 步 × 全部環境的每步平均），會另外畫一張逐項圖。

用法：
  python tools/plot_training_curve.py <train_*.log> --out <輸出.png>
  逐項圖存成 <輸出>_terms.png
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SERIES = "#2a78d6"
REF = "#8a8984"

ITER_RE = re.compile(r"^iter (\d+): ep loss ([-\d.infa]+), ep discounted loss [-\d.infa]+, vae loss [-\d.]+, "
                     r"moe aux loss [-\d.]+, ep len ([-\d.]+), fps total [-\d.]+, value loss ([-\d.]+)")
TERMS_RE = re.compile(r"^reward terms iter (\d+): (.*)$")


def parse(path):
    its, total, length, vloss = [], [], [], []
    terms = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        m = ITER_RE.match(line)
        if m:
            loss = float(m.group(2))
            if loss != loss or abs(loss) == float("inf"):
                continue
            its.append(int(m.group(1)))
            total.append(-loss)
            length.append(float(m.group(3)))
            vloss.append(float(m.group(4)))
            continue
        m = TERMS_RE.match(line)
        if m:
            it = int(m.group(1))
            for kv in m.group(2).split(","):
                k, v = kv.strip().rsplit(" ", 1)
                terms.setdefault(k, ([], []))
                terms[k][0].append(it)
                terms[k][1].append(float(v))
    return its, total, length, vloss, terms


def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=8)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.set_xlabel("訓練輪數（iteration）", color=INK2, fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    its, total, length, vloss, terms = parse(a.log)
    if not its:
        raise SystemExit(f"{a.log} 裡找不到 'iter N: ep loss ...' 行")
    per_step = [t / l if l > 0 else float("nan") for t, l in zip(total, length)]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), facecolor=SURFACE)
    ax = axes[0, 0]
    ax.plot(its, total, color=SERIES, linewidth=2)
    style(ax, "回合總分（一回合每一步的獎勵加總）", "分")
    ax.annotate(f"{total[-1]:.0f}", (its[-1], total[-1]), textcoords="offset points", xytext=(-4, 8),
                ha="right", color=INK, fontsize=10)

    ax = axes[0, 1]
    ax.plot(its, length, color=SERIES, linewidth=2)
    ax.axhline(700, color=REF, linewidth=1, linestyle="--")
    ax.text(its[0], 700, "  上限 700 步（35 秒）", va="bottom", color=INK2, fontsize=9)
    style(ax, "回合長度（沒墜毀、沒飛出範圍撐了幾步）", "步")

    ax = axes[1, 0]
    ax.plot(its, per_step, color=SERIES, linewidth=2)
    style(ax, "每一步的平均分數（回合總分 ÷ 回合長度）", "分／步")
    lo = min(v for v in per_step[len(per_step) // 5:] if v == v)
    ymin = max(lo - 0.5, min(v for v in per_step if v == v))
    ax.set_ylim(ymin, max(8.2, max(v for v in per_step if v == v) + 0.3))
    cut = [i for i, v in zip(its, per_step) if v == v and v < ymin]
    if cut:
        ax.text(0.99, 0.03, f"第 {cut[0]}–{cut[-1]} 輪之間有低於 {ymin:.1f} 分的點，超出畫面未畫",
                transform=ax.transAxes, ha="right", va="bottom", color=INK2, fontsize=9)
    ax.annotate(f"{per_step[-1]:.2f}", (its[-1], per_step[-1]), textcoords="offset points", xytext=(-4, 8),
                ha="right", color=INK, fontsize=10)

    ax = axes[1, 1]
    ax.plot(its, vloss, color=SERIES, linewidth=2)
    ax.set_yscale("log")
    style(ax, "critic 的誤差（value loss，對數刻度）", "誤差")

    fig.suptitle(a.title or Path(a.log).name, x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(f"已存 {out}（{len(its)} 輪）")

    if terms:
        names = list(terms.keys())
        n = len(names)
        cols = 4
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.0 * rows), facecolor=SURFACE, squeeze=False)
        for i, k in enumerate(names):
            ax = axes[i // cols, i % cols]
            x, y = terms[k]
            ax.plot(x, y, color=SERIES, linewidth=2)
            ax.axhline(0, color=REF, linewidth=0.8)
            style(ax, k, "分／步")
            ax.set_xlabel("")
            ax.annotate(f"{y[-1]:+.3f}", (x[-1], y[-1]), textcoords="offset points", xytext=(-4, 6),
                        ha="right", color=INK, fontsize=9)
        for j in range(n, rows * cols):
            axes[j // cols, j % cols].axis("off")
        fig.suptitle((a.title or Path(a.log).name) + "：每一項獎勵（每輪的每步平均）", x=0.01, ha="left",
                     fontsize=14, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        out2 = out.with_name(out.stem + "_terms" + out.suffix)
        fig.savefig(out2, dpi=130, facecolor=SURFACE)
        print(f"已存 {out2}（{n} 項）")


if __name__ == "__main__":
    main()
