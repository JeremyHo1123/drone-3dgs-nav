#!/usr/bin/env python3
"""analyze_run.py <run dir> [SDK log] — 分析 run_cam_test.sh 的一次結果（frames.csv＋相機 SDK 日誌）"""
import csv
import datetime
import re
import statistics
import sys


def hms(t):
    return datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S.%f")[:-3]


def main():
    run = sys.argv[1]
    rows = list(csv.DictReader(open(f"{run}/frames.csv")))
    arr = [float(r["arrival_epoch"]) for r in rows]
    stp = [float(r["stamp_epoch"]) for r in rows]
    if len(arr) < 2:
        print(f"{run}: only {len(arr)} images")
        return
    dur = arr[-1] - arr[0]
    gaps = [b - a for a, b in zip(arr, arr[1:])]
    lat = [(a - s) * 1000 for a, s in zip(arr, stp)]
    print(f"{run}")
    print(f"  images {len(arr)} over {dur:.1f} s -> {(len(arr) - 1) / dur:.2f} Hz  ({hms(arr[0])} .. {hms(arr[-1])})")
    print(f"  interval median {statistics.median(gaps) * 1000:.1f} ms, p99 {sorted(gaps)[int(0.99 * len(gaps))] * 1000:.1f} ms, "
          f"max {max(gaps) * 1000:.1f} ms")
    for th in (0.1, 0.2, 0.5, 1.0):
        print(f"  gaps > {th:.1f} s: {sum(g > th for g in gaps)}")
    print(f"  arrival - camera stamp: median {statistics.median(lat):.1f} ms, min {min(lat):.1f}, max {max(lat):.1f}")
    big = [(i, g) for i, g in enumerate(gaps) if g > 0.2]
    for i, g in big[:20]:
        print(f"    gap {g:.3f} s at {hms(arr[i])} -> {hms(arr[i + 1])}")
    # 每 30 秒的張數
    t0 = arr[0]
    bins = {}
    for t in arr:
        bins[int((t - t0) // 30)] = bins.get(int((t - t0) // 30), 0) + 1
    print("  images per 30 s: " + " ".join(str(bins.get(k, 0)) for k in range(max(bins) + 1)))
    if len(sys.argv) > 2:
        lo, hi = arr[0] - 10, arr[-1] + 40
        pat = re.compile(r"^\[(\d\d)/(\d\d) (\d\d:\d\d:\d\d\.\d+)\]\[(\w+)\]\[\d+\]\[([^\]]+)\] (.*)")
        year = datetime.datetime.fromtimestamp(arr[0]).year
        back, out, other = [], [], []
        for line in open(sys.argv[2], errors="replace"):
            m = pat.match(line)
            if not m:
                continue
            t = datetime.datetime.strptime(f"{year}/{m.group(1)}/{m.group(2)} {m.group(3)}", "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if not lo <= t <= hi:
                continue
            msg = m.group(6)
            fr = re.search(r"frameRate=([\d.]+)", msg)
            if "backend frame callback" in msg and fr:
                back.append(float(fr.group(1)))
            elif "Streaming..." in msg and fr:
                out.append(float(fr.group(1)))
            elif m.group(4) in ("warning", "error", "fatal") or "state changed" in msg or "Start backend" in msg:
                other.append(f"    {m.group(3)} {m.group(4)} {msg[:150]}")
        if back:
            print(f"  SDK USB-side rate: {len(back)} reports, min {min(back):.1f} max {max(back):.1f} fps")
        if out:
            print(f"  SDK output rate:   {len(out)} reports, min {min(out):.1f} max {max(out):.1f} fps")
        for o in other[:25]:
            print(o)


if __name__ == "__main__":
    main()
