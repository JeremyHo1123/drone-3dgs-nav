#!/usr/bin/env python3
"""policy_worker.PolicyWorker（policy 在子行程）的測試（2026-09-23）。需要 torch、transformers 與 bundle/。

    python test/offline_test_policy_worker.py        # 桌機 droneenv 或 Jetson orbit_policy/env

1. 同樣的 640×360 相機影像與狀態：子行程與同一行程的 OrbitPolicy（async_vlm）前 10 步指令完全相同
   （第 10 步才第一次送影像給背景 CLIP，之後結果取決於執行緒時序，不比）
2. 20 Hz 跑 100 步：來回耗時（含傳影像）與子行程內的計算耗時
3. 子行程被砍掉：act() 丟 PolicyWorkerError、vlm_error() 回報結束
"""
import os
import signal
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ORBIT = os.path.dirname(HERE)
sys.path.insert(0, ORBIT)
import orbit_runtime as R                                   # noqa: E402
from policy_worker import PolicyWorker, PolicyWorkerError   # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


def st(s):
    return R.SceneState(z=s["z"], quat=tuple(s["quat"]), vel=tuple(s["vel"]))


def main():
    bundle = os.path.join(ORBIT, "bundle")
    ref = torch.load(os.path.join(bundle, "reference.pt"), map_location="cpu", weights_only=True)
    ep = ref["episodes"][0]
    # 參考影像（144×256 float）放大成 640×360 uint8，當作「相機原圖」
    raw = [np.ascontiguousarray((torch.nn.functional.interpolate(
        im.permute(2, 0, 1).unsqueeze(0).float(), size=(360, 640), mode="bilinear", align_corners=False)
        [0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().numpy()) for im in ep["images"]]
    states = [st(s) for s in ep["states"]]

    t0 = time.time()
    w = PolicyWorker(bundle, instruction=ep["task"])
    print(f"worker pid {w.pid}, {w.device}, started in {time.time() - t0:.1f} s (self warm-up {w.warmup_ms:.0f} ms): {w.task_name!r}")
    local = R.OrbitPolicy(bundle, instruction=ep["task"], async_vlm=True)

    def cmds(pol, n, prep):
        out = []
        for k in range(n):
            img = R.prepare_camera_image(raw[k], device=local.device) if prep else raw[k]
            (pol.reset if k == 0 else pol.observe)(states[k], img)
            c = pol.act()
            out.append(tuple(c.body_rate_flu) + (c.px4_thrust,))
        return out
    a, b = cmds(local, 10, True), cmds(w, 10, False)
    d = max(abs(x - y) for p, q in zip(a, b) for x, y in zip(p, q))
    check("1 first 10 steps identical to the in-process policy", d <= 1e-6, f"(max diff {d:.2e})")

    rt, inner = [], []
    for k in range(100):
        t_tick = time.monotonic()
        i = k % len(raw)
        t1 = time.perf_counter()
        (w.reset if k == 0 else w.observe)(states[i], raw[i])
        c = w.act()
        rt.append((time.perf_counter() - t1) * 1e3)
        inner.append(w.last_worker_ms)
        if not np.isfinite(c.px4_thrust):
            check("2 finite command", False, f"step {k}")
            break
        time.sleep(max(0.0, 0.05 - (time.monotonic() - t_tick)))
    r, n = sorted(rt[1:]), sorted(inner[1:])
    print(f"  info: round trip median {r[len(r) // 2]:.1f} ms, p90 {r[int(0.9 * len(r))]:.1f}, max {r[-1]:.1f}; "
          f"inside the worker median {n[len(n) // 2]:.1f} ms; CLIP {w.vlm_async.last_ms:.0f} ms/run, "
          f"{w.vlm_async.n_done} runs, lag {w.vlm_lag()}")
    check("2 CLIP thread ran in the worker", w.vlm_async.n_done >= 8, f"({w.vlm_async.n_done})")
    check("2 no CLIP error", w.vlm_error() is None, f"({w.vlm_error()})")

    os.kill(w.pid, signal.SIGKILL)
    time.sleep(0.5)
    try:
        w.observe(states[0], raw[0])
        w.act()
        check("3 act() after the worker died raises", False)
    except PolicyWorkerError as e:
        check("3 act() after the worker died raises", True, f"({e})")
    check("3 vlm_error() reports the exit", "exited" in (w.vlm_error() or ""), f"({w.vlm_error()})")
    w.close()
    local.close()
    print("ALL PASS" if not fails else f"FAILED: {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
