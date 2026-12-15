#!/usr/bin/env python3
"""orbit_runtime.AsyncVLM（CLIP 背景執行緒）的測試（2026-09-23）。需要 torch、transformers 與 bundle/。

    python test/offline_test_async_vlm.py            # 桌機 droneenv 或 Jetson orbit_policy/env

1. 同一張影像：背景執行緒算出的 VLM 特徵與同步計算相同（≤ 1e-5）
2. reset() 之後，reset 前送出、之後才算完的結果不會被採用（epoch）
3. async 模式重播 reference 的影像與狀態：第 0 步（同步）與同步模式完全相同；之後 VLM 晚幾步，
   印出指令與同步模式的最大差（只供參考：訓練時是當步就用）
4. 耗時：一般步、背景 CLIP 每次
"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ORBIT = os.path.dirname(HERE)
sys.path.insert(0, ORBIT)
import orbit_runtime as R  # noqa: E402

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
    imgs, states = ep["images"], ep["states"]
    sync = R.OrbitPolicy(bundle, instruction=ep["task"], canon_quat=False)        # 與 parity_check 相同
    asy = R.OrbitPolicy(bundle, instruction=ep["task"], canon_quat=False, async_vlm=True)
    dev = sync.device
    print(f"device {dev}, {len(imgs)} reference steps")

    # 1. 同一張影像
    img = torch.as_tensor(imgs[5], device=dev, dtype=torch.float32)
    img224 = torch.nn.functional.adaptive_avg_pool2d(img.permute(2, 0, 1).unsqueeze(0), (224, 224))
    want = sync._vlm_feature(img224).cpu()
    asy.vlm_async.clear()
    asy.vlm_async.submit(img224, 7)
    r, t0 = None, time.time()
    while r is None and time.time() - t0 < 10:
        r = asy.vlm_async.poll()
        time.sleep(0.005)
    check("1 async feature == sync feature", r is not None and (r[0] - want).abs().max().item() <= 1e-5,
          "" if r is None else f"(max diff {(r[0] - want).abs().max().item():.2e}, step {r[1]})")

    # 2. reset 之後丟掉舊結果
    asy.vlm_async.submit(img224, 99)
    asy.reset(st(states[0]), imgs[0])
    time.sleep(0.5)
    stale = asy.vlm_async.poll()
    check("2 result submitted before reset() is dropped", stale is None, f"(got {stale if stale is None else stale[1]})")

    # 3. 重播
    def run(pol):
        out = []
        pol.reset(st(states[0]), imgs[0])
        for k in range(len(imgs)):
            if k > 0:
                pol.observe(st(states[k]), imgs[k])
                time.sleep(0.05 if pol.vlm_async is not None else 0.0)   # 讓背景執行緒有時間
            t0 = time.perf_counter()
            c = pol.act()
            out.append((c, (time.perf_counter() - t0) * 1e3, pol.vlm_lag()))
        return out
    a, b = run(sync), run(asy)
    d0 = max(abs(x - y) for x, y in zip(a[0][0].body_rate_flu + (a[0][0].px4_thrust,),
                                        b[0][0].body_rate_flu + (b[0][0].px4_thrust,)))
    check("3 step 0 (synchronous CLIP) identical", d0 <= 1e-6, f"(max diff {d0:.2e})")
    dmax = max(max(abs(x - y) for x, y in zip(p[0].body_rate_flu + (p[0].px4_thrust,),
                                             q[0].body_rate_flu + (q[0].px4_thrust,))) for p, q in zip(a, b))
    lags = [q[2] for q in b]
    print(f"  info: async vs sync command max diff over {len(a)} steps {dmax:.4f} "
          f"(VLM lag {min(lags)}-{max(lags)} steps; training uses lag 0-9 within the 10-step window)")
    check("3 VLM lag never above 12 steps", max(lags) <= 12, f"(max {max(lags)})")
    check("3 CLIP thread ran", asy.vlm_async.n_done >= len(imgs) // 10 - 1, f"({asy.vlm_async.n_done} runs)")
    body = sorted(q[1] for q in b[1:])
    print(f"  info: async step median {body[len(body) // 2]:.1f} ms, max {body[-1]:.1f} ms; "
          f"CLIP thread {asy.vlm_async.last_ms:.1f} ms/run")
    sync.close()
    asy.close()
    print("ALL PASS" if not fails else f"FAILED: {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
