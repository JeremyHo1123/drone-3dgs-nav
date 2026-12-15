"""
在獨立子行程裡跑 OrbitPolicy（2026-09-23）。飛行節點（ROS、安全邏輯）與 policy（torch、GPU）分開兩個行程。

為什麼：Jetson 上 policy 與 rclpy 在同一個 Python 行程時，每一步要從 Python 發出幾百個 GPU 運算，
和 ROS executor（每秒 30 張 640×360 影像、位姿、狀態）搶同一把 GIL：一步從 30 ms 變成 44～52 ms
（MultiThreadedExecutor 中位數 51.7 ms），跟不上 20 Hz（test/bench_policy_in_ros.py）。分開後各有各的 GIL；
而且 GPU 卡住或記憶體不足時，安全邏輯所在的行程不受影響（看門狗照樣能煞停）。

介面與 OrbitPolicy 相同（reset／observe／act／vlm_lag／vlm_error／close，屬性 task_name／device／vlm_async），
飛行節點不用改流程。差別：
    - image 傳相機原圖（H×W×3 uint8 RGB，640×360），子行程在 GPU 上做 prepare_camera_image
    - reset()／observe() 只記下輸入，act() 才把「輸入 → 指令」整步送到子行程算（一次來回）
    - act() 超過 timeout_s（reset 那一步含同步 CLIP：reset_timeout_s）沒回應、子行程死掉
      → 丟 PolicyWorkerError（飛行節點會煞停）
    - 子行程啟動時先用全黑影像自己跑幾步（CUDA 初始化、第一次 CLIP 在 Jetson 上要 0.7～0.8 s），
      之後才回報 ready
影像經 multiprocessing.shared_memory 傳（不 pickle 691 KB），其餘經 socketpair 上的
multiprocessing.connection.Connection。子行程用 subprocess 執行本檔（`python policy_worker.py --worker …`）：
不用 fork（ROS 執行緒與 CUDA 都不能 fork），也不用 multiprocessing 的 spawn（它會在子行程重新 import
飛行節點的主模組，連 rclpy 一起載入）。子行程不 import rclpy。
"""
import json
import math
import os
import socket
import subprocess
import sys
import time
from multiprocessing import shared_memory
from multiprocessing.connection import Connection

import numpy as np

_H, _W = 360, 640
_HERE = os.path.dirname(os.path.abspath(__file__))


class PolicyWorkerError(RuntimeError):
    pass


class _VlmStats:
    """讓飛行節點照舊讀 pol.vlm_async.last_ms／n_done。"""
    def __init__(self):
        self.last_ms = float("nan")
        self.n_done = 0


class PolicyWorker:
    def __init__(self, bundle_dir, instruction=0, T_hover=0.65, thrust_exponent=1.67,
                 load_timeout_s=120.0, timeout_s=0.5, reset_timeout_s=2.0):
        self.timeout_s = float(timeout_s)
        self.reset_timeout_s = max(float(reset_timeout_s), self.timeout_s)
        self._broken = None
        self._shm = shared_memory.SharedMemory(create=True, size=_H * _W * 3)
        self._img = np.ndarray((_H, _W, 3), dtype=np.uint8, buffer=self._shm.buf)
        kw = dict(bundle_dir=bundle_dir, instruction=int(instruction), T_hover=float(T_hover),
                  thrust_exponent=float(thrust_exponent))
        parent, child = socket.socketpair()
        self._proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--worker", str(child.fileno()),
             self._shm.name, json.dumps(kw)], pass_fds=(child.fileno(),))
        child.close()
        self._conn = Connection(parent.detach())
        if not self._conn.poll(load_timeout_s):
            self.close()
            raise PolicyWorkerError(f"policy worker did not start within {load_timeout_s:.0f} s")
        kind, info = self._recv()
        if kind != "ready":
            self.close()
            raise PolicyWorkerError(f"policy worker failed to start: {info}")
        self.task_name = info["task_name"]
        self.obs_frame = info.get("obs_frame", "?")      # 部署包的觀測格式（world = v1、heading = v2）
        self.device = f"worker:{info['device']}"
        self.warmup_ms = info.get("warm_ms", float("nan"))
        self.pid = self._proc.pid
        self.vlm_async = _VlmStats()
        self.progress = 0
        self._lag = 0
        self._vlm_error = None
        self._pending = None
        self.last_worker_ms = float("nan")

    # ── OrbitPolicy 介面 ──────────────────────────────────────────────
    def reset(self, state, image):
        self._pending = ("reset", state, image)
        self.progress = 0

    def observe(self, state, image):
        self._pending = ("observe", state, image)

    def act(self):
        if self._broken:
            raise PolicyWorkerError(self._broken)
        if self._pending is None:
            raise PolicyWorkerError("act() without reset()/observe()")
        kind, st, image = self._pending
        self._pending = None
        img = np.asarray(image)
        if img.shape != (_H, _W, 3) or img.dtype != np.uint8:
            raise PolicyWorkerError(f"image must be {_H}x{_W}x3 uint8, got {img.shape} {img.dtype}")
        self._img[...] = img
        self._send((kind, (float(st.z), tuple(float(v) for v in st.quat), tuple(float(v) for v in st.vel))))
        limit = self.reset_timeout_s if kind == "reset" else self.timeout_s
        if not self._conn.poll(limit):
            # 晚到的回覆會和下一步對不上：之後一律拒絕（飛行節點本來就會煞停、不再用 policy）
            self._broken = f"policy worker did not answer within {limit:.2f} s ({kind})"
            raise PolicyWorkerError(self._broken)
        k, out = self._recv()
        if k != "cmd":
            raise PolicyWorkerError(f"policy worker error: {out}")
        self.progress += 1
        self._lag = out["vlm_lag"]
        self._vlm_error = out["vlm_error"]
        self.vlm_async.last_ms = out["vlm_ms"]
        self.vlm_async.n_done = out["vlm_done"]
        self.last_worker_ms = out["step_ms"]
        return _Cmd(tuple(out["br"]), out["thrust"], out["frac"], tuple(out["raw"]))

    def vlm_lag(self):
        return self._lag

    def vlm_error(self):
        if self._proc.poll() is not None:
            return f"policy worker exited (code {self._proc.returncode})"
        return self._vlm_error

    def close(self):
        try:
            if self._proc.poll() is None:
                try:
                    self._conn.send(("quit", None))
                except Exception:
                    pass
                try:
                    self._proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._proc.terminate()
                    self._proc.wait(timeout=2.0)
        except Exception:
            pass
        try:
            self._img = None
            self._shm.close()
            self._shm.unlink()
        except Exception:
            pass

    # ── 內部 ─────────────────────────────────────────────────────────
    def _send(self, obj):
        try:
            self._conn.send(obj)
        except Exception as e:
            raise PolicyWorkerError(f"policy worker pipe broken: {e!r}")

    def _recv(self):
        try:
            return self._conn.recv()
        except Exception as e:
            raise PolicyWorkerError(f"policy worker pipe broken: {e!r}")


class _Cmd:
    """與 orbit_runtime.PX4Command 相同的欄位。"""
    __slots__ = ("body_rate_flu", "px4_thrust", "sim_thrust_frac", "raw_action", "type_mask")

    def __init__(self, br, thrust, frac, raw):
        self.body_rate_flu, self.px4_thrust, self.sim_thrust_frac, self.raw_action = br, thrust, frac, raw
        self.type_mask = 128


def _worker_main(conn, shm_name, here, kw):
    """子行程：載入 policy，照順序處理 reset／observe → act。不 import rclpy。"""
    try:
        sys.path.insert(0, here)
        import torch
        import orbit_runtime as R
        torch.backends.cuda.matmul.allow_tf32 = False     # 與 parity_check 相同：完整 FP32
        torch.backends.cudnn.allow_tf32 = False
        shm = shared_memory.SharedMemory(name=shm_name)
        try:    # Python 3.10：只是連上也會被 resource_tracker 登記，子行程結束時會誤刪（父行程負責刪）
            from multiprocessing import resource_tracker
            resource_tracker.unregister(shm._name, "shared_memory")
        except Exception:
            pass
        img = np.ndarray((_H, _W, 3), dtype=np.uint8, buffer=shm.buf)
        pol = R.OrbitPolicy(kw["bundle_dir"], instruction=kw["instruction"], T_hover=kw["T_hover"],
                            thrust_exponent=kw["thrust_exponent"], async_vlm=True)
        # 控制這一步放在高優先權 CUDA stream；背景 CLIP 在 AsyncVLM 自己的預設（低）優先權 stream。
        # 兩者同時要 GPU 時控制步先跑（數值不變，只影響排程）
        import contextlib
        hp = torch.cuda.Stream(priority=-1) if pol.device.type == "cuda" else None
        ctx = (lambda: torch.cuda.stream(hp)) if hp is not None else contextlib.nullcontext
        # 暖機：CUDA 初始化、第一次 CLIP（之後真正的 reset() 會清掉這裡的狀態與背景結果）
        t0 = time.perf_counter()
        st0 = R.SceneState(z=1.0, quat=(0.0, 0.0, 0.0, -1.0), vel=(0.0, 0.0, 0.0))
        with ctx():
            black = R.prepare_camera_image(np.zeros((_H, _W, 3), np.uint8), device=pol.device)
            pol.reset(st0, black)
            for _ in range(12):
                pol.act()
                pol.observe(st0, black)
            pol.act()
        warm_ms = (time.perf_counter() - t0) * 1e3
        conn.send(("ready", dict(task_name=pol.task_name, device=str(pol.device), warm_ms=warm_ms,
                                 obs_frame=pol.obs_frame)))
    except Exception as e:
        try:
            conn.send(("error", repr(e)))
        except Exception:
            pass
        return
    while True:
        try:
            kind, payload = conn.recv()
        except (EOFError, OSError):
            break
        if kind == "quit":
            break
        try:
            t0 = time.perf_counter()
            z, q, v = payload
            st = R.SceneState(z=z, quat=q, vel=v)
            with ctx():
                image = R.prepare_camera_image(np.array(img, copy=True), device=pol.device)
                if kind == "reset":
                    pol.reset(st, image)
                else:
                    pol.observe(st, image)
                c = pol.act()
            out = dict(br=list(c.body_rate_flu), thrust=float(c.px4_thrust), frac=float(c.sim_thrust_frac),
                       raw=list(c.raw_action), vlm_lag=int(pol.vlm_lag()), vlm_error=pol.vlm_error(),
                       vlm_ms=float(pol.vlm_async.last_ms) if pol.vlm_async else float("nan"),
                       vlm_done=int(pol.vlm_async.n_done) if pol.vlm_async else 0,
                       step_ms=(time.perf_counter() - t0) * 1e3)
            if not all(math.isfinite(x) for x in out["br"] + [out["thrust"]]):
                out["thrust"] = float("nan")
            conn.send(("cmd", out))
        except Exception as e:
            try:
                conn.send(("error", repr(e)))
            except Exception:
                break
    try:
        pol.close()
        shm.close()
    except Exception:
        pass


if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "--worker":
    _worker_main(Connection(int(sys.argv[2])), sys.argv[3], _HERE, json.loads(sys.argv[4]))
