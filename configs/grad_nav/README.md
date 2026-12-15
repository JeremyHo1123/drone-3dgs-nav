# grad_nav simulator patch

`grad_nav_simulator_v4.patch` turns upstream [grad_nav](https://github.com/Qianzhong-Chen/grad_nav) into the simulator the [orbit policy](../../orbit_policy/README.md) was trained in: this project's drone, camera and scenes, the orbit-the-box task, and a model of the real drone's command latency.

- Base: upstream commit `95218ab` ("Merge pull request #11").
- Contains only the environment side (`envs/`, `utils/`). The training side (`algorithms/`, the training configs under `examples/cfg/`) is in `grad_nav_training_v4.patch`, applied after this one (see the Traditional Chinese section at the end of this file).
- Applying it to a clean `95218ab` gives exactly the files the v4 policy's acceptance runs used (only comments and messages were translated to English; checked token by token, and `run_in_sim.py` gives bit-identical episodes with both).

```bash
git clone https://github.com/Qianzhong-Chen/grad_nav.git repos/grad_nav
git -C repos/grad_nav checkout 95218ab
git -C repos/grad_nav apply --whitespace=nowarn ../../configs/grad_nav/grad_nav_simulator_v4.patch
```

The scene and the obstacle point cloud are not in the patch; [`orbit_policy/README.md`](../../orbit_policy/README.md), steps 2 and 3, sets them up.

## What it changes

| File | Change |
|---|---|
| `envs/drone_vla_orbit.py` (new) | The orbit-the-box task in `sunny_baseball_field`: start on the circle, orbit velocity field, reward, early termination, yaw-free observation (`ORBIT_OBS_FRAME: heading`), the episode start used on the drone (`ORBIT_START_MODE`). Its header lists every difference from upstream and why |
| `envs/assets/command_latency.py` (new) | Command delay (30–120 ms + jitter), first-order motor response with separate up/down time constants, and a throttle-to-thrust exponent, drawn per drone and episode. Enabled by `LATENCY_MODEL` in `env_hyper` |
| `envs/assets/height_integrator.py` (new) | Integral action on height, added to the thrust after the policy (`HEIGHT_INTEGRATOR`). The onboard code does the same |
| `utils/video_io.py` (new) | Replacement for `torchvision.io.write_video`, which torchvision 0.26 removed |
| `utils/gs_local.py` | Camera intrinsics of the Orbbec Gemini 2 (640×360) instead of the RealSense D435; this drone's camera mounting extrinsics; the two scenes in the `maps` dict |
| `envs/assets/quadrotor_dynamics_advanced.py` | Fixes a sign error in the quaternion-to-rotation-matrix formula (pure pitch was reversed); optional `thrust_force` input for the latency model |
| `envs/drone_vla_long_task.py` | This drone's airframe (mass, thrust, inertia, delays, safety radius — sources in the comments); the `scene04` route; latency model and height integrator hooks in `step()`; a fix for a hard-coded start point |
| `envs/drone_long_traj.py`, `drone_multi_gate.py`, `drone_ppo.py`, `drone_vla_multi_map.py` | Same airframe and video-writer changes; `scene04` in `drone_long_traj.py`; the same start-point fix in `drone_vla_multi_map.py` |
| `envs/__init__.py` | Registers `DroneVLAOrbitEnv` |

`orbit_policy/run_in_sim.py` builds the environment from the settings stored in the policy's `weights.pt` (`meta["env_hyper"]`), so no config file is needed to run the policy.

## License

grad_nav is under the NVIDIA Source Code License (non-commercial: research or evaluation only), and so is this patch as a derivative work. The full text is in [`orbit_policy/LICENSE-grad_nav.md`](../../orbit_policy/LICENSE-grad_nav.md).

---

## 訓練用的修改：`grad_nav_training_v4.patch`（繁體中文）

這份 patch 是訓練那一半的修改。patch 是一種文字檔，記錄「在原作者的程式裡改了哪些行」。它要套在上面的 `grad_nav_simulator_v4.patch` 之後：

```bash
git clone https://github.com/Qianzhong-Chen/grad_nav.git repos/grad_nav
git -C repos/grad_nav checkout 95218ab
git -C repos/grad_nav apply --whitespace=nowarn ../../configs/grad_nav/grad_nav_simulator_v4.patch
git -C repos/grad_nav apply --whitespace=nowarn ../../configs/grad_nav/grad_nav_training_v4.patch
```

| 檔案 | 改了什麼 |
|---|---|
| `algorithms/gradnav_vla_moe.py` | 訓練演算法：逐項記錄獎勵；修正用 `--checkpoint` 接著訓練時的三個原作者問題（`weights_only=False`、載入後重建 optimizer、`critic_warmup_epochs`）；高度積分器用的 `BatchLowPassFilter.restart_envs` |
| `examples/cfg/gradnav_vla_moe/drone_orbit_sunny.yaml` | 繞箱子任務第一版（v1）的訓練設定 |
| `examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml` | v2：加入前進獎勵等，從頭訓練 |
| `examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v3_latency.yaml` | v3：加入真機的指令延遲與馬達反應，接著 v2 訓練 |
| `examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v4_integrator.yaml` | v4：加入高度積分器、回合開頭和機上程式一致，接著 v3 第 150 輪訓練。實飛的是這一版的第 225 輪 |
| `examples/cfg/gradnav/drone_long_traj_scene04.yaml`、`examples/cfg/gradnav_vla_moe/drone_long_task_scene04.yaml` | scene04 場景的長距離任務（早期的試驗） |

- 這份 patch 是從 2026-10-30 在訓練主機上匯出的完整修改裡，原樣取出 `algorithms/`、`examples/` 兩部分，內容一個位元組都沒改，所以註解是中文。
- 2026-12-15 驗證：在乾淨的 `95218ab` 上依序套上兩份 patch，這 7 個檔和訓練時的檔案逐位元組相同。
- 授權和上面相同：NVIDIA Source Code License，只能非商業使用。
