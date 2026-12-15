# 繞箱子 policy 機載部署包（GRaD-Nav++，sunny_baseball_field）

Jetson 上的位置：`~/drone_ws_jeremy/orbit_policy/`（在 `src/` 外，colcon 不會掃到）。
來源：本專案 `deploy/orbit_policy/`（程式進 git，`bundle/` 與 `env/` 不進 git，可重新產生）。

> **目前部署的是 v2**（2026-09-29 部署；`bundle/`）。v2 是 2026-09-27 重新訓練的模型
> （`repos/grad_nav/examples/logs/DroneVLAOrbitEnv/gradnav_MoE/sunny_baseball_field/09-26-2026-17-05-22/final_policy.pt`，
> 設定 `drone_orbit_sunny_v2.yaml`）。模擬評估 16/16 在 35 s 內繞滿一圈（平均 24.9 s）、機頭平均偏 3.2°、高度誤差 4.7 cm；
> 但繞得比目標快約 20%（0.6 m/s）、圓平均偏內 14.5 cm（`notes/10-orbit-task-grad-nav.md` §10.6）。
> **真機還沒飛過**：2026-10-01 第一次試影子模式 5 次都沒接手，之後改成「飛手解鎖、撥 OFFBOARD，程式自己起飛並接手」
> 與「解鎖時重記起點」（見「半自動接手與解鎖時重記起點」）。依序做地面乾跑 → 拆槳測試自動起飛 → 影子模式實飛 → 拆槳測試旋轉指令 → 實飛
> （見最後「還沒做的事」與 `USAGE.md`）。
> 第一版模型（v1，繞不滿一圈、飛低）保留在 `bundle_v1/`，啟動時加 `bundle_dir:=bundle_v1` 可以換回。
>
> **v2 的觀測格式和 v1 不同**，不能只換 `bundle/`：`orbit_runtime.py` 依部署包 `weights.pt` 裡的 `meta["obs_frame"]`
> 組觀測（見「3. 真機狀態 → policy 的觀測」）。配錯不會報錯、只會飛錯（實測：v2 權重配 v1 觀測，送飛控的角速度差 0.59 rad/s）。

**第一次用、或要在現場操作：看 `USAGE.md`（使用說明，從筆電 VS Code 連線到飛完一圈的逐步流程）。**

## 內容

| 檔案 | 內容 |
|---|---|
| `orbit_runtime.py` | 機載推論：組觀測 → 跑模型 → 算出送給 PX4 的指令。每一步與訓練環境逐行對應。`async_vlm=True` 時 CLIP 在背景執行緒跑（飛行程式用） |
| `orbit_geometry.py` | 座標換算與繞圈角度累計（不依賴 torch）：ENU ↔ 場景、起點方位、箱子中心；v2 觀測用的 `tilt_quat()`、`heading_frame_vel()` |
| `policy_worker.py` | 讓 policy 在**獨立子行程**跑（飛行程式預設這樣用）：ROS 與 PyTorch 分開兩把 GIL，GPU 卡住也不影響安全邏輯 |
| `orbit_flight_node.py` | **飛行程式**（ROS 2 節點）：飛手解鎖、撥 OFFBOARD 後程式起飛並接手（2026-10-01 起）、影子／實飛兩種模式，安全機制繼承自 `~/drone_ws_jeremy` 的 takeoff_land_barometer。見下「飛行程式」 |
| `orbit_flight.launch.py` | 一次啟動 MAVROS、px4_sensor_reader、Gemini 2 彩色相機、飛行程式（不需要 colcon build） |
| `test/` | 離線測試：假 PX4 任務 28 + 2 個情境、座標換算、CLIP 背景執行緒、policy 子行程、耗時量測。見下「離線測試」 |
| `gradnav_models/` | 模型結構。4 個檔與 grad_nav 上游（95218ab）逐字相同；SqueezeNet 改寫成不需要 torchvision |
| `bundle/weights.pt` | 權重（純張量，任何 PyTorch 版本都能讀）、正規化參數、兩句指令的 CLIP 文字向量（預先算好）。`meta` 記錄觀測格式 `obs_frame`（v2 = `heading`；沒有這個鍵的舊部署包 = v1 `world`）、來源 checkpoint 與 sha256、訓練設定的 `env_hyper` |
| `bundle/clip-vit-base-patch16/` | CLIP 影像編碼器（只用影像部分；文字部分已預先算好，機上不跑） |
| `bundle/reference.pt` | 比對用標準答案：真正的訓練環境（**用訓練時的設定檔**，所以觀測格式也對）跑兩段 40 步（順、逆時針）的逐步紀錄 |
| `bundle_v1/` | 第一版模型的部署包（2026-09-23 部署，觀測格式 `world`），備份與對照用 |
| `USAGE.md` | **使用說明**：筆電 VS Code 連線、每次開終端機要做的事、自我檢查、地面乾跑、影子模式、實飛、中止、紀錄 |
| `parity_check.py` | 重播 reference，逐步比對部署程式算出的每一個數值，並量耗時 |
| `setup_jetson_env.sh` | 建立專用 conda 環境 `env/`（見下） |
| `export_bundle.py` | （桌機用）從訓練存檔產生 `bundle/`。`--cfg` 必填（訓練用的設定檔）；checkpoint 旁有訓練時存的 `cfg.yaml` 時會比對 `env_hyper`，不一致就停下 |

## 環境（為什麼要專用 conda 環境）

這台 Jetson 的**系統** CUDA 函式庫被 ARM 伺服器版（sbsa）蓋掉了：`/etc/apt/sources.list.d/cuda-ubuntu2204-sbsa.list`
這個套件庫從 2026-04-22 起，透過 apt 更新把 `libcublas-12-6`、`cuda-cudart-12-6`、`libcudnn9-cuda-12` 換成伺服器版
（和 JetPack 的 Jetson 版同名同版號，但不能用在 Jetson 的內建 GPU）。症狀：PyTorch 能把資料放上 GPU，
但矩陣乘法報 `CUBLAS_STATUS_ALLOC_FAILED`、卷積報 `unable to find an engine`。

`setup_jetson_env.sh` 不動系統，把 JetPack 官方的 Jetson 版函式庫放進 `env/lib/tegra-cuda/`，只有啟動本環境時才用；
同時設定 `PYTHONNOUSERSITE=1`，不讓 `~/.local` 的 pip 套件混進來（原本的 `jetson_ai`、`pytorch_env` 兩個 conda 環境
其實都會讀到 `~/.local` 的 PyTorch，沒有隔離）。

```bash
source ~/miniconda3/bin/activate ~/drone_ws_jeremy/orbit_policy/env
cd ~/drone_ws_jeremy/orbit_policy && python parity_check.py
```

## 模型輸出怎麼控制 PX4

### 1. policy 輸出 → 飛控指令（與訓練環境完全相同的處理）

policy 每 0.05 秒（20 Hz）輸出 4 個數，經 tanh 與低通濾波（α 0.5）後在 −1～1：`a = (a_roll, a_pitch, a_yaw, a_thrust)`。
再照模擬器 `envs/drone_vla_long_task.py` 的 `step()` 處理成指令（`k` = 這一步，`k−2` = 兩步前的指令）：

| 指令 | 算法 | 範圍 |
|---|---|---|
| 機體角速度 ω（FLU） | `0.70 × (a[0:3] × 0.5) + 0.30 × ω(k−2)`，再限制 ±0.5 | ±0.5 rad/s |
| 推力比例 f | `0.62 × (a_thrust + 1) / 4 + 0.38 × f(k−2)` | 0～0.5（最大推力 `max_thrust` 的比例） |

0.70／0.62 是模擬器用來「粗略模擬反應延遲」的混合係數。它會進 policy 的觀測，所以機上要照算；送給 PX4 的就是混合後的值
（與模擬器送給它的角速度控制器的值相同）。

### 2. 送出方式：MAVROS `/mavros/setpoint_raw/attitude`（`mavros_msgs/AttitudeTarget`）

| 欄位 | 值 | 依據 |
|---|---|---|
| `type_mask` | `128`（`IGNORE_ATTITUDE`：只用角速度＋推力） | PX4 Offboard 支援「Body rate + thrust」（知識庫 `raw/documents/PX4/flight_modes/offboard.md`，`SET_ATTITUDE_TARGET` 一節） |
| `body_rate` | ω，**機體 FLU（前、左、上）、rad/s，直接送** | 模擬器動力學用 FLU（機體 z 朝上、推力沿 +z）；MAVROS 2.14 會把 FLU 轉成 PX4 的 FRD（`setpoint_raw.cpp` `attitude_cb` → `transform_frame_baselink_aircraft`） |
| `thrust` | `T = T_hover × (f / f_hover)^(1/p)`，限制 0～1 | 見下 |
| 頻率 | 20 Hz，**切 Offboard 之前就要開始送** | PX4 要求串流先存在；中斷超過 `COM_OF_LOSS_T`（1.0 s）→ `COM_OBL_RC_ACT`（4 = Land） |

**推力換算**：模擬器裡推力與指令成正比（力 = f × max_thrust），懸停 `f_hover = m g / max_thrust = 0.2438`（標稱 3.15 kg、126.75 N）。
真機 `THR_MDL_FAC = 0`、`MC_BAT_SCALE_EN = 0`，推力約與油門的 p 次方成正比（懸停油門 `T_hover` 0.65，p ≈ 1.67，
見 `configs/drone/airframe.md`）。所以 `T = 0.65 × (f / 0.2438)^(1/1.67)`：f = 0.2438 → 0.65；f = 0.5（模擬的上限，推重比 2.05）→ 0.99。

### 3. 真機狀態 → policy 的觀測

觀測（73 維）= 高度 z、垂直速度 vz、姿態（4）、這一步與上一步的指令、速度（3）、視覺特徵 32、VAE latent 24。
姿態與速度的**表示方式由部署包決定**（`meta["obs_frame"]`，`orbit_runtime.py` 自己讀，呼叫端不能選）：

| 觀測 | 來源 | v2（`heading`，目前的 `bundle/`） | v1（`world`，`bundle_v1/`） |
|---|---|---|---|
| 高度 z | `/mavros/local_position/pose` 的 z | `z − 起飛前地上的 z + 0.313`（飛控停地時離地 0.313 m；模擬器的機體原點就是飛控） | 同左 |
| 姿態（obs[2:6]） | 同上的 orientation（機體 FLU → ENU） | `tilt_quat(q)`：去掉 yaw 的四元數 q_yaw(ψ)⁻¹ ⊗ q，統一成 **w ≥ 0**；ψ = 機頭（機體 x 軸）的水平方向 | 繞 z 轉 −ψ_off 換到場景座標，再統一成 **w ≤ 0**（`canonical_quat()`） |
| 速度（obs[14:17]） | `/mavros/local_position/velocity_local`（ENU） | `heading_frame_vel(v, q)`：轉到機頭座標系（前、左、上），只轉 yaw、不轉傾斜 | 繞 z 轉 −ψ_off |
| 影像 | Gemini 2 彩色 640×360（RGB） | `prepare_camera_image()`：面積平均縮成 256×144（訓練時是直接以 0.4 倍解析度渲染） | 同左 |

- **v2 不需要 ψ_off**：去掉 yaw 的四元數與機頭座標系速度，都和「世界座標朝哪個方向」無關。ENU 與場景座標只差一個繞 z 的旋轉，
  所以用哪一個算結果都一樣（`test/offline_test_geometry.py` 第 6 組檢查，差 < 1e-15）；q 與 −q 也得到同一個結果。
  與訓練環境 `envs/drone_vla_orbit.py` 的逐式比對：差 < 5e-7（2026-09-29，桌機）
- **v1 才需要 ψ_off（ENU 與場景座標的 yaw 差）**：場景座標由 ArUco tag 定義，和 PX4 的東北方向無關。把飛機放在繞圈起點、機頭對準箱子，
  呼叫 `yaw_offset_from_start(q_enu, start_deg)`；v1 的觀測含世界座標的姿態與速度，所以要對齊；v1 還會在場景方位 0°（箱子正東方）附近卡住
- **v1 的四元數統一成 w ≤ 0**：同一個姿態有 q 與 −q 兩種寫法。v1 訓練起點全部是 w ≤ 0；PX4 給的常是 w ≥ 0。
  v2 的 `tilt_quat()` 統一成 w ≥ 0（與 v2 訓練相同），**不能**再套 `canonical_quat()`

## 飛行程式（`orbit_flight_node.py`，2026-09-23）

policy 只學過「已經在圓上、接近懸停」之後怎麼繞（訓練起點：飛控高度 1.0 ± 0.3 m、位置 ±0.3 m、傾斜 ±7.5°、
速度 ±0.25 m/s），**沒學過起飛與降落**。所以起飛與降落不用 policy：2026-10-01 起飛手解鎖、撥 OFFBOARD，程式用位置 setpoint
起飛到 0.75 m 再接手（之前是飛手自己飛到高度帶內才撥）；繞完由程式煞停、降落。
**2026-10-19 起（AUTOARM，`auto_arm:=true` 預設）程式自己解鎖**：模式開關在 OFFBOARD 那一格就解鎖（沒有倒數、不看油門，
使用者選擇），整個程式只解鎖一次；見下方「程式自己解鎖」。`auto_arm:=false` = 10/01 的做法（程式從不解鎖、從不要求 OFFBOARD）。
結構照 `~/drone_ws_jeremy` 的 `vfh_flight_baro_manual_node`：
`OrbitFlightNode(ManualHandoffMixin, TakeoffLandBaroNode)`，**安全機制是繼承，不是複製**。

### 流程

| 階段 | 誰 | 做什麼 |
|---|---|---|
| PREFLIGHT | 程式（地上、未解鎖） | 載入 policy → FCU 連線 → 已解鎖就拒絕 → `COM_RC_OVERRIDE` 必須 2／3 → 位置 → GPS 關卡 → MAVROS 位姿 ≥ 10 Hz → 相機（640×360、內參與訓練相機差 ≤ 3%）→ 地面基準（氣壓計＋EKF）→ **記下起點**（位置、機頭方向）→ 用真實相機暖機 40 步（一般步中位數 > 45 ms 就拒絕：跟不上 20 Hz）→ kill switch 放開 |
| ARMING（`auto_arm`，預設） | 程式 | 送「停在原地」的位置 setpoint ≥ 4.5 s（同時收起點樣本）；模式開關在 OFFBOARD 那一格、kill 放開、在地上未解鎖 → 用解鎖前 2～4 s 重記起點與地面基準 → PX4 不在 OFFBOARD 就要求 → 解鎖（最多 3 次） |
| WAIT PILOT（`auto_arm:=false`） | 飛手 | 解鎖（**解鎖時程式用解鎖前 2～4 s 的位姿重記起點、箱子中心與地面基準**），5 s 內撥 OFFBOARD（在地上就可以）；或照舊 Position 起飛後在任何高度撥。機頭對準箱子，搖桿回中 |
| ASSIST | 程式 | 高度離 `assist_target_alt`（0.75 m）超過 0.10 m：在地上 → 一次給目標（PX4 起飛處理、限速 0.5 m/s）；在空中 → 目標以 0.3 m/s 移動。到達停穩 1 s 才往下（見「半自動接手」） |
| HANDOFF | 程式 | 凍結在目標高度，連續 2 s 檢查都過才接手（見下表）。沒過就原地懸停並印出原因；`auto_arm`：撥 POSITION 程式結束；`auto_arm:=false`：撥回 POSITION 可重來 |
| HOVER | 程式 | 位置 setpoint 懸停 `hover_time`（2 s） |
| SHADOW（預設） | 程式 | 繼續懸停 `shadow_time_s`（15 s），policy 用真實觀測以 20 Hz 算指令，**只記錄、不送飛控** |
| ORBIT（`policy_mode:=active`） | policy | 角速度＋推力 20 Hz 送 `/mavros/setpoint_raw/attitude`，直到繞滿 360°（機頭累計轉角）、卡住（10 s 內 < 15°）、反方向 30°、逾時 90 s |
| END HOVER | 程式 | 煞停：改送目前位置的位置 setpoint（PX4 位置控制立刻接手、拉平），懸停 `end_hover_s`（5 s） |
| LANDING | 程式 → PX4 | 以 0.3 m/s 降到 0.25 m，交給 AUTO.LAND，等自動上鎖 |

### 起點與方向（現場要做的事）

場景座標由**拍攝時地上的 ArUco tag** 定義，和 PX4 的東北方向無關。

- **起點：離箱子中心 2.5 m（量到飛控中心），機頭對準箱子。** 程式在地上記下機頭方向與位置（PREFLIGHT 一次、解鎖時再一次，以解鎖時為準），**把機頭正前方 2.5 m 當成箱子中心**；
  半徑安全範圍（離圓周 > 1.2 m 就降落）和紀錄裡的半徑都用這個中心。機頭偏 10°，中心就橫向偏約 0.43 m
- v2：policy 觀測與世界方向無關，**圓上任何方位都可以出發**（訓練起點在圓上均勻分布；評估的 16 台從 56°～320° 出發都繞滿一圈）。
  `start_bearing_deg`（預設 **277.6** = 從箱子中心朝拍攝時 tag 所在位置的方向）只影響紀錄裡的 ψ_off。建議固定從 277.6° 出發，方便重現
- v1：必須從 `start_bearing_deg` 的方位出發（ψ_off = ψg − (θ + 180°) 決定觀測），而且在場景方位 0°（箱子正東）附近會卡住
- 機頭有沒有真的對準箱子，程式無法驗證；接手時會檢查「機頭和地上記下的方向差 ≤ 15°」。接手時畫面也要對著箱子（訓練起點的姿態擾動只有約 ±7.5°）
- 方向：`instruction:=0` 順時針（預設）、`instruction:=1` 逆時針。v2 在模擬中約 25 s 繞一圈（0.6 m/s）

### 接手條件（全部連續 2 s 成立）

| 條件 | 預設 | 來源 |
|---|---|---|
| 已解鎖、FCU 連線、kill switch 放開 | | manual_handoff.py |
| 離地面基準 0.55～0.95 m（影子與實飛相同） | `handoff_min_alt`／`handoff_max_alt`（預設 -1 = 自動） | 訓練起點 0.39～0.99 m；只有實飛模式的參數檢查不允許超出。2026-10-01 14:02 SHADOWBAND 曾把影子改成 0.90～1.35 m，同日 ASSIST 改回 |
| \|vz\| ≤ 0.3 m/s、水平速度 ≤ 0.5 m/s、離切換點 ≤ 0.5 m | | manual_handoff.py |
| 機頭與起點記下的方向差 ≤ 15° | `handoff_max_yaw_err_deg` | 本檔 |
| 離起點 ≤ 0.8 m（水平；起點 = 解鎖時重記的） | `handoff_max_offset_m`、`start_anchor` | 本檔 |
| 解鎖時沒發現飛機被轉動（≤ 10°）或搬動（≤ 3 m） | `anchor_max_dyaw_deg`、`anchor_max_shift_m` | 本檔 |
| 程式調高度沒有失敗（起飛失敗、30 s 沒到） | `assist_liftoff_s`、`assist_timeout_s` | 本檔 |
| 傾斜 ≤ 10°；MAVROS 位姿、速度、相機影像都在更新 | `handoff_max_tilt_deg` | 本檔 |

### 安全機制

| 發生什麼 | 程式的反應 | 誰飛 |
|---|---|---|
| 飛手撥 **POSITION**、撥 **Land**、或動搖桿（`COM_RC_OVERRIDE` 3） | **立刻停止所有 setpoint（位置與姿態兩種）**、不改模式、程式結束（`auto_arm` 時起飛、爬升、接手檢查期間也一樣） | 飛手／PX4 |
| `auto_arm`：解鎖後、接手前飛機被上鎖（起飛失敗 PX4 自己上鎖、飛手降落上鎖） | 停止 setpoint、結束；**不會再解鎖** | — |
| **kill switch**（等待期間也有效） | 停止 setpoint、要求 AUTO.LAND、持續要求上鎖、結束 | — |
| 非本程式要求的上鎖、FCU 連線中斷 | 停止 setpoint、結束 | PX4 failsafe |
| 超出範圍：高度 0.35～1.6 m 外、離圓周 > 1.2 m、傾斜 > 25°、水平 > 1.5 m/s、\|vz\| > 0.8 m/s、MAVROS 位姿 > 0.5 s 沒更新、氣壓計斷線 | **先送位置 setpoint 0.1 s**（PX4 從角速度控制回到位置控制、拉平），再要求 AUTO.LAND、結束 | PX4 Land |
| policy 本身出問題：相機 > 0.5 s 沒影像、連續 3 步各算超過 150 ms、指令 NaN、CLIP 執行緒出錯、policy 子行程 0.5 s 沒回應或死掉 | 煞停成位置 setpoint → 懸停 5 s → 正常降落 | 程式 |
| policy 指令 > 0.3 s 沒更新（例如 GPU 卡住） | 位置 setpoint 計時器（50 Hz）自己煞停，不等主迴圈 | 程式 |
| 程式本身錯誤（例外） | 任務中：同「超出範圍」；否則停止 | PX4 Land |

為什麼要先送位置 setpoint：停止串流後，PX4 在 `COM_OF_LOSS_T`（1.0 s）內會一直用**最後一筆** setpoint。
角速度模式的最後一筆是「以某角速度轉＋某推力」，1 秒可以轉掉十幾度；位置模式的最後一筆是「停在這裡」。
ORBIT 期間位置 setpoint 計時器暫停（兩種混著送，PX4 會在位置控制與角速度控制之間來回切）。

**飛手接手的延遲**：PX4 自己在撥桿的瞬間就換模式（不經過程式），程式要等 MAVROS 的 `/mavros/state`（跟著
心跳約 1 Hz）才知道，最多約 1 s 後才停止串流。這段時間 PX4 不在 OFFBOARD，串流不會被使用。

### 高度從哪裡來（沒有另外的「ekf_fusion」）

`~/drone_ws` 與 `~/drone_ws_jeremy` 都沒有叫 ekf_fusion 的程式；避障程式（`vfh_avoidance_barometer`）用的是
`takeoff_land_barometer/baro_altitude.py`（用氣壓計修正送出的**位置 setpoint 的 z**）。現況：

- PX4 從 2026-09-14 深夜起 `EKF2_HGT_REF 0` + `EKF2_GPS_CTRL 5`：**EKF 高度本身就是氣壓計高度**（融合在 PX4 裡）
- 所以兩個工作區的氣壓計修正增益都是 0（`~/drone_ws_jeremy` 讀參數自動選 0；夥伴的 `~/drone_ws` 2026-09-15 起預設 0），接手時再強制為 0
- ORBIT 期間送的是角速度＋推力，**沒有位置 setpoint 可以修正**；高度迴路是 policy 自己閉的，它的高度觀測 = MAVROS local z − 地面基準 + 0.313
- 本程式仍沿用它的地面基準（氣壓計暖機、穩定檢查）與氣壓計斷線中止

**風險**：policy 飛在離地約 0.5～0.7 m（起落架）。氣壓計在這個高度受螺旋槳下洗與地面效應影響（本機實測：起飛後讀高 1.5～2.9 m、
持續 10～25 s，見知識庫 `wiki/howto/gps-height-drift-diagnosis.md` 案例 4），這個誤差會直接進 PX4 的高度估計與 policy 的觀測。
影子模式的紀錄可以先看 EKF 高度在 0.7 m 懸停時晃多少；長期解法是下視測距儀（知識庫 `wiki/howto/downward-rangefinder-setup.md`）。

### 啟動

```bash
conda deactivate                      # ros2 用系統 Python；飛行節點自己用 env/ 的 Python
source /opt/ros/humble/setup.bash && source ~/drone_ws_jeremy/install/setup.bash
export ROS_LOCALHOST_ONLY=0           # 2026-10-06 起：隔離改由下一行的設定檔負責（見下），不要再設 1
export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/drone_ws_jeremy/orbit_policy/fastdds_localhost_shm_10mb.xml
ros2 daemon stop; ros2 node list      # 啟動前應該沒有輸出
ros2 launch ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py                      # 影子模式（預設）
ros2 launch ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py policy_mode:=active  # policy 真的飛
ros2 launch ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py bundle_dir:=bundle_v1  # 換回第一版模型
```

- 載入 policy 後，終端機會印出 `bundle …/bundle (observation format heading: v2)`；飛行紀錄的 `.json` 也記下 `obs_frame`

- 啟動檔會先**砍掉正在跑的 MAVROS、px4_sensor_reader 與各飛行節點**（`/dev/ttyACM0` 一次只能一個程式）
- 飛行節點 14 s 後啟動（等 MAVROS 與相機）；相機只開彩色 640×360 @ 30 fps
- **只跟 Jetson 本機互通**（2026-09-29 起；10-06 起改由 `fastdds_localhost_shm_10mb.xml` 做）：Jetson 走共用 Wi-Fi，
  同網段的桌機也會跑 ROS 2（PX4 SITL＋MAVROS，domain 0）。不隔開的話，兩邊的 `/mavros/…` 會互相看到，飛行節點可能收到模擬的位姿、
  別台的指令也可能送進真的飛控。飛行需要的節點全在 Jetson 上（飛控走 USB、QGC 走數傳），隔開不影響飛行。
  9/29～10/05 用 `ROS_LOCALHOST_ONLY=1`；10-06 改成設定檔的 UDP 白名單 `127.0.0.1`（和 Humble 的 rmw_fastrtps 在
  `ROS_LOCALHOST_ONLY=1` 時的做法相同），原因見下一節。2026-09-29 實測：**一邊設、一邊不設收到 0 筆**，所以另開終端機看資料時也要用同一組設定
- 2026-09-29 的合成測試（640×360 rgb8、30 Hz、訂閱端 BEST_EFFORT depth 10）收到的張數在 49～99% 之間浮動、偶有 0.3～1 s 的空檔，
  當時沒查出原因；10-06 查到是共享記憶體區塊太小（下一節）

### 相機影像中斷的原因與修正（2026-10-06，DDS10MB）

**原因**：Fast DDS（Humble 的 ROS 2 中介軟體）同機傳輸用共享記憶體，每個程式（participant）一塊，預設 `segment_size` 512 KB，
比一張 640×360 rgb8 影像（691,200 bytes）還小，只能切片輪流用。policy 在 GPU 上載入、暖機、推論時，相機驅動送出影像會停 0.5～2.4 s，
所有訂閱者同時漏掉同一批影像（相機 SDK 在 USB 端與輸出端都維持 30 fps，USB 沒斷線）→ 飛行節點 `camera image stale` 煞停或拒飛。
2026-10-01、10-02 試飛的「相機斷線」就是這個。

**修正**：`fastdds_localhost_shm_10mb.xml`（SHM `segment_size` 10 MB＋UDPv4 白名單 `127.0.0.1`、`useBuiltinTransports` false），
`orbit_flight.launch.py` 對它啟動的所有程式設 `FASTRTPS_DEFAULT_PROFILES_FILE` 與 `ROS_LOCALHOST_ONLY=0`；找不到設定檔就拒絕啟動。
`ROS_LOCALHOST_ONLY=1` 不能和設定檔並用：Humble 會另外加一組預設傳輸，每個程式同時有 512 KB 與 10 MB 兩塊（實測）。

**實驗**（2026-10-06，實驗室，原本的 USB 線、無人機電池供電、拆槳；真的 `OrbitFlightNode`＋真 v2 policy（GPU）＋假 PX4＋真 Gemini 2，
影子模式；另一個獨立訂閱程式同時記錄每張影像的到達時間；相機 SDK 日誌 `log_level:=info`）：

| 實驗 | 只改這一項 | 結果 |
|---|---|---|
| 只開相機（剛接上 10 min；驅動 segfault 後重開 3 次各 5 min） | — | 沒有超過 0.5 s 的空檔；但訂閱端只收到 28–29 Hz（SDK 30 fps） |
| B（預設） | — | 2 次任務都出事：影子 8 s 煞停 `camera image stale (0.52 s)`；暖機 `warm-up: camera image stale (0.53 s)`（和 10-02 試飛同一則訊息） |
| B＋`jetson_clocks` | CPU／GPU／EMC 時脈固定最高 | 還是出事，空檔到 2.37 s（policy 一步 36 → 21 ms）。已還原 |
| C | SHM 10 MB（`ROS_LOCALHOST_ONLY=0`，不限介面） | 2 次任務各跑滿 300 s／6000 步，0 次空檔（最大間隔 0.07 s），兩個訂閱端都 30.0 Hz |
| D（對照） | `ROS_LOCALHOST_ONLY=0`、SHM 預設 512 KB | 影子 80 s 煞停 `camera image stale (0.53 s)`；影子中只收到 22–25 Hz |
| E | `ROS_LOCALHOST_ONLY=1`＋設定檔 | 每個程式同時有 512 KB 與 10 MB 兩塊 → 不採用 |
| F（採用） | 本設定檔（UDP 只走 127.0.0.1＋SHM 10 MB） | 只有 10 MB 區塊；桌機（同網段、同 domain）看不到 Jetson 的主題（不隔開時看得到 `/camera/…`）；2 次任務各跑滿 300 s／6000 步，0 次空檔（飛行節點收 10,365／10,387 張）；獨立訂閱端 735 s 收 21,932 張（29.8 Hz），0 次空檔 |

排除的原因：相機或 USB 線（出事時 SDK 端 30 fps、USB 斷線 0 次）、USB 2.0 頻寬（彩色走 MJPEG 壓縮）、驅動 segfault 後重開、
CPU 降頻（`jetson_clocks` 無效）、記憶體不足（無 OOM）、驅動用 GPU（只連 `libjpeg`）。
**還沒驗證**：真的 MAVROS＋本設定（實驗室用假 PX4；試飛紀錄顯示影像停住時 MAVROS 位姿仍正常更新）；
試飛時一停 22～74 s、實驗室只停 0.5～2.4 s 的差別。`fm_deploy` 的深度影像（1280×800 Y16 2,048,000 bytes、轉換後 1,228,800 bytes）
也比 512 KB 大，偶發的 `depth lag` 可能是同一個原因（未測）。
- 在 tmux 裡跑（Wi-Fi 斷線不影響），步驟見 `USAGE.md` 第 5.2 節
- 記憶體：VS Code 遠端可以開著，但要在這個資料夾停用 Pylance 與 Claude Code 擴充套件，並用飛行時的狀態做一次地面乾跑，
  確認暖機通過；最省記憶體是純 SSH（`USAGE.md` 第 1.5、4.2 節；數字見「驗證結果」）
- 其他參數與 takeoff_land_barometer 同名同義（`max_pos_error`、`descent_speed`、`land_handoff_alt` …），`ros2 launch … --show-args` 列出全部

### 行程架構：policy 在子行程（`policy_worker.py`）

Jetson 上實測（2026-09-23，`test/bench_policy_in_ros.py`，另一個行程送 30 Hz 640×360 影像與位姿）：
policy 和 rclpy 在**同一個** Python 行程時，每一步要從 Python 發出幾百個 GPU 運算，和 ROS executor 搶同一把 GIL：

| 做法 | 一步（中位數） | 最慢 10% |
|---|---|---|
| 不開 ROS | 30.3 ms | 51.6 ms |
| 同一行程、MultiThreadedExecutor（原本的寫法） | 51.7 ms | 72.8 ms |
| 同一行程、SingleThreadedExecutor | 44.1 ms | 68.7 ms |
| 同一行程、縮短 GIL 切換間隔 | 沒有改善 | |
| **policy 在子行程**（飛行節點＋假 PX4 另一行程，暖機 100 步） | **34.4 ms** | |

所以飛行節點把 policy 放到子行程（`policy_subprocess:=true`，預設）：節點只傳「觀測＋相機原圖」（原圖經共享記憶體），
子行程回傳指令，來回多約 0.5 ms。子行程啟動時先用全黑影像自己暖機（第一次 CLIP 在 Jetson 要 0.7～0.9 s）；
之後每步超過 0.5 s（reset 那步 2 s）沒回應、或子行程死掉 → 節點煞停、降落。控制這一步放在高優先權 CUDA stream，
背景 CLIP 在低優先權（最慢 10% 從 54.8 降到約 50 ms；Orin Nano 的 GPU 小，已在跑的運算不能插隊，效果有限）。

仍然有的限制：約 10% 的步（和背景 CLIP 同時用 GPU 的那幾步）超過 50 ms，最慢約 85 ms，那幾步的指令會晚送。
要再快可以試 TensorRT、CUDA Graph 或 FP16（都要重新做逐步比對）。

### 紀錄

`logs/orbit_<時間>_<模式>.csv`（每步一列：ENU 位姿、場景狀態、指令、耗時、CLIP 延遲、感測器延遲）、
`.json`（部署包、觀測格式 `obs_frame`、起點、yaw 差、箱子中心、參數；2026-10-01 起另有 `preflight_xy`／`preflight_ground_z`、`anchor`、`assist`，
解鎖時與調完高度時重寫）、`_images.npz`（每 10 步一張相機畫面，320×180）。
CSV 的 `s_q*`、`s_v*` 是場景座標的狀態；v2 policy 實際的輸入是由它們再算出的 `tilt_quat()` 與 `heading_frame_vel()`。

### 半自動接手與解鎖時重記起點（2026-10-01 ASSIST／ANCHOR）

2026-10-01 第一次影子模式試飛，5 次啟動都沒接手（知識庫 `wiki/howto/gps-height-drift-diagnosis.md` 案例 6）：
飛手很難只靠遙控器停在 0.4 m 寬的接手高度帶裡；另外飛機停在地上時 GPS（EKF 跟著）30～60 s 就飄 0.6～1.4 m，
PREFLIGHT 記的起點到解鎖時已經差 0.46～0.97 m，切 OFFBOARD 時「離起點 ≤ 0.8 m」一直不過（離解鎖點只有 0.06～0.44 m）。
使用者選擇：程式自己把高度調好再接手、起點改在解鎖時記、影子模式也在 0.75 m。

**ANCHOR（`start_anchor:=arming`，預設）**：WAIT PILOT 開始後，未解鎖時每一圈記位姿與 EKF z。偵測到解鎖（`/mavros/state` 跟著心跳約 1 Hz，
可能晚 1 s；解鎖後螺旋槳怠速會擾動氣壓計），取 **[偵測時刻 − 4 s, − 2 s]** 的平均：
- 靜止（位置晃動 ≤ 0.3 m、機頭 ≤ 3°、傾斜 ≤ 15°）→ 起點、機頭方向、箱子中心、ψ_off 改用這次的；
  **地面基準也重記**（`BaroAltitudeEstimator.set_ground()`，差 ≤ 2 m 才換）：飛機在地上，這時的 EKF z 就是離地 0。
  否則解鎖前氣壓計漂得多時，程式會以為飛機已經在空中（離線測試 `anchor_baro`：地上讀 0.6 m，舊做法只往上 0.15 m 就當作到了 0.75 m）
- 機頭和 PREFLIGHT 差 > `anchor_max_dyaw_deg`（10°）或位置差 > `anchor_max_shift_m`（3 m）→ 飛機被轉動／搬動：**不起飛、拒絕接手**，要重新啟動
- 樣本不夠（看到 WAIT PILOT 不到約 3 s 就解鎖）或沒靜止 → 沿用之前的起點與地面基準

**ASSIST（`assist_handoff:=true`，預設）**：在 `_ho_wait_for_pilot()` 的 HOLD 裡（本檔自己的版本；共用的 `manual_handoff.py` 沒改，避障程式也在用）。
PX4 在 OFFBOARD、已解鎖、沒有 ANCHOR 問題、飛機夠慢（水平 ≤ `handoff_max_speed`、上下 ≤ 0.5 m/s；還在動就讓 PX4 在凍結點煞停）、
高度離 `assist_target_alt`（-1 = 接手帶中間 0.75 m）超過 `assist_tol`（0.10 m）時開始：

| 情況 | 做法 |
|---|---|
| 在地上（高度 < `assist_ground_alt` 0.20 m） | 一次給目標高度（同舊 `takeoff_land`：PX4 的起飛處理 `MPC_TKO_RAMP_T` 1.5 s、`MPC_Z_VEL_MAX_UP` 0.5 m/s） |
| 在空中 | 目標以 `assist_speed`（0.3 m/s）移動到 0.75 m |
| 到達 | 誤差 ≤ 0.10 m、\|vz\| ≤ 0.15 m/s 維持 `assist_settle_s`（1 s）→ 凍結點改成目標高度 → 原本的 2 s 接手檢查 |
| 起飛指令後 `assist_liftoff_s`（8 s）還低於 0.25 m | 起飛失敗（沒裝槳、電量不足）：目標改回地面，PX4 會因 `COM_DISARM_PRFLT`（10 s）自己上鎖；這次 OFFBOARD 不接手 |
| `assist_timeout_s`（30 s）還沒到 | 停在原地、不接手、印出原因 |
| 傾斜 > 20°、水平 > 1.0 m/s、\|vz\| > 0.8 m/s、高度 > max(帶上限, 開始高度) + 0.3 m、位姿 0.5 s 沒更新、氣壓計斷線 | `_sanity_abort`：停止串流、AUTO.LAND、程式結束 |
| 飛手撥 POSITION／Land 或動搖桿 | 跟原本的 HOLD 一樣：PX4 已交給飛手，程式回到 FOLLOW（送目前位姿，PX4 不用），**不會結束**，可以再撥 OFFBOARD |
| kill switch | 照舊（kill 處理、AUTO.LAND、上鎖） |

高度上限用 max(帶上限, 開始高度)：飛手在帶上方撥 OFFBOARD 是正常的（2026-10-01 實飛曾在 2.0 m 撥），程式往下移；
第一版只用帶上限 + 0.3 m，離線測試 `assist_high`（1.5 m 撥）一撥就 AUTO.LAND，已修正。
（上表「飛手撥 POSITION／Land 或動搖桿 → 回到 FOLLOW」只適用 `auto_arm:=false`；`auto_arm` 時程式結束，見下一節。）

### 程式自己解鎖（2026-10-19 AUTOARM，`auto_arm:=true` 預設）

使用者要求：影子與實飛模式都由程式解鎖、起飛；飛手只把模式開關放在 OFFBOARD、油門放中間，緊急時撥 POSITION 接手、
飛機停在當下懸停。起飛做法參考 夥伴的 `~/drone_ws/src/fm_deploy/fm_deploy/fm_inference_real_node.py`
（送 setpoint → 開關在 OFFBOARD → kill 放開 → 解鎖 → OFFBOARD → 起飛），但**順序改成先 OFFBOARD 再解鎖**（理由見下）。
使用者的選擇：開關在 OFFBOARD 就解鎖、沒有倒數、不看油門；接手前撥 POSITION 也是程式結束（不再交回程式）。

| 步驟 | 程式做什麼（`_auto_arm()`、`_aa_try_arm()`） |
|---|---|
| PREFLIGHT 加一項 | `_aa_check_rc_config()`：從 PX4 讀 `RC_MAP_FLTMODE`、`RC_MAP_THROTTLE`、`RC5_*`、`RC3_*`、`MAN_DEADZONE`、`COM_FLTMODE1`～`6`。`RC_MAP_FLTMODE` 要等於 `rc_mode_channel`（5）；開關的 OFFBOARD 位置 `rc_offboard_pwm`（1499）照 PX4 算法要落在 Offboard 那一格；要有一格是 Position。對不上就拒飛。印出每一格的 PWM 範圍與油門中點 |
| 等待 | 送「停在原地」（目前位姿）的位置 setpoint，同時收起點樣本；每 3 s 印開關、油門、kill 狀態與還差什麼；`auto_arm_timeout_s`（600 s）後結束、不解鎖 |
| 條件 | 開關在 OFFBOARD（`rc_offboard_pwm` ± `rc_offboard_tol` 而且 PX4 那一格是 Offboard）、遙控器資料 ≤ 1 s、kill 放開、FCU 連線、位姿新鮮、離地面基準 ≤ `assist_ground_alt`（0.2 m）、傾斜 ≤ 15°、setpoint 已送 ≥ 4.5 s；`auto_arm_require_throttle_mid:=true` 時油門也要在中間 |
| 解鎖 | `_anchor_on_arming()` 用解鎖前 2～4 s 重記起點與地面基準（被轉動／搬動 → 不解鎖、結束）→ PX4 不在 OFFBOARD 就 `set_mode OFFBOARD`（5 s 內沒切 → 結束）→ `arming` 最多 3 次（PX4 接受後等 `/px4/state` 顯示已解鎖最多 5 s）→ 接著 `_ho_wait_for_pilot()` 的 ASSIST 起飛 |
| 只解鎖一次 | 解鎖後、接手前：上鎖 → 結束（`DISARMED`）；PX4 離開 OFFBOARD → 程式設 `_rc_override`、立刻停止 setpoint、結束（`TAKEOVER`）；解鎖前被別人解鎖 → 結束 |
| 飛行中 | 1 Hz 檢查油門：不在 PX4 中間區就每 5 s 提醒一次（切 POSITION 會升或降） |

PX4 v1.17.0 原始碼查證（2026-10-19）：

- **程式解鎖不看油門**：`Commander.cpp` 549–636 行 `arm()`：目前模式是手動類才檢查油門（Position／Altitude：油門 > 0.2 拒絕；
  增穩類：油門不在最低拒絕）；OFFBOARD 等非手動模式只拒絕「遙控器」來的解鎖（`switch to manual mode first`），MAVLink 指令可以。
  所以**先 OFFBOARD 再解鎖**：PX4 停在增穩類模式時，油門在中間會被拒絕；夥伴的飛手解鎖時油門在最低，所以他的順序沒問題
- **開關一直在 OFFBOARD，PX4 不會自己切**：`ManualControl.cpp` 166–306 行，模式開關只在位置改變時送切換（另外遙控器剛連上、
  未解鎖時讀一次）
- **未解鎖時一律接受切換**：`UserModeIntention.cpp` 54–55 行；而且未解鎖時失效保護不動作（`failsafe/framework.cpp` 452–455 行），
  所以開關撥到 OFFBOARD 時 PX4 顯示的就是 OFFBOARD，還沒有 setpoint 也一樣。以前離線測試與使用說明寫的「串流前撥 OFFBOARD 會被拒」是錯的
  （舊情境的假 PX4 `pilot(mode=)` 仍是舊假設，舊流程不受影響；新的 `pilot(switch=)` 照實際規則）
- **解鎖後動搖桿 = 接手**：`ManualControl.cpp` 116–122 行，搖桿值的變化率（0.1 s 低通）超過 `COM_RC_STICK_OV` × 0.01 = 每秒 0.3
  （行程 −1～+1，等於每秒 15% 行程）就算在動；`Commander.cpp` 2936–2969 行，**已解鎖**、非手動模式、`COM_RC_OVERRIDE` 有 OFFBOARD 位元（這台 3）
  → 切 POSCTL（`Pilot took over using sticks`）。未解鎖時不檢查
- **油門中點**：`rc_update.cpp` 170–187 行，油門 `RC3_TRIM` 等於 `RC3_MIN` 時改用 (MIN+MAX)/2 = (920+1787)//2 = **1353 µs**；
  446 行 {MIN, TRIM, MAX} → {−1, 0, +1} 分段線性。Position 模式上升速度 = −expo_deadzone(油門, 0.6, `MAN_DEADZONE`)
  （`FlightTaskManualAltitude.cpp` 89–96 行、`lib/sticks/Sticks.hpp` 70 行），`MAN_DEADZONE` 0.1 → **1310～1396 µs 不升不降**；
  Position 模式在地上要油門 > 0.3（65%）才起飛（`_checkTakeoff()` 296–300 行）
- **模式開關第幾格**：`rc_update.cpp` 564–587 行。這台 RC5 1000／1500／2000：≤ 1106 µs 第 1 格 Land、1457～1631 µs 第 4 格 Offboard、
  ≥ 1807 µs 第 6 格 Position，其他格沒設定。OFFBOARD 位置 1499 µs 離下緣只有 42 µs
- **程式停止送指令**：`COM_OBL_RC_ACT` 4 = Land（`commander_params.c`），1 s（`COM_OF_LOSS_T`）後降落

## 離線測試（2026-09-23）

| 檔案 | 內容 | 怎麼跑 |
|---|---|---|
| `test/offline_run_orbit_mission.py` | 假 PX4（`offline_fake_px4_orbit.py`，含角速度＋推力模型；2026-10-01 加上 `COM_DISARM_PRFLT`、估計值漂移 `drift_v`、`no_lift`）＋腳本化飛手＋**真正的** `OrbitFlightNode`，policy 換成手寫控制器（`offline_stub_policy.py`，可以故意卡住、飄走、NaN…）。`real_*` 情境用真正的 policy | 系統 Python + ROS：`./offline_run_all_orbit.sh`（2026-10-01 起 42 個）；`real_shadow`／`real_active` 用 env 的 Python。`DOMAIN_BASE` + 情境數不可超過 232（DDS 埠號上限） |
| `test/offline_test_geometry.py` | 座標換算、起點、箱子中心、繞圈累計 | 任何 Python 3 |
| `test/offline_test_async_vlm.py` | CLIP 背景執行緒與同步計算相同、reset 丟掉舊結果、耗時 | env（torch） |
| `test/offline_test_policy_worker.py` | 子行程與同一行程前 10 步指令完全相同、來回耗時、子行程死掉會回報 | env（torch） |
| `test/offline_fake_px4_server.py`、`test/bench_policy_in_ros.py` | 假 PX4 單獨一個行程；量 policy 在 ROS 行程裡的耗時（上表） | 系統 Python／env |

每個任務都檢查：程式沒要求解鎖、沒要求 OFFBOARD、PX4 在串流前拒絕 OFFBOARD、位置與姿態 setpoint 沒有交錯
（依節點送出的時間戳，不是收到的順序）；再依情境檢查（例：撥 POSITION → 0.5 s 內所有 setpoint 停止、程式沒改模式、飛手仍在飛）。

**結果（2026-09-23，最後一版程式）**

| 測試 | 桌機（Jazzy、RTX 5070 Ti） | Jetson（Humble、Orin Nano Super） |
|---|---|---|
| 假 PX4 任務 28 個情境 | 28/28 | 28/28 |
| `real_shadow`（真 policy，影子模式 15 s） | — | 通過：300 步，每步中位數 36.4 ms、最慢 88.6 ms |
| `real_active`（真 policy，假相機只有漸層圖） | — | 通過：policy 一開始就降油門往下掉，垂直速度 −1.04 m/s → 先位置 setpoint 再 AUTO.LAND，安全落地 |
| 座標換算、CLIP 背景執行緒、policy 子行程、`parity_check.py` | 全過 | 全過（逐步比對 1.92e-6，與改動前相同） |

測試過程中找到並修正的問題：
- **切進 ORBIT 的瞬間可能多送一筆舊的位置 setpoint**：計時器「檢查 → 送出」之間沒上鎖，任務執行緒剛好在中間送出第一筆
  AttitudeTarget。改成兩者在同一把鎖內（PX4 最多會在位置控制多待 50 ms，不危險，但不對）
- **policy 與 ROS 同一行程太慢**（一步 44～62 ms，暖機檢查拒飛）→ 改成子行程（見「行程架構」）
- 計時器煞停時若完全沒有可用位姿：原本會在計時器裡等 set_mode 服務（同一個 callback group 會卡住 8 s），
  而且停止 ORBIT 後會送出舊的位置 setpoint（接手點）。改成停止所有串流、交給任務執行緒要求 AUTO.LAND
- 子行程第一步（CUDA 初始化＋第一次 CLIP，Jetson 0.7～0.9 s）超過 0.5 s 時限 → 子行程啟動時先自己暖機，reset 那步時限 2 s

**v2 部署包（2026-09-29，Jetson，改過的 `orbit_runtime.py`／`orbit_geometry.py`／`orbit_flight_node.py`）**

| 測試 | 結果 |
|---|---|
| 假 PX4 任務 28 個情境 | 28/28 |
| `real_shadow`（真 v2 policy） | 通過：接手 → 影子 15 s、300 步 → 降落上鎖；每步中位數 35.8 ms、最慢 90.1 ms |
| `real_active`（真 v2 policy，假相機只有漸層圖） | 通過：policy 送 5 筆指令後下降 −0.82 m/s（上限 ±0.8）→ 先位置 setpoint 再 AUTO.LAND，安全落地。假相機不是訓練場景，policy 的輸出沒有意義；這個情境驗證的是安全機制 |
| 座標換算（新增 v2 觀測 6 項）、CLIP 背景執行緒、policy 子行程 | 全過；子行程來回中位數 32.6 ms、90% 在 47.7 ms 內 |
| 記憶體（VS Code 遠端連著、Pylance／Claude Code 已安裝但沒在分析） | 真 policy 任務時最多用 2.9 GB、最少剩 4.4 GB（不含 MAVROS 與相機驅動） |

**還沒在真的硬體上測**：真的 MAVROS（位姿頻率、`/mavros/state` 的延遲）、Gemini 2 彩色 640×360 @ 30 fps 的實際格式與內參、
真實畫面上 policy 的輸出。下一步的地面乾跑就是為了這些。（2026-10-01 實飛已確認：位姿 30 Hz、相機 24～29 Hz、內參 `fx` 344.7、暖機中位數 34 ms）

**ASSIST／ANCHOR（2026-10-01，桌機 Jazzy）**：假 PX4 任務 **42/42**（原本 28 + 接手條件 2 + 新 13；SHADOWBAND 的 `handoff_high`／`handoff_low`／`handoff_act_high`
換成 `assist_high`／`assist_low`／`assist_act_high`）。新情境：地上起飛（影子、實飛）、空中往下／往上調、爬升中撥 POSITION、爬升中 kill、起飛失敗（沒升力）、
`assist_handoff:=false` 舊做法、解鎖前估計值漂 1 m（新做法通過、`start_anchor:=preflight` 舊做法重現「離起點 0.98 m」拒絕）、解鎖前被轉 20°、
解鎖後 10 s 沒撥（PX4 自己上鎖後重來）、解鎖前氣壓計漂 0.6 m（接手時真實高度 0.75 m）。同時跑 4 個時，少數對時間很敏感的檢查
（位姿 0.5 s 沒更新、OFFBOARD 串流 1 s 中斷）偶爾因電腦忙而失敗，單獨重跑都通過；修改前的版本同時跑 8 個時也有同樣現象。

## 驗證結果

**桌機**（RTX 5070 Ti，torch 2.11，兩邊都用完整 FP32）：與訓練環境逐步比對，送飛控指令最大差 2.7e-6、
Actor 輸出 1.4e-5、觀測 2.7e-6 → PASS。每一步 2.0 ms，含 CLIP 的步 7.1 ms。

（訓練與評估時 `utils/gs_local.py` 開了 TF32，數值差約 1e-3；機上用完整 FP32。1e-3 遠小於訓練時加的觀測雜訊 ±0.05。）

**Jetson**（Orin Nano Super，本環境 torch 2.5.0 nv24.08、transformers 4.46.3，完整 FP32，2026-09-23）：
送飛控指令最大差 1.9e-6、Actor 輸出 1.4e-5、CLIP 影像向量 3.3e-6 → **PASS**。

| 項目 | 結果 | 說明 |
|---|---|---|
| 一般步耗時 | 17.1 ms（中位數） | 控制週期 50 ms，夠 |
| 含 CLIP 的步（每 10 步一次） | **81.5 ms** | **超過 50 ms**：每 0.5 秒有一次指令晚約 30 ms。論文真機也有（CLIP 那步 > 120 ms）。寫 ROS 節點時改成 CLIP 在背景執行緒跑、用最新結果 |
| 記憶體峰值 | 4.4 / 7.6 GB | 最大連續可用區塊只剩 2 MB（碎片化） |
| 第一次執行 | **失敗**：CLIP 搬上 GPU 時配置失敗（`NvMapMemAlloc error 12`，接著 PyTorch 的 `NVML ... INTERNAL ASSERT`，Jetson 沒有 NVML 的已知副作用） | 當時 Jetson 上開著 VS Code 遠端＋Claude Code（約 2 GB）。第二次就成功。**飛行前關掉遠端連線**；節點要加重試 |

**v2 部署包（2026-09-29）**：桌機（RTX 5070 Ti）送飛控指令最大差 2.7e-6、Actor 2.2e-5、觀測 2.7e-6 → PASS；
Jetson 送飛控指令 4.4e-6、Actor 4.1e-5、觀測 4.4e-6 → **PASS**，一般步 18.2 ms、含 CLIP 的步 84.4 ms，
VS Code 遠端連著時記憶體最多用 2.75 GB（剩 4.6 GB）。v1 部署包（`bundle_v1/`）用改過的 runtime 重跑仍 PASS。
反向檢查：把 v2 權重故意配 v1 的觀測格式，觀測差 1.8、送飛控的角速度差 0.59 rad/s，比對抓得出來。
上面其餘數字是 v1 部署包（2026-09-23）的。

**ROS 2 與本環境**：不用 `conda deactivate`。啟動本環境後 `source /opt/ros/humble/setup.bash`，同一個程式裡
PyTorch GPU 與 rclpy、`mavros_msgs/AttitudeTarget` 收發都正常（2026-09-23，`ROS_DOMAIN_ID=87`、只限本機測試）。
「跑 ROS 前 conda deactivate」這條規則是因為 conda **base** 是 Python 3.13，而 ROS Humble 是 3.10；本環境是 3.10。

## 還沒做的事（依序，都需要使用者同意）

1. ~~ROS 2 節點~~：2026-09-23 完成 `orbit_flight_node.py`（見「飛行程式」），離線測試通過。接下來依序：
   1. ~~地面乾跑~~：2026-10-01 實飛時相當於做過（位姿、相機、內參、暖機都通過）
   2. **拆槳測試程式自己解鎖、起飛**（2026-10-19 AUTOARM，真機還沒跑過）：油門中間、開關撥 OFFBOARD，確認程式解鎖、起飛指令送出、
      8 s 起飛失敗、PX4 自己上鎖、程式結束不再解鎖；解鎖後撥 POSITION／推油門 → 程式結束（USAGE.md 第 8 節第 2 步）
   3. **影子模式實飛**：先手飛離地再撥（程式調高度），再試地上撥；看 policy 在真實畫面上算出的指令是否合理、0.75 m 懸停時高度晃多少
2. **拆槳測試**：確認 `body_rate` 正負號（例如送 +yaw rate，QGC 看機頭往左轉＝逆時針）與推力換算
3. **推力換算驗證**：`T_hover` 隨電壓在 0.639–0.682 之間；`MC_BAT_SCALE_EN = 0` 沒有電壓補償
4. **延遲模型**：0.70／0.62 是假設值，需要一次辨識飛行
5. ~~重新訓練（避障漏洞、四元數表示）~~：2026-09-27 v2 訓練完成，2026-09-29 部署（`bundle/`，觀測格式 heading），
   runtime／geometry 一起更新；v1 留在 `bundle_v1/`
