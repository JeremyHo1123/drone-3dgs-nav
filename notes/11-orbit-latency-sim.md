# 繞箱子 policy 加真機延遲重新訓練（v3）（2026-10-19～20，pro_6000）

v2 繞箱子 policy 10/19 第一次實飛上下振盪。在訓練模擬器加入「指令延遲＋推力的馬達反應」，重現振盪，
從 v2 接著訓練 v3，診斷提早結束的原因，挑存檔、驗收、產生部署包 `bundle_v3`（**沒有部署到 Jetson**）。
所有訓練與評估都在 pro_6000 的 `~/drone` 做；交接檔 `~/drone/runs/orbit_latency/HANDOFF.md`。

**結論**：選用 v3 訓練第 150 輪的存檔（`policy_iter150_reward4235.914.pt`）。它解決了 10/19 的振盪（照 10/19 的條件重現，
0/16 架超過 0.8 m/s；v2 是 16/16 越擺越大），全範圍 512 架沒有提早結束，但**驗收沒有全部通過**：高度誤差約 10 cm（v2 4.1 cm），
延遲 100～130 ms 與推力減小反應 180 ms 的兩端 |vz| ≤ 0.3 的時間不到 95%（§8）。

## 1. 背景

| 項目 | 內容 |
|---|---|
| v2 | 2026-09-27 訓練（notes/10 §10.6）；模擬評估 16/16 在 35 s 內繞完一圈、高度 RMS 4.7 cm |
| 10/19 實飛 | Pixhawk 6X、PX4 v1.17.0；Jetson Orin Nano 經 MAVROS 送「角速度＋推力」（SET_ATTITUDE_TARGET） |
| 現象 | 兩次接手後 policy 只控制 1.31 s、0.85 s，就因上下速度超過 0.8 m/s 被機上安全檢查叫停；推力在 0.22～0.90 之間來回，週期約 0.86～0.9 s，一次比一次大 |
| 推論 | 模擬器裡指令同一步生效、推力 = 指令；真機多了約 55 ms 管線延遲與馬達反應。v2 的上下修正太猛（約「每差 1 m/s 修正 20 m/s²」），只在沒有延遲時穩定 |
| 真機量到的數字 | 飛控日誌 190、191（知識庫 `wiki/howto/orbit-policy-sim-latency.md`）：總延遲常見 55～60 ms（約 30～120）；推力加大反應 20～40 ms、減小 60～150 ms；推力 ∝ 油門^約 1.3（機上程式假設 1.67）；懸停油門 0.639～0.682 |

## 2. 延遲模型（`envs/assets/command_latency.py`，設定 `env_hyper.LATENCY_MODEL`，預設關閉）

- **指令延遲**：環境保留最近 `hist_len` 步「混合後的指令」（角速度 ω、推力比例 f）。每一筆帶自己的延遲（d ＋ 該步抽的抖動），
  物理的每一小步（環境傳入 200 Hz，一步 0.05 s 切 10 小步、每小步 5 ms）用「已經到達的最新一筆」。
  沒有抖動時等於 `j = clamp(ceil((d − t_in)/dt), 0, hist_len−1)`；例：d = 55 ms → t_in = 0 用兩步前的指令，t_in ≥ 5 ms 用上一步的。
- **推力的馬達反應**（每架一個油門狀態 y）：`u_cmd = 0.65·(f/0.2438)^(1/p_prog)`（限 0～1，和機上程式的換算相同）→
  一階反應（加大用 τ_up、減小用 τ_dn）→ `推力 = S·(y/u_hover)^p_real`。
  `thrust_ref: weight` 時 S = m·g（使用者 10/19 給的公式）；`thrust_ref: max_thrust` 時 S = max_thrust × 0.2438（10/20 使用者選的，v3 用；
  原本的「質量、max_thrust 各自隨機」照舊有作用）。回合開始時 y = 這架的懸停油門。
- **角速度**：只加延遲（模擬器本來就有角速度 PD 控制器與轉動慣量）。
- **觀測不變**：policy 看到的「這一步與上一步的指令」仍是混合後、還沒延遲的指令（機上程式放進觀測的也是這個）。
- 可以算梯度（全部 torch 運算、不原地改寫）；每段 BPTT 開始時 `detach_state()`；回合重設時重抽參數、重設指令紀錄與 y。

| 設定鍵 | v3 訓練用的值（每架每回合均勻隨機） | 說明 |
|---|---|---|
| `enabled` | True | 不寫或不是 True → 完全走原本的程式 |
| `delay`、`delay_ms`、`jitter_ms` | True、[30, 100]、[0, 30] | 基本延遲 d、每一筆再加的抖動 |
| `motor`、`tau_up_ms`、`tau_dn_ms` | True、[15, 50]、[50, 180] | 馬達反應 |
| `p_real`、`u_hover` | [1.1, 1.6]、[0.62, 0.69] | 真機推力對油門的次方、標稱機體的懸停油門 |
| `p_prog`、`t_hover_prog`、`f_hover_prog` | 1.3、0.65、0.2438 | 機上程式的換算（**v3 部署時機上的 thrust_exponent 要改成 1.3**） |
| `thrust_ref`、`hist_len`、`hold_start_s` | max_thrust、6、0 | 推力公式、保留幾步、開頭幾秒指令不生效 |

**檢查**：`tools/test_command_latency.py` 19/19 通過；`tools/check_v2_reference.py --mode closed --seed 0`：不寫設定、明寫關閉、延遲 0
都和改程式之前**逐步完全相同**（每一項差 0）；`--mode forced`（照 reference 強制狀態）PASS，送飛控指令最大差 8.9e-8。

## 3. 讀程式發現的上游問題（全部是無聲的）

| # | 問題 | 影響 | 處理 |
|---|---|---|---|
| 1 | `algorithms/gradnav_vla_moe.py` `load()` 的 `torch.load(path)`：存檔是整個網路物件，torch ≥ 2.6 預設 `weights_only=True` | `--checkpoint`、`--play` 一啟動就 UnpicklingError | 改 `weights_only=False` |
| 2 | optimizer 在 `load()` 之前建立，`load()` 換掉整個網路物件 | 從 checkpoint 接著訓練時**權重完全不會更新、不報錯**（實測共同參數 0/85） | 載入後用載入的網路重建 optimizer、重存 `init_policy.pt` |
| 3 | 存檔沒有 critic 的觀測正規化 `privilege_obs_rms` | 接著訓練時 critic 一開始拿到縮放不同的輸入 | 新設定 `critic_warmup_epochs`（預設 0）：前 N 輪只訓練 critic 與 VAE |
| 4 | 機體隨機化開啟時，重設的每一架起始推力指令都用**第 0 架**的懸停比例（`start_norm_thrust[0]`）；`control_base` 沒被用到 | 重機體一開始推力不足；懷疑和 v3 訓練的週期性不穩定有關（§7，未驗證） | 沒改（v2 訓練時也一樣） |
| 5 | `add_noise_to_vlm_feature` 沒人呼叫 | 繞箱子環境實際沒有 VLM 特徵雜訊 | 沒改 |
| 6 | 機頭座標系速度（觀測 14:17）沒加觀測雜訊 | 只有 z、vz、姿態、影像特徵、latent 有雜訊 | 沒改 |
| 7 | 訓練的動作低通濾波（`BatchLowPassFilter`）與環境的 VAE 歷史（`ObsHistBuffer`）在回合重設時不清 | 訓練時新回合開頭看到上一回合的資料；部署（`orbit_runtime.py` 的 reset）是全 0 開始 → 部署開頭第一步推力指令偏低（bundle_v3 reference 第 1 步 0.197，懸停 0.2438） | 沒改 |
| 8 | `utils/gs_local.py` `get_gs()` 在 `repos/grad_nav/` 寫暫存檔 `temp_config_resolved.yaml`、用完刪掉 | 同時啟動多個評估程式會 FileNotFoundError | 不要同時啟動；一個程式依序跑 |

## 4. 新增與修改的檔案（pro_6000 `~/drone`；改之前的版本在同目錄 `<檔名>.bak-LATENCY-<時間>`）

| 檔案 | 內容 | md5（10/20） | 備份 |
|---|---|---|---|
| `repos/grad_nav/envs/assets/command_latency.py` | 新：延遲模型（§2） | `2d6b2a58` | `-20261020-002920`（加 thrust_ref 前） |
| `repos/grad_nav/envs/assets/quadrotor_dynamics_advanced.py` | `update()` 加 `thrust_force=None` | `09859a80` | `-20261019-233447` |
| `repos/grad_nav/envs/drone_vla_long_task.py` | `step()` 有 `cmd_latency` 時走延遲模型 | `44916f17` | `-20261019-233447` |
| `repos/grad_nav/envs/drone_vla_orbit.py` | 讀 `LATENCY_MODEL`、`reset()` 重抽參數、`clear_grad()` 切斷 | `6b6ff590` | `-20261019-233447`、`-20261020-002920` |
| `repos/grad_nav/algorithms/gradnav_vla_moe.py` | §3 的 1～3 | `a4d94b08` | `-20261020-002920`、`-20261020-004141` |
| `repos/grad_nav/examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v3_latency.yaml` | 新：複製 v2，只加 `LATENCY_MODEL`、`name`、`max_epochs: 500`、`critic_warmup_epochs: 20` | `061ee6c4` | — |
| `tools/train_orbit.sh` | 可選環境變數 `ORBIT_LOGROOT`、`ORBIT_CKPT` | `175df90f` | `-20261020-002920` |
| `tools/test_command_latency.py` | 新：延遲模型單元測試 | `e0f8e06b` | `-20261020-002920` |
| `tools/check_v2_reference.py` | 新：用 reference.pt 確認程式和訓練 v2 時相同、改前改後逐步相同 | `433077b4` | — |
| `tools/orbit_latency_repro.py` | 新：重現 10/19（第 2 步） | `c0c83182` | `-20261020-002920` |
| `tools/orbit_v3_failure_diag.py` | 新：提早結束的診斷（§7） | `23702db4` | — |
| `tools/orbit_v3_failure_report.py` | 新：診斷的表格與圖 | `639b26e0` | — |
| `tools/orbit_v3_accept.py` | 新：驗收（§8） | `5c22ae22` | — |
| `deploy/orbit_policy/export_bundle.py` | `--reference-latency cfg\|off`（預設 cfg = 原本的行為）；設定有 `LATENCY_MODEL` 時 meta 加 `thrust_exponent`、`t_hover_prog`、`latency_model`、`reference_latency` | `a5c954f6` | `-20261020-132858` |

`repos/grad_nav` 在 main 有大量使用者未提交的修改：沒有 git checkout／reset／stash／commit。v1、v2 的 checkpoint、設定、紀錄都沒動。

## 5. 重現 10/19（第 2 步，不訓練；`tools/orbit_latency_repro.py`）

條件：v2、確定性輸出 → tanh → LPF 0.5、VAE 平均值、觀測無雜訊、標稱質量推力、FP32；16 架（順逆各 8），起點懸停、機頭對箱子、高度 1.00～1.10 m。
輸出 `~/drone/runs/orbit_latency/repro_20261019-235126/`。

| 組合 | \|vz\|>0.8 | 第一圈週期 | 備註 |
|---|---|---|---|
| A 延遲模型全關 | 0/16 | — | 衰減 |
| B 全開（d 55 ms、τ 30/100 ms、p_real 1.3、p_prog 1.67） | 16/16（最早 0.40 s） | 1.05～1.20 s | 飽和在 ±2 m/s |
| C 只開延遲 55 ms | 16/16（0.55 s） | 0.75～0.85 s | |
| D 只開馬達 | 16/16（1.45 s） | — | 長得慢 |
| E B＋開頭 0.49 s 不生效 | 16/16（0.70 s） | — | 前兩個極值 ≈ 11:50 實飛 |
| F B＋VLM 特徵晚 2 步 | 同 B | | VLM 延遲沒影響 |
| 實飛 | 被叫停 | 11:50 0.82 s、11:52 約 0.72 s | |

結論：有延遲就越擺越大、沒延遲就穩定 → 延遲是原因。全開的週期比實飛長 30～50%（只開延遲才吻合），懷疑馬達 τ_dn 高估等。

## 6. v3 訓練（第 3 步）

- 使用者 10/20 決定：從 v2 `final_policy.pt` 接著訓練 500 輪（cosine 學習率 1e-4 → 1e-5；optimizer 重新開始）、推力公式 `thrust_ref: max_thrust`、
  前 20 輪 critic 暖身、不加推力變化扣分；獎勵、場景、指令、起點分布不動。
- 啟動（10/20 00:47）：
  ```
  cd ~/drone && ORBIT_LOGROOT=examples/logs/DroneVLAOrbitEnv_v3_latency \
    ORBIT_CKPT=$HOME/drone/repos/grad_nav/examples/logs/DroneVLAOrbitEnv/gradnav_MoE/sunny_baseball_field/09-26-2026-17-05-22/final_policy.pt \
    ~/drone/tools/train_orbit.sh examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v3_latency.yaml
  ```
- 存檔：`repos/grad_nav/examples/logs/DroneVLAOrbitEnv_v3_latency/gradnav_MoE/sunny_baseball_field/10-20-2026-00-47-40/`（每 50 輪 `policy_iter*`、`best_policy.pt`、
  `final_policy.pt` sha256 `60c0840c…be95`）；紀錄 `.../DroneVLAOrbitEnv_v3_latency/train_20261020_004735.log`；wandb run `still-puddle-4`。05:38 結束，約 4 小時 50 分。
- 最後 10 輪平均：ep loss −5,475、回合長度 625、每步獎勵 9.05。結尾評估（帶探索雜訊）120/129 飛滿 700 步，8 個在 1.1～1.5 s 失敗、1 個 132 步。
- **訓練不穩定**：每 40～50 輪 critic value loss 暴衝、回合長度從約 600 掉到 170～400（第 121～146、163～189、211～233、263～291、334～361、432～450 輪）。
  v2 訓練時第 260 輪後穩定在 690 以上。圖：`~/drone/runs/orbit_latency/v3_failures/heavy/ckpt_trend.png`。

## 7. 提早結束的診斷（第 4 步之前；`tools/orbit_v3_failure_diag.py`）

做法：128 架 DroneVLAOrbitEnv、v3 的隨機範圍與起點打亂（= 訓練），每個種子先 `torch.manual_seed` 再全部重設 → 每種模式碰到完全相同的機體、延遲參數與起點；
每架只看第一個回合。對照組 `pd`：PX4 預設定高增益（`MPC_Z_P` 1、`MPC_Z_VEL_P_ACC` 4、`MPC_Z_VEL_I_ACC` 2）的簡單控制器，只知道標稱懸停推力，
經過同樣的指令混合、延遲、馬達反應；`pd_true` 另外知道真正的懸停推力。輸出 `~/drone/runs/orbit_latency/v3_failures/`。

全範圍（4 種子 × 128 架 × 10 s）：

| 模式 | 提早結束 | 說明 |
|---|---|---|
| v3 final，部署條件（確定性、VAE 平均、觀測無雜訊） | 18/512 | 全部掉到 0.3 m 以下，1.1～1.7 s |
| v3 final，確定性＋觀測雜訊 0.1 | 27/512 | |
| v3 final，= 訓練結尾評估（動作抽樣、VAE 抽樣、觀測雜訊） | 28/512 | 另有 3 架在 7～8 s |
| v2，部署條件 | 414/512 | 振盪後掉下或飛出 |
| pd、pd_true | 0/512、0/512 | 物理上救得回來 → 問題在 policy |

v3 final（部署條件）的失敗**只跟「懸停需要的推力比標稱多幾 %」有關**（延遲、τ 散在全範圍）：< +10% 0/423；+10～+15% 6/55；+15～+20% 6/24；+20～+26% 6/10。
機制：重機體時 policy 的推力指令只比「它以為的懸停」高一點，實際仍低於懸停，一直往下加速，0.8 s 後才煞、來不及。

重機體區（質量 3.15～3.35 kg、max_thrust 111～121；2 種子 × 128 架 × 4 s），訓練中途的存檔：

| 第幾輪 | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500（final） |
|---|---|---|---|---|---|---|---|---|---|---|
| 提早結束 | 64% | 12% | 2.0% | 4.7% | 3.1% | 3.9% | 48% | 3.9% | 34% | 19.5% |

失敗率跟著訓練的週期性下降跳動，final 剛好在差的時候。無延遲的原本模擬器：v2 0/256、v3 final 14/256。
→ 目前的證據**不支持「從頭訓練就會解決」**：主要問題是訓練過程不穩定（§3 的 4 是懷疑的原因之一，未驗證）。

## 8. 挑存檔與驗收（第 4 步；`tools/orbit_v3_accept.py`）

條件：部署條件；起點與機體照原本的評估（質量推力隨機、起點擾動、圓上隨機角度、順逆各 8 架）、700 步。設定（全部 `thrust_ref: max_thrust`、`p_prog` 1.3）：
`off`（原本的模擬器）、`fix1019`（d 55、τ 30/100、p_real 1.3、u_hover 0.65）、`mid`（d 65＋抖動 0～30、τ 32.5/115、p_real 1.35、u_hover 0.655）、
`d30`／`d100`、`tdn50`／`tdn180`、`p1.1`／`p1.6`（mid 只改一項）、壓力測試 `hard`（d 100＋抖動、τ 50/180、p_real 1.6）、`weak`（同 hard 但 p_real 1.1、u_hover 0.69）。
工具驗證：v2 用原評估條件（`--protocol orig`）跑出高度 4.7 cm、半徑 19.7 cm、一圈 24.9 s，和 notes/10 §10.6 相同。

候選存檔（全範圍篩選 4 種子 × 128 架 × 4 s；主要三設定 = off、fix1019、mid，種子 0）：

| 存檔 | 全範圍提早結束 | 主要三設定「每架 \|vz\|≤0.3 的時間 ≥ 95%」 |
|---|---|---|
| **第 150 輪** | **0/512** | **3/3** |
| 第 250、300、400 輪 | 3、3、1 | 1/3、2/3、1/3 |
| best_policy | 2 | 1/3 |
| final | 18 | 1/3 |

**第 150 輪**（`policy_iter150_reward4235.914.pt`，sha256 `f83b7f68e3529cb97722d4e5bb87b32d49b04862dab874061459954bb570406a`）對照通過標準：

| 標準 | 結果 |
|---|---|
| 16/16 在 35 s 內繞完 | 通過（所有指定設定、種子 0 與 1；一圈 23.5 s） |
| 每架 \|vz\| ≤ 0.3 m/s 的時間 ≥ 95% | off、fix1019、mid（種子 1 為 94.7%）、d30、tdn50、p1.1、p1.6 通過；**d100 82.6%、tdn180 93.4% 沒過** |
| 高度誤差和 v2 差不多（4.7 cm） | **沒過**：機體隨機時 RMS 約 10 cm（v2 同條件 4.1）；標稱機體整體飛低 5.5～7.1 cm（v2 4.0） |
| fix1019 不振盪 | 通過：照第 2 步方式（標稱機體、懸停起飛）0/16 超過 0.8 m/s、\|vz\|≤0.3 的時間 99%（v2：16/16、越擺越大） |

- d100、tdn180、hard 表現差的是輕、馬達強的機體（推力強＋延遲長 → 修正太猛，週期約 1.5 s 的擺動），和重機體往下掉相反。
- 機體隨機時開頭 1～2 s 有幾架下沉到 −0.8～−1.0 m/s（會碰到機上 0.8 m/s 的安全檢查）；標稱機體只到 −0.45 m/s。
- 部署條件下半徑 RMS 約 30～39 cm（v2 原評估條件 19.7 → 部署條件 38；VAE 平均 vs 抽樣的差別，沒查）。
- 輸出 `~/drone/runs/orbit_latency/`：`accept_main_20261020/`、`accept_main_s1_20261020/`、`accept_range_20261020/`、`accept_orig_v2_20261020/`、`repro_B13_20261020/`、`v3_failures/ckpt_full/`。
- 使用者 10/20 決定：用第 150 輪做 bundle_v3（部分通過，記錄限制）。

## 9. 部署包 `~/drone/runs/bundle_v3/`（pro_6000；**沒有部署到 Jetson**）

```
cd ~/drone && ~/anaconda3/envs/droneenv/bin/python deploy/orbit_policy/export_bundle.py \
  --ckpt $HOME/drone/repos/grad_nav/examples/logs/DroneVLAOrbitEnv_v3_latency/gradnav_MoE/sunny_baseball_field/10-20-2026-00-47-40/policy_iter150_reward4235.914.pt \
  --cfg examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v3_latency.yaml --out $HOME/drone/runs/bundle_v3 --reference-latency off
~/anaconda3/envs/droneenv/bin/python deploy/orbit_policy/parity_check.py --bundle $HOME/drone/runs/bundle_v3
```

- 內容：`weights.pt`（sha256 `469def4d…`）、`reference.pt`（`eb6a47cc…`，兩段 40 步、延遲模型關閉錄製）、`clip-vit-base-patch16/`；623 MB。
  紀錄 `~/drone/runs/bundle_v3.export.log`、`~/drone/runs/bundle_v3.parity.log`。原本的 `deploy/orbit_policy/bundle/` 沒動。
- meta：`thrust_exponent` 1.3、`t_hover_prog` 0.65、`latency_model`（v3 的訓練範圍）、`reference_latency` off、`obs_frame` heading、`hover_thrust_frac` 0.2438。
- parity_check（pro_6000）：**PASS**，送飛控指令最大差 9.4e-6、Actor 輸出 8.2e-5（門檻 1e-3）。
- **機上程式 `orbit_runtime.py` 不讀 meta 的 thrust_exponent**（建構參數，預設 1.67）：用 bundle_v3 前機上一定要改成 1.3。

## 10. 待辦（機上的事每一項先問使用者；Jetson 程式 10/19 21:48 改過 AUTOARM，不要用桌機或 pro_6000 的 `deploy/orbit_policy` 副本覆蓋）

- 機上：`thrust_exponent` 改 1.3；接手前先讓 PX4 切成角速度控制（10/19 晚 0.22～0.49 s）；高度改用 H-Flow（氣壓計拉偏最多 0.4 m）。
- 機上：接手時 VAE 歷史全 0 → 第一步推力偏低（§3 的 7）。可考慮用接手前的觀測填歷史，要先在模擬器驗證。
- 第二輪訓練（如果要）：加開關修正 §3 的 4（每架用自己的懸停值）與 7（回合重設時清 LPF 與歷史）、學習率調小，從第 150 輪接著練；
  高度偏低看起來是 policy 沒有「累積修正」（積分）的能力，可能要另外處理。推力變化扣分目前不需要（第 150 輪推力已經很平順，|Δf| 約 0.01；v2 0.10）。
