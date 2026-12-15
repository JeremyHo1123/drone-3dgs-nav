# 繞箱子 policy v4：分析 v3 為什麼只部分通過、加高度積分器重新訓練（2026-10-29，pro_6000）

v3 第 150 輪（it150，notes/11）驗收只部分通過：高度誤差約 10 cm（標準 ≈ v2 的 4.7 cm），延遲 100 ms 與推力減小反應 180 ms
兩端的「上下速度 |vz| ≤ 0.3 m/s 的時間 ≥ 95%」沒過。這份紀錄：逐架分析原因 → 不訓練的探路實驗 → v4 的設計與訓練。

**結論（分析）**：高度誤差幾乎全是固定偏差，來自 policy 沒有積分作用（不會「慢慢補回來」）；長延遲沒過的是輕、推力強的機體在擺，
加上開頭的暫態。只在 it150 外面加高度積分器（不訓練），高度誤差就從 10 cm 降到 3–4 cm，但積分器會讓長延遲更容易擺
→ 要重新訓練，讓 policy 在有積分器、長延遲的條件下學會更穩。

## 1. 為什麼只部分通過（逐架分析，資料：notes/11 §8 的驗收輸出，本機 `runs/orbit_latency_from_pro6000/accept/`）

### 1.1 高度誤差：固定偏差，跟機體輕重成正比

「懸停差」= 這架懸停需要的推力比標稱多幾 %（m·g / max_thrust 對 0.2438）。

| | it150 | v2 |
|---|---|---|
| 機體每重 1%，整趟高度偏多少 | **−1.1 cm**（相關係數 −0.88） | −0.18 cm |
| 標稱機體（懸停差 0）偏多少 | −5.5～−7.0 cm | −3.8 cm |
| 偏差以外的擺動（每架 √(RMS² − 偏差²)） | 2.3 cm（off）～3.9 cm（d100） | 1.5 cm |
| 偏差會不會隨時間變小 | 不會：2–5 s、5–15 s、15–35 s 平均高度幾乎一樣；重機體（+10%）整趟低 20–23 cm | 不會（但只有 −6 cm） |

- policy 沒有積分作用：懸停推力和它「以為的懸停」差多少，就固定偏多少，偏差 = 推力差 ÷ 上下修正的力道。
- v3 的上下修正力道約 v2 的 1/6：從斜率換算，v2 約「每低 1 m 加速 54 m/s²」（自然週期約 0.85 s，正是 10/19 實飛振盪的週期），
  it150 約 9 m/s²（週期約 2 s）。在延遲下要穩就得把力道降下來；沒有積分作用時，力道降多少、固定偏差就放大多少。
  這是只有 P（比例）修正、沒有 I（積分）修正的控制器在延遲下的固有取捨，不是訓練沒做好。
- 獎勵幾乎不在乎固定偏差：高度項 −1.5 × 誤差²、速度追蹤項的垂直部分約 −2 × 誤差²；10 cm 每步只扣約 0.035，
  整回合約 25 分（回合總分約 6000，不到 0.5%）。
- 標稱機體也飛低 5.5–7 cm 的原因沒有查證；可能和訓練時的探索雜訊經過「推力加大快、減小慢」的馬達模型有關
  （有雜訊時平均推力偏高，policy 學會少給一點；部署時沒有雜訊就飛低）。積分器不管原因都會消掉它。

### 1.2 d100、tdn180 的 |vz|：輕機體擺動＋開頭暫態

| 設定 | 沒過的架 | 1 秒後還是沒過？ | 3 秒後 |vz|>0.3 |
|---|---|---|---|
| d100（延遲 100–130 ms） | 第 0、1、2、6 架（懸停差 −5%～−12%，輕、推力強） | 是 | 第 2、6 架 4.0、4.1 s（週期 1.5–1.7 s 的持續擺動） |
| tdn180 | 第 0、6、12 架（輕） | 否（1 秒後都 ≥ 95.4%） | 0–0.25 s（主要是開頭 3 秒的暫態） |

- 重機體在同樣延遲下完全不擺（100%）。policy 對所有機體用同一種修正力道：對輕機體太猛（延遲下擺）、對重機體太弱（掉低）。
- 開頭：第一步推力指令 0.13–0.33（懸停 0.24），每架開頭 0.3–0.9 s 的 |vz| > 0.3，用掉一半的容許時間（35 s 的 5% = 1.75 s）。
  起點擾動（高度 ±0.3 m、速度 ±0.25 m/s）的修正本來就需要一點上下速度；真機接手時也離目標 0.05–0.45 m（實飛 0.55–0.95 m 接手）。
- 10/20 表格「fix1019 不振盪：沒通過」是因為有 2 架在**開頭**超過 0.8 m/s；2 s 後最大 0.29，照第 2 步方式（標稱機體、懸停起飛）0/16。

### 1.3 重量給得不準是不是原因？（使用者 10/29 問）

不是主因。
- 驗收是在模擬器裡、用我們自己設定的隨機機體做的；同一個測試換成「重量完全準確」結果也一樣。
- 上下加速度 = 推力指令 ×（max_thrust ÷ 質量）。max_thrust 是用「質量 × 實測懸停油門算出的推重比」得到的
  （configs/drone/airframe.md），質量估高 5%，max_thrust 也高 5%，比值不變。
- 9/21 估重量時電池算成 AHTech 6300 mAh（約 930 g），實際是 6S 5200 mAh（Desire Power V8，知識庫 `drone-equipment.html`，
  10/25）。同系列 5200 mAh 約 780 g → 真實起飛重量大約輕 150 g（約 2.9–3.1 kg）。因為上面的抵消，對上下行為幾乎沒影響。
- 真正有關的是**隨機範圍**：訓練的質量、max_thrust 各自隨機，懸停差 98% 落在 −16%～+23%；真機實測懸停油門 0.639–0.682
  （電池 23.4 → 22.4 V）只對應 −2%～+6%。沒過的多是範圍兩端的機體。v4 沒有縮小這個範圍（縮小等於改考題，要使用者決定）。

## 2. 不訓練的探路實驗（`tools/orbit_v4_probe.py`，pro_6000 `~/drone/runs/orbit_latency/probe_v4_20261029/`）

it150、部署條件；6 組 × 16 架，每組機體、起點、任務完全相同（複製第 0 組後重建模擬器），只差積分器與開頭方式。
積分器：混合後的推力指令再加 f_I，每步 f_I += k_I·dt·(1.0 − z)，限 ±0.06。暖開頭：VAE 歷史一開始放 5 份當下觀測、LPF 從懸停動作開始。

| 設定 | 指標 | 原樣 | k_I 0.05 | k_I 0.10 | k_I 0.20 | 暖開頭 | 暖＋0.10 |
|---|---|---|---|---|---|---|---|
| off | 高度 RMS（cm） | 10.2 | **2.9** | 2.5 | 2.5 | 10.1 | 2.4 |
| | 最差一架 \|vz\|≤0.3 | 97.4% | 97.4% | 95.9% | 95.3% | 97.7% | 96.6% |
| fix1019 | 高度 RMS | 9.7 | **3.2** | 2.9 | 3.3 | 9.6 | 2.9 |
| | 最差 \|vz\| | 97.0% | 96.6% | 95.6% | 93.3% | 97.0% | 95.7% |
| mid | 高度 RMS | 9.9 | **3.5** | 3.2 | 4.2 | 9.9 | 3.2 |
| | 最差 \|vz\| | 96.0% | 95.7% | 94.7% | 89.0% | 96.3% | 94.9% |
| d100 | 高度 RMS | 10.3 | **4.2** | 4.5 | 14.8 | 10.2 | 4.4 |
| | 最差 \|vz\| | 86.9% | 88.7% | 78.6% | 11.5%（4 架掉下） | 89.3% | 79.6% |
| tdn180 | 高度 RMS | 9.8 | **3.9** | 3.9 | 8.9 | 9.9 | 3.9 |
| | 最差 \|vz\| | 93.4% | 90.3% | 84.9% | 12.7% | 90.3% | 86.2% |

- 原樣組和 10/20 驗收數字一致（off 10.2 cm、斜率 −1.12 cm/%），工具可信。
- 只加積分器：高度在 5 個設定都過（k_I 0.05：2.9–4.2 cm；機體輕重造成的偏差斜率從 −1.1 降到 −0.1 cm/%）。
- 積分器增加相位落後：增益越大，長延遲越擺；0.20 在 d100、tdn180 失控。0.05 對 d100 幾乎沒影響。
- 暖開頭效果小；和積分器一起用時 5 個設定的最差一架都稍好（例：d100 79.6% vs 78.6%）。
- → d100、tdn180 的 |vz| 光靠部署端的改法過不了，要重新訓練。

## 3. v4 的設計

| 項目 | v4 | v3 | 理由 |
|---|---|---|---|
| 起點 | v3 第 150 輪（it150） | v2 final | 目前最好的存檔 |
| 高度積分器（新） | k_I 0.05、f_max 0.06、e_clip 0.15 m | 無 | 消除固定偏差；0.05 對長延遲幾乎沒副作用；e_clip：真機接手時離目標最多約 0.45 m，不要累積過頭 |
| 回合開頭（新） | deploy_warm | 上游 | 和機上一致：起始推力指令一律標稱 0.2438（上游用第 0 架的懸停比例給所有架）、VAE 歷史與 LPF 從懸停狀態重新開始（上游回合之間不清） |
| 延遲 delay_ms | [30, 120] | [30, 100] | d100（100–130 ms）不再落在訓練範圍邊緣；實測常見 55–60、約 30–120 |
| 推力減小 tau_dn_ms | [50, 200] | [50, 180] | tdn180 落在範圍內；實測 60–150 |
| 學習率 | 5e-5 → 1e-5（cosine） | 1e-4 → 1e-5 | v3 每 40–50 輪崩一次；第 150 輪時 v3 約 8e-5 |
| 輪數、存檔 | 300 輪、每 25 輪 | 500、每 50 | 多存幾份候選 |
| critic 暖身 | 20 輪 | 20 輪 | 環境多了積分器 |
| 獎勵 | 不改 | | 一次只改必要的部分 |

積分器只在「送進物理之前」加到推力上；policy 觀測裡的動作不含 f_I（和沒有積分器時一樣）。機上程式要做一模一樣的事。

## 4. 程式修改（pro_6000 `~/drone`；改之前的版本 `<檔名>.bak-LATENCY-20261029-222835`）

| 檔案 | 內容 |
|---|---|
| `repos/grad_nav/envs/assets/height_integrator.py`（新） | 高度積分器 `HeightIntegrator`（設定 `env_hyper.HEIGHT_INTEGRATOR`） |
| `repos/grad_nav/envs/drone_vla_long_task.py` | `step()`：有積分器時推力加 f_I 再進物理；`reset_hist_on_reset` 時重設的架回傳的歷史換成重設後的 |
| `repos/grad_nav/envs/drone_vla_orbit.py` | 讀 `HEIGHT_INTEGRATOR`、`ORBIT_START_MODE`；`reset()` 起始指令、VAE 歷史、積分器歸零；`clear_grad()` 切斷積分器 |
| `repos/grad_nav/algorithms/gradnav_vla_moe.py` | `BatchLowPassFilter.restart_envs()`；`ORBIT_START_MODE` 不是 upstream 時回合重設的架 LPF 重新開始 |
| `repos/grad_nav/examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v4_integrator.yaml`（新） | v4 設定（複製 v3，只改第 3 節的項目） |
| `tools/test_height_integrator.py`（新） | 積分器與 LPF 重新開始的單元測試 |
| `tools/check_v4_start.py`（新） | 回合重設時歷史、起始指令、積分器是否照設計重新開始 |
| `tools/check_v2_reference.py` | 加 `--env-hyper-json`（明寫新開關關閉的檢查用） |
| `tools/orbit_v4_probe.py`（新） | 探路與 v4 驗收：多組同機體並排、外加積分器、暖開頭、多個存檔一起比、`--cfg`、`--no-dr`、`--no-stochastic-init` |

新開關沒寫 = v3 原行為（逐步完全相同，見第 5 節）。

## 5. 訓練前檢查（pro_6000 `~/drone/runs/orbit_latency/v4_check_20261029/`，腳本 `run_checks_v4.sh`，10/29 22:28–22:40）

| 檢查 | 結果 |
|---|---|
| `tools/test_height_integrator.py`（積分器一步的數學、上限、歸零、e_clip、freeze、梯度；LPF 沒呼叫 restart = 原公式、restart 兩種起點、合併、梯度） | 18/18 通過 |
| `tools/test_command_latency.py` | 全部通過 |
| `check_v2_reference.py --mode closed --seed 0`：新開關沒寫、明寫關閉（`--env-hyper-json`）、積分器開但 k_I 0 → 和 `check/closed_seed0_a.pt`（10/19 改之前）比 | 三項都**逐步完全相同**（每一項差 0） |
| 同上、延遲模型開（馬達等價參數）→ 和 `finetune_check_20261020/closed_motorid_weight.pt`（10/20）比 | 逐步完全相同 |
| `--mode forced` | PASS（送飛控指令最大差 8.9e-8） |
| `tools/check_v4_start.py`（deploy、deploy_warm）：重設的架回傳的歷史、起始指令、f_I 歸零，其他架不受影響 | 各 8/8 通過 |
| 冒煙訓練（v4 設定 2 輪、第 1 輪 critic 暖身、從 it150；`compare_smoke_weights_v4.py`） | 4/4 PASS：init = it150；暖身後 actor 不變、critic 3.3e-3、VAE 5.0e-5；第 2 輪 actor 3.0e-5。9 分 37 秒、記憶體 3.5 GB |

closed 模式的結束碼是 1：那是和部署包 `reference.pt` 比（物理雜訊無法重現，工具檔頭有寫），10/20 v3 的檢查也一樣；要看的是 `--compare-to` 的結果。

## 6. v4 訓練（pro_6000，10/29 22:41 啟動）

```
cd ~/drone && ORBIT_LOGROOT=examples/logs/DroneVLAOrbitEnv_v4_integrator \
  ORBIT_CKPT=$HOME/drone/repos/grad_nav/examples/logs/DroneVLAOrbitEnv_v3_latency/gradnav_MoE/sunny_baseball_field/10-20-2026-00-47-40/policy_iter150_reward4235.914.pt \
  ~/drone/tools/train_orbit.sh examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v4_integrator.yaml
```

- PID 554307；紀錄檔 `~/drone/repos/grad_nav/examples/logs/DroneVLAOrbitEnv_v4_integrator/train_20261029_224142.log`。
- 看進度：`ssh pro_6000 "tr '\r' '\n' < <紀錄檔> | grep -E '^iter|warm-up' | tail"`；停止：`kill 554307`。
- 存檔：`~/drone/repos/grad_nav/examples/logs/DroneVLAOrbitEnv_v4_integrator/gradnav_MoE/sunny_baseball_field/10-29-2026-22-41-47/`
  （`init_policy.pt` = it150、每 25 輪 `policy_iter*`、`best_policy.pt`、`final_policy.pt`）；wandb run `genial-star-5`（qceg8prq）。
- 10/30 01:19 結束（300 輪約 2 小時 28 分，每輪約 29.7 s；結尾評估約 8 分鐘）。

| 輪 | 回合長度 | 回合總分（ep loss） | value loss |
|---|---|---|---|
| 25（暖身剛結束） | 649 | −5558 | 249 |
| 50 | 621 | −5333 | 14.4 |
| 100 | 698 | −6369 | 6.6 |
| 150 | 684 | −6324 | 4.5 |
| 200 | 700 | −6487 | 9.3 |
| 250 | 700 | −6524 | 5.2 |
| 300 | 700 | −6541 | 5.7 |

- **沒有 v3 的週期性崩潰**：第 200 輪之後回合長度一直是 700（v3 每 40–50 輪掉到 170–400、value loss 暴衝）。
  原因沒有分開驗證（同時改了起始推力、回合開頭、積分器、學習率、範圍）。
- 結尾評估（`GradNav.train()` 最後的 `run()`，帶探索雜訊）：全部飛滿 700 步、平均 −6559（v3 結束時 120/129 飛滿、中位數 −6389）。
- 每步逐項獎勵（第 41 輪，含開頭擾動與探索雜訊）：jitter −0.09（v3 第 150 輪 −0.16）、上下速度 −0.04；高度項 −0.08～−0.10
  比 it150 暖身時（−0.04）大，在 v3 訓練時的變動範圍內（−0.045～−0.13）。高度是否過關以驗收（部署條件、2 秒後）為準。

## 7. 挑存檔（pro_6000 `~/drone/runs/orbit_latency/v4_screen/`，腳本 `run_screen.sh`，10/30 01:19–01:55）

`tools/orbit_v4_probe.py --cfg <v4 設定檔>`（環境內建積分器、deploy_warm 開頭；部署條件）；兩批、每批 6 個存檔各 16 架並排、同機體同起點；
設定 d100、tdn180、mid（最難的兩端＋中間值）；種子 0。it150 放在第一批當對照（同樣在 v4 環境裡飛，等於「it150＋積分器＋暖開頭」）。

| 存檔 | d100 最差一架 \|vz\|≤0.3 | tdn180 最差 | mid 最差 | 高度 RMS（d100 / tdn180 / mid，cm） |
|---|---|---|---|---|
| it150（對照） | 83.6% | 91.7% | 95.6% | 4.4 / 4.0 / 3.6 |
| 第 50 輪 | 97.7% | 97.4% | 97.6% | 6.0 / 6.2 / 5.9 |
| 第 75 輪 | 98.1% | 98.0% | 98.1% | 3.7 / 3.7 / 3.7 |
| 第 100 輪 | 98.3% | 98.1% | 98.3% | 4.4 / 4.4 / 4.5 |
| 第 125 輪 | 97.9% | 98.1% | 98.0% | 5.9 / 5.7 / 5.9 |
| 第 150 輪 | 98.3% | 98.3% | 98.4% | 4.8 / 4.6 / 4.7 |
| 第 175 輪 | 98.3% | 98.3% | 98.3% | 4.2 / 4.0 / 4.0 |
| 第 200 輪 | 98.1% | 98.1% | 98.1% | 4.0 / 4.0 / 4.0 |
| **第 225 輪** | 98.1% | 98.0% | 98.1% | **3.4 / 3.4 / 3.3** |
| 第 250 輪 | 97.9% | 97.9% | 97.9% | 3.9 / 3.9 / 3.9 |
| 第 275 輪 | 98.0% | 98.0% | 98.0% | 3.7 / 3.7 / 3.7 |
| 第 300 輪 | 97.9% | 98.0% | 97.9% | 4.3 / 4.2 / 4.4 |

- 第 50 輪以後**每個存檔**在 d100、tdn180 都過 |vz|（it150 83.6%、91.7%）；1 秒後最差一架都是 100%（第 50 輪 99.4%）。
- 機體輕重造成的高度偏差斜率 −0.10～−0.17 cm/%（v3 −1.1，v2 −0.18）；平均偏差 −1.3～+0.5 cm。
- 高度 RMS 在存檔之間跳動（3.3–6.2 cm），偏差以外的上下擺動不同；第 225 輪最好。
- 選第 225、275、75 輪做完整驗收（第 75 輪：早期、偏差最小，當不同訓練階段的對照）。

## 8. 完整驗收（pro_6000 `~/drone/runs/orbit_latency/v4_accept/`，腳本 `run_accept.sh 225 275 75`，10/30 01:56–02:42）

條件同第 7 節（v4 環境、部署條件、三個候選各 16 架並排、同機體同起點）。通過標準不變（notes/11 §8）：每架 |vz|≤0.3 的時間 ≥ 95%；
16/16 在 35 s 內繞完；高度 RMS ≤ 4.7 cm；fix1019 不振盪。sha256：第 225 輪 `17a1f1a7…cbd`、第 275 輪 `0eff583a…a25`、第 75 輪 `f72694e2…42b`。

**三個候選在 9 個設定（種子 0）、主要 3 個設定（種子 1）、fix1019 不振盪檢查全部通過。**

| 設定（種子 0） | 第 225 輪：最差 \|vz\| / 高度 RMS | 第 275 輪 | 第 75 輪 | 對照：v3 it150（10/20 驗收，沒有積分器；機體抽樣不同，只供參考） |
|---|---|---|---|---|
| off | 97.6% / 3.4 cm | 97.6% / 3.6 | 97.4% / 3.8 | 97.4% / 10.2 |
| fix1019 | 98.1% / 3.2 | 97.9% / 3.6 | 98.0% / 3.7 | 97.0% / 9.6 |
| mid | 98.0% / 3.3 | 97.9% / 3.6 | 98.1% / 3.7 | 96.3% / 10.0 |
| d30 | 97.9% / 3.3 | 98.0% / 3.7 | 98.0% / 3.7 | 97.6% / 9.9 |
| d100 | 98.0% / 3.5 | 97.9% / 3.8 | 98.1% / 3.7 | **82.6%** / 10.4 |
| tdn50 | 97.9% / 3.4 | 97.9% / 3.7 | 98.1% / 3.7 | 97.0% / 10.4 |
| tdn180 | 98.0% / 3.4 | 97.9% / 3.7 | 98.0% / 3.7 | **93.4%** / 9.9 |
| p1.1 | 97.7% / 3.7 | 97.4% / 4.1 | 97.7% / 4.5 | 95.9% / 11.2 |
| p1.6 | 98.3% / 3.2 | 98.3% / 3.5 | 98.4% / 3.3 | 96.0% / 9.2 |
| 種子 1：off / fix1019 / mid | 97.4–97.7% / 3.0–3.2 | 97.4–97.9% / 3.3–3.5 | 98.1–98.6% / 3.3–3.4 | 94.7–97.6% / 9.4–10.1 |
| fix1019 不振盪（標稱機體、懸停起飛） | 100%、\|vz\| 最大 0.15、0/16 > 0.8 | 100%、0.13 | 100%、0.11 | 99%、0/16 > 0.8 |
| 壓力測試 hard（參考） | 96.4% / 3.5 | 97.3% / 3.6 | 98.1% / 3.4 | 13.6% / 15.0 |
| 壓力測試 weak（參考） | 97.3% / **5.4** | 97.0% / **6.0** | 97.1% / **6.3** | 20.0% / 19.7 |

- 16/16 繞完、16/16 飛滿：所有候選、所有設定。一圈約 28 s（第 75 輪 27 s；it150 23.5 s），半徑 RMS：第 225 輪 30–33 cm、第 275 輪 34–36、第 75 輪 41–45（it150 33–35）。
- fix1019 的自動判斷（沒有任何一架 >0.8 且 2 s 後 <0.5）三個都過；d100、tdn180、mid 第 225 輪有 1–2 架在**開頭**超過 0.8（2 s 後最大 0.23）。
- weak（延遲 100＋抖動、τ 50/180、p_real 1.1、懸停油門 0.69：推力餘裕最小）的高度沒過 4.7：最重的機體需要的推力修正超過積分器上限 f_max 0.06
  （約懸停的 25%）。不在通過標準裡；真機實測懸停油門 0.639–0.682，需要的修正小很多。
- **推薦第 225 輪**：高度餘裕最大（3.0–3.7 cm）、半徑誤差最小、|vz| 每個設定 ≥ 97.4%。第 75 輪推力最平順（|Δf| 0.010 對 0.013）、
  開頭最溫和（|vz| 最大 0.41–0.79），但高度在 p1.1 4.5 cm 接近標準、半徑誤差大。

## 9. 部署（10/30 02:45 起；使用者選「第 225 輪」「準備好並部署到 Jetson」）

- 程式（commit `54f4556`）：`orbit_runtime.py` 加高度積分器與 deploy_warm 開頭、meta 的 thrust_exponent／t_hover_prog 和啟動參數不同就拒絕載入；
  `export_bundle.py` 寫 meta、reference 照 deploy_warm 錄並記 fI、總推力；`parity_check.py` 比對 f_I 與總推力、預設 bundle_v4；
  `orbit_flight.launch.py`、`orbit_flight_node.py` 預設 bundle_v4、thrust_exponent 1.3；`USAGE.md`；部署腳本 `deploy_v4_to_jetson.sh`（桌機）、`jetson_install_v4.sh`（Jetson）。
- pro_6000：`~/drone/runs/bundle_v4/`（第 225 輪；weights.pt `01b7139d…`、reference.pt `10cea1d6…`；`runs/orbit_latency/v4_bundle/`）。
  parity：bundle_v4 PASS（總推力最大差 6.3e-7、f_I 4.7e-10、Actor 4.0e-5）；新程式跑 bundle_v3、v2 仍 PASS；thrust_exponent 1.67 載入 v4 會被擋下。
  桌機副本 `deploy/orbit_policy/bundle_v4/`（git 忽略；CLIP 檔和 bundle/ 的 md5 相同）。
- Jetson：03:05 唯讀確認沒有飛行程式在跑、程式檔和 repo 相同、CLIP 相同。03:08 起 Wi-Fi 很差（ping 0.5～3 s、掉封包 25%、ssh 逾時或
  `Connection reset by peer`）。改由 `deploy_v4_to_jetson.sh` 等連線穩定再傳：rsync 重試 11 次後 03:44 傳完、md5 正確；
  `jetson_install_v4.sh` 把 5 個檔備份成 `.bak-V4INTEG-20261030-034413` 後換新、建立 `bundle_v4/`（CLIP 從 `bundle/` 複製）、md5 全部相同、編譯通過。
  **Jetson 上的 parity_check：bundle_v4 PASS**（送飛控指令 2.5e-6、總推力含 f_I 3.9e-7、f_I 4.7e-10；一般步 17.2 ms）、v2 的 bundle PASS。
  03:50 完成；紀錄 `deploy/orbit_policy/logs/v4deploy_20261030-032019/`（git 忽略）。Jetson `~/drone_ws_jeremy/CLAUDE.md` 追加「V4INTEG」一節
  （備份 `CLAUDE.md.bak-V4INTEG-20261030-034413`）。連線問題的原因（IP 衝突或 sshd 限流）待現場確認。
- 實飛手冊（給使用者，複製指令用）：`presentation/繞箱子v4實飛手冊.html`（git 忽略）。

### 9.1 PX4 切換到角速度控制的延遲（10/30 03:22–03:36，`runs/orbit_latency/v4_hold/`）

10/19 實飛：PX4 換成角速度控制要 0.22～0.49 s，這段時間 policy 的指令沒生效（知識庫 offboard-flight-procedure「10/19 現場」），
機上「接手前先懸停 0.6 s」的修正沒做。延遲模型的 `hold_start_s`（開頭幾秒角速度 0、油門 = 懸停；v3、v4 訓練都是 0）設 0.5 s 檢查：

| 條件 | v4 第 225 輪 | it150（v4 環境） |
|---|---|---|
| 隨機機體＋起點擾動：fix1019_h05 / mid_h05 / d100_h05 最差一架 \|vz\|≤0.3 | 98.1% / 98.1% / 98.1%（高度 3.5–3.7 cm；1–2 架開頭 >0.8） | 96.3% / 94.7% / 81.0% |
| 標稱機體、從懸停開始：\|vz\| 最大 | 0.16 / 0.18 / 0.23 m/s（100%） | 0.24 / 0.29 / 0.40 |
| 沒有 hold 的 fix1019（對照） | 98.1%、3.2 cm | 96.7% |

- 在模擬中 0.5 s 的切換延遲對 v4 幾乎沒有影響。真機接手時 ASSIST 先調到程式高度 0.75 m（policy 高度 = 程式高度 + 0.313 ≈ 1.06 m，離目標 1.0 m 約 6 cm）、
  要求 |vz| ≤ 0.3 連續 2 s，接近「從懸停開始」。
- 「起點擾動」的條件下 16 架有 1–2 架開頭短暫 >0.8 m/s（真機會觸發 SANITY）；真機接手比這個溫和。

## 10. 待辦（機上每一項先問使用者）

- Jetson 的 Wi-Fi：原因已查到，不是 IP 衝突也不是 sshd 限流，是 Wi-Fi 一直被基地台踢掉；10/30 12:38 已永久關掉省電模式（§11）。
  還要看：之後幾天每小時斷線次數有沒有下降、重開機後 `iw dev wlP1p1s0 get power_save` 是否仍是 off。
- 實飛照 `presentation/繞箱子v4實飛手冊.html`：地面乾跑 → 拆槳測試程式自己解鎖起飛（AUTOARM，真機沒跑過）→ 箱子前面的影子模式 → 實飛。
  拆槳旋轉測試 10/19 已 PASS、v4 沒改這部分，不用重做。
- 機上還沒做的修正（notes/11 §10、知識庫「振盪的解法」）：接手前先懸停 0.6 s 等 PX4 切換（模擬顯示 v4 不需要，§9.1）；
  policy 的高度改用 H-Flow（氣壓計最多拉偏 0.4 m）；SANITY 叫停後先慢降再 AUTO.LAND（現在 0.5 m/s 觸地約 4 G）。
- 知識庫：v4 已記（10/30，知識庫 commit `409ed56`）；§11 的 Wi-Fi 省電修改（WIFIPS）已記（`42fa40b`，使用者同意）。
- 飛控高度：不是只用 H-Flow（§12）。使用者決定先不改；影子模式飛完，從飛控日誌看氣壓計實際拉偏多少再決定（要改先和夥伴討論）。
- SwG 用法（10/30 13:00 使用者選）：第 2～4 步人離開後、**啟動程式之前**就把 SwG 放 Offboard，程式做完自我檢查約 5 s 自己解鎖（程式本來就只看開關在哪一格，
  不用改程式；我建議照舊在 `>>> ARMING` 後才撥，使用者選先放）。第 1 步乾跑仍放 Position。解鎖前要取消：撥 Position（程式等、不解鎖）再 Ctrl-C。
  實飛手冊第 5 版已改；`deploy/orbit_policy/USAGE.md`（repo 與 Jetson）還是舊寫法，要改先問使用者。

## 11. Jetson Wi-Fi 時好時壞的原因與處理（10/30 12:26–12:40）

凌晨部署時 Jetson ping 0.5～3 s、掉封包 25%、ssh 逾時或 `Connection reset by peer`（§9）。12:26 Jetson 剛開機（12:17）、連線正常，唯讀查：

- **不是 IP 衝突**：Jetson 自己 `wlP1p1s0` 的 MAC 就是桌機 ARP 看到的那一個。
- **不是 sshd 限流**：`/var/log/auth.log` 沒有 MaxStartups／drop connection；02:00–05:00 成功登入 28 次，唯一一次
  `kex_exchange_identification: read: Connection reset by peer`（03:11:42）是桌機的連線剛好碰上斷線。
- **是 Wi-Fi 一直被基地台踢掉**：`/var/log/syslog` 的 `wpa_supplicant: wlP1p1s0: CTRL-EVENT-DISCONNECTED reason=34`
  （802.11 原因碼 34：基地台送的資料一直收不到 ACK；不是 `locally_generated`，是基地台送的），之後 4 s 重新連上、DHCP 拿回同一個 IP。

| 日期 | 斷線次數 | 兩次斷線間隔（中位數／p90） | 每次斷多久（到重新連上） |
|---|---|---|---|
| 10/20 | 3694 | 8 s／14 s | 4–5 s（最長一次 27 分鐘） |
| 10/30（00:00–09:00） | 658（03:00 那一小時 186） | 12 s／24 s | 4–5 s |
| 10/27–10/29 | 每小時最多 34 | | |
| 10/30 12:17 開機後到 12:38 | 0 | | |

- 斷線最密集時約 1/3 時間斷線，和凌晨量到的掉封包 25% 一致。原因碼合計：34 有 5971 次，其他（0、1、3、6、7）共 64 次。
  幾乎都在 實驗室的 Wi-Fi（5805 MHz）；其他約 30 個隨機 MAC 的基地台各連過 1–8 次（推測是手機熱點）。
- 12:26 訊號 -38 dBm、速率 780/650 Mbit/s：當下不是距離或訊號問題。網卡 Realtek RTL8822CE（驅動 `rtl88x2ce`）。
- **省電模式開著**：`/etc/NetworkManager/conf.d/default-wifi-powersave-on.conf` 是 `wifi.powersave = 3`（全域；實驗室 Wi-Fi 那個連線自己是 0＝跟全域），
  `iw dev wlP1p1s0 get power_save` 印 on。網卡休眠時收不到資料、不會回 ACK，和原因碼 34 對得上 → 第一嫌疑（還沒證實）。
- **對飛行沒有直接影響**：飛行程式的 Fast DDS 設定（`fastdds_localhost_shm_10mb.xml`）只走 SHM＋127.0.0.1、`useBuiltinTransports` false；
  MAVROS 和飛控走 USB；`NAV_DLL_ACT` 0（`configs/drone/px4_params_2026-09-21.yaml`，知識庫沒有改過的紀錄）。只影響操作者的 SSH 畫面
  （手冊第 2、3 步要看到 `>>> ARMING` 才撥 SwG）。`~/drone_ws`（夥伴）與 `~/drone_ws_jeremy` 都沒有程式用到 Wi-Fi 設定。
- 查法備忘：Jetson 的 journal 不保存（沒有 `/var/log/journal`，只有這次開機）；`/var/log/syslog`、`auth.log` 裡有斷電留下的 NUL，grep 要加 `-a`。
  統計腳本：每小時斷線次數 `grep -a "wlP1p1s0: CTRL-EVENT-DISCONNECTED" /var/log/syslog | awk '{print $1,$2,substr($3,1,2)":00"}' | uniq -c | tail`。

**處理（WIFIPS，使用者要求「永久關」並要 Claude 直接用 sudo 做）**，10/30 12:38:47：

- 備份 `/etc/NetworkManager/conf.d/default-wifi-powersave-on.conf.bak-WIFIPS-20261030-123847`（md5 `07590947…`）；
  `wifi.powersave = 3` → `2`（md5 `efd2fdbc…`）；`nmcli general reload conf`；`iw dev wlP1p1s0 set power_save off`。沒重開 NetworkManager，連線沒斷。
- 驗證：`Power save: off`；`NetworkManager --print-config` 的 `[connection]` 是 `wifi.powersave=2`，備份檔沒被讀進去（只讀 `.conf` 結尾）；仍連著實驗室 Wi-Fi、-39 dBm。
- Jetson `~/drone_ws_jeremy/CLAUDE.md` 追加「WIFIPS」一節（備份 `CLAUDE.md.bak-WIFIPS-20261030-123935`），含還原指令。
- 還沒驗證：重開機後是否仍是 off；之後斷線次數有沒有下降（10/30 凌晨那種一陣一陣的斷線要過幾天才看得出來）。
  如果關了還是斷：下一個嫌疑是基地台本身（踢掉不回 ACK 的裝置）或擺放位置，斷線時記 `iw dev wlP1p1s0 link` 的訊號比對。

## 12. 飛控的高度設定（10/30 12:50 唯讀確認；使用者以為夥伴已改成只用 H-Flow）

用知識庫的 `scripts/jetson-px4-shell.py`（MAVLink shell，只送 `param show`、`listener`；先確認 armed=no、沒有 MAVROS、`/dev/ttyACM0` 沒被佔用；用完刪掉 `/tmp` 的副本）讀：

| 參數 | 值 | 和紀錄比 |
|---|---|---|
| `EKF2_HGT_REF` | 2（測距儀） | 同 10/19 HFLOWSTAGE2 |
| `EKF2_BARO_CTRL` | 1（融合氣壓計） | 同（10/19 使用者選留著當備援） |
| `EKF2_RNG_CTRL` | 1（條件式：< 5 m、< 2.0 m/s） | 同 |
| `EKF2_GPS_CTRL` | 5（GPS 不融合高度） | 同 |
| `EKF2_RNG_A_HMAX`／`EKF2_RNG_A_VMAX`／`EKF2_RNG_POS_Z`／`EKF2_MIN_RNG` | 5／2.0／0.195／0.325 | 同 |
| `EKF2_OF_CTRL`、`EKF2_EV_CTRL` | 0、0 | 同 |
| `MPC_ALT_MODE` | 2（預設值，Terrain hold） | 知識庫參數表沒列 |

- `estimator_status_flags` 三份 EKF2 都是 `cs_baro_hgt` True、`cs_rng_hgt` True、`cs_gps_hgt` False（地上靜止、armed=no）；`distance_sensor` 0.187 m、品質 100。
- **不是只用 H-Flow**：氣壓計仍參與融合；10/19 第 191 次飛行就是這樣把程式高度拉偏約 0.4 m（知識庫 offboard-flight-procedure「10/19 現場」）。
- 夥伴的「z 用 H-Flow」（`~/drone_ws` commit `a57387f`，10/19 19:48；`~/drone_ws/HISTORY.md` 的 HFLOWALT）是他的程式直接讀 H-Flow 距離（`hflow_mode` 預設 shadow＝只記錄，還沒上機），不是飛控參數；`HISTORY.md` 也寫 `EKF2_BARO_CTRL` 1 是刻意保留。
- 要飛控只用 H-Flow，要 `EKF2_BARO_CTRL` 0 **加** `EKF2_RNG_CTRL` 2：只改前者的話，離地 5 m 以上或水平 > 2 m/s 時沒有任何高度來源。PX4 文件（`tuning_the_ecl_ekf.md` 的 Range height fusion）：適合保證在接近平坦的地面上飛；飛過障礙物時讀數可能被拒、只靠加速度計，測距儀是唯一來源時不一致 5 s 就把高度重設成測距值；高度零點跟著地面起伏。
- **使用者 10/30 決定先不改**：v4 第一次上機只換 v4 一樣東西；飛控參數和夥伴共用，要改先和他討論。影子模式飛完，從飛控日誌（ULog 的 `estimator_aid_src_rng_hgt` 對 EKF2 `z`，知識庫 10/19 的比法）看氣壓計實際拉偏多少，再決定：飛控只用 H-Flow，或繞箱子程式自己讀 H-Flow（方案 A）。
- 夥伴的變更紀錄檔已不在 `~/drone_ws/src/`（`~/drone_ws_jeremy/src/` 還有 `2026-09-13-drone-change-history.md`）；夥伴那邊現在是 `~/drone_ws/HISTORY.md`（英文，自稱「The single record of every change to the drone」）。Jetson CLAUDE.md 規則寫的「改 PX4 參數要同步寫進 `~/drone_ws/src/*drone-change-history.md`」，以後要改寫哪份，先問使用者。
