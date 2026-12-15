# 繞箱子檢查任務：接上 GRaD-Nav++ 並在 pro_6000 訓練（2026-09-21）

場景 `sunny_baseball_field`。任務：無人機機頭（相機）一直對著紙箱，沿半徑 2.5 m、高度 1.0 m 的圓
以 0.5 m/s 繞行，檢查箱子外圍。語言指令兩句（順時針 / 逆時針）。

## 1. 設計決定（使用者選定）

| 項目 | 決定 | 理由 |
|---|---|---|
| 任務 | 順時針、逆時針兩句指令 | 用到 GRaD-Nav++ 的語言條件 |
| 半徑 / 高度 | 2.5 m / 1.0 m | Gemini 2 垂直視角 55° 下箱子上下都入鏡（−0.17~2.17 m）；拍攝覆蓋好（5% 相機離箱子 2.2 m 內） |
| 速度 | 0.5 m/s（一圈 31 s） | yaw rate 0.2 rad/s，只用模擬器上限 0.5 rad/s 的 40% |
| 繞完一圈 | **由機上程式判斷**，policy 只學持續繞圈 | policy 看不到 x/y 與時間，起點與繞完一圈的觀測完全相同，學不會「出發」與「停下」兩件事。部署時用陀螺儀累計機頭轉角 360° 判斷完成（機頭一直對著箱子） |

語言指令措辭：CLIP 文字向量相似度實測 CLOCKWISE/COUNTERCLOCKWISE 0.932，比 LEFT/RIGHT 0.951 好分；
上游論文訓練成功的一組是 0.904，只差 LEFT/RIGHT 一字的是 0.993。

## 2. 新增與修改的檔案

| 檔案 | 內容 |
|---|---|
| `repos/grad_nav/envs/drone_vla_orbit.py` | 新環境 `DroneVLAOrbitEnv`，繼承 `DroneVLALongTaskEnv`，只覆寫 init / 起點 / 觀測 / 獎勵 |
| `repos/grad_nav/envs/__init__.py` | 登記新環境 |
| `repos/grad_nav/examples/cfg/gradnav_vla_moe/drone_orbit_sunny.yaml` | 訓練設定（複製自 long task，128 環境、1000 輪、episode 700 步） |
| `repos/grad_nav/utils/gs_local.py` | `maps` 加 `sunny_baseball_field`；相機內參換成 Gemini 2 實測；`T_r2d` 換成實測安裝位置並改正註解 |
| `repos/grad_nav/envs/*.py`（5 個） | 質量與推力換成實測推導值（見 `configs/drone/airframe.md`） |
| `repos/grad_nav/envs/assets/point_cloud/sunny_baseball_field.ply` | 障礙物點雲（見 §4） |
| `repos/grad_nav/envs/assets/gs_data/sunny_baseball_field` | 指向 workspace 的符號連結 |
| `tools/prepare_pointcloud.py` | 新增 `--crop-center/--crop-radius`、`--min-neighbors/--neighbor-radius`（選用，預設行為不變） |
| `tools/check_orbit_env.py` | 訓練前驗證（起點、渲染、獎勵、方向） |
| `tools/train_orbit.sh` | 啟動訓練（背景、wandb 未登入時自動離線） |

## 3. 找到的上游問題（全部是無聲的）

| # | 問題 | 影響 | 處理 |
|---|---|---|---|
| 1 | **相機朝向是機體朝向的鏡像**：位置傳入 renderer 前 y、z 取負，四元數沒有。機體 yaw ψ，相機看 −ψ | yaw ≠ 0 時相機看錯方向。繞圈時機頭對準箱子卻看不到箱子（實際渲染驗證：原本 90°、300° 畫面完全沒有箱子） | 新環境渲染改傳 (x,−y,−z,w)。數值驗證 5 個角度相機方向與動力學一致；8 個隨機起點箱子都在畫面中線。圖：`notes/eval_sunny_baseball_field/yaw_consistency.png` |
| 2 | `utils.rotation.quaternion_yaw_forward` 回傳 (cos ψ, −sin ψ) | 獎勵的機頭方向跟著鏡像 | 新環境用正確公式（與動力學、避障錐一致） |
| 3 | 推力懲罰寫死 `0.42`（原作 carl 的懸停指令）；本機是 0.24 | 一直把推力往 1.7 倍重力拉 | 新環境用各環境自己的 hover_thrust / max_thrust |
| 4 | 推力相關懲罰用 `torch.sum` 把整批加總，再加到每個環境 | 每台都被其他台的推力懲罰 | 新環境逐環境計算 |
| 5 | `prev_lin_vel` 從未更新，恆為 0 | 「加速度懲罰」實際是速度懲罰，和繞圈速度抵觸 | 新環境每步更新 |
| 6 | 「角速度過大」結束條件讀 `privilege_obs_buf[:, 10:13]`，那是四元數 | 長度恆為 1，條件從不觸發 | 新環境讀 13:16 |
| 7 | 參考軌跡目標挑「x 比現在大 0.5 m 的下一點」 | 假設一路往 +x，繞圈時失效 | 新環境改用繞圈速度場 |
| 8 | 姿態懲罰罰「與起始四元數的差」，含 yaw | 繞圈必轉 360°，一直被罰 | 新環境只罰傾斜 |

1–6 也存在於其他 5 個環境檔（scene04 的設定會受影響），**尚未修改**，要不要一起修待使用者決定。
其中 1、2 對 scene04 影響較小（航線大致 yaw≈0），3 對任何場景都有影響。

## 4. 障礙物點雲的浮點

繞圈路線（離箱子 1.5–3.5 m、高 0.5–2.2 m）上原有 157 個點，每點 10 cm 內中位只有 1 個鄰居，
離拍攝相機位置中位 0.48 m：3DGS 在拍攝路徑上的典型浮點。統計式離群移除只清掉 27 個（整片場景遠處樹林
稀疏，把統計門檻拉寬了）。改用半徑式離群移除（10 cm 內少於 5 鄰居就刪）：浮點全清，箱子與地面保留 99.9%。

```bash
python tools/prepare_pointcloud.py --in repos/SousVide/gsplats/workspace/exports/sunny_baseball_field_dense.ply \
  --out repos/grad_nav/envs/assets/point_cloud/sunny_baseball_field.ply \
  --crop-center -0.077 0.575 --crop-radius 12 --min-neighbors 5 --neighbor-radius 0.10 --percentile 0 --num-envs 256
```

結果 77,751 點、2 MB，256 環境約 0.6 GB。半徑 2.5 m、高 1.0 m 的圓上離最近非地面點 1.90 m（就是箱子）。

## 5. 訓練前驗證（`tools/check_orbit_env.py`，本機與 pro_6000 結果相同）

| 檢查 | 結果 |
|---|---|
| 起點 | 半徑 2.500 m、高 1.000 m，機頭偏離 0.000°；8 個隨機角度的渲染箱子都在中線 |
| 手寫控制器繞圈（非 policy） | 半徑誤差 RMS 0.4 cm、機頭偏離平均 0.1°、0.51 m/s、每步獎勵 7.94（上限 8.0） |
| 對照：原地懸停 | 每步獎勵 6.6–7.0，低於繞圈 |
| 方向 | 順時針 33 s 轉 −374°、逆時針 +375° |

開發中遇到的兩個錯誤（已修，記在程式註解）：重置時原地改寫 `orbit_dir`、觀測直接用狀態張量切片做運算，
都會讓「32 步串成一條梯度鏈」的反向傳播失敗（"modified by an inplace operation"）。

## 6. 試跑與正式訓練

- 本機 64 環境 × 40 輪：回合長度 18 → 91 步，折扣後損失 +360 → −64，學習正常
- 動作全 0 時回合只撐約 40 步：質量與推力隨機化讓固定油門不等於懸停（±20% 重力），policy 要學會回授調油門。
  這是訓練初期的正常現象
- **pro_6000 正式訓練（2026-09-21 23:14 啟動）**：128 環境、1000 輪，約 45 秒/輪，預計約 12.5 小時。
  顯存 7.9 GB / 96 GB、GPU 89%。wandb 未登入，離線記錄

pro_6000 上的部署：rsync `repos/grad_nav`（不含 logs）、`workspace/outputs/sunny_baseball_field`、
`workspace/sunny_baseball_field/{transforms.json,sparse_pc.ply,images}`、CLIP 快取；補裝 `transformers==5.15.0`
等 10 個套件（版本與本機相同；pro_6000 從 files.pythonhosted.org 下載只有約 280 KB/s）。

## 7. 訓練完成與最終評估（2026-09-22）

pro_6000 於 08:46 跑完 1000 輪（23:14 啟動，約 9.5 小時，平均約 34 秒／輪。§6 的「45 秒／輪、12.5 小時」
是只用前 29 輪、含啟動時間估的，偏高）。輸出 `final_policy.pt`、`policy_iter1000_reward5122.444.pt`、
`best_policy.pt`（訓練紀錄的 `save best policy`：最後一次在第 1000 輪，回合獎勵 5122，與 final 同分；
本機另存的 `best_policy_0753.pt` 是 07:53 抓的，對應第 900 輪、5115）。
已用 `scp` 取回本機 `repos/grad_nav/examples/logs/DroneVLAOrbitEnv/from_pro6000/`（gitignore 排除，不進 git）。

學習曲線（`ep loss` 取負＝回合總獎勵）：第 1 輪 −272（回合長度 24 步）→ 第 500 輪 4072（659 步）
→ 第 1000 輪 5122（697/700 步，接近撐滿）。訓練本身收斂正常，沒有發散。

**新增 `tools/eval_orbit_policy.py`**：載入 checkpoint（actor/obs_rms/VAE/SqueezeNet 投影層/CLIP 投影層），
確定性動作（μ，不取樣）＋ tanh ＋ LPF，跑完整回合，逐項拆解獎勵（驗證加總＝環境給的獎勵，誤差 0）、
量化半徑/高度/機頭角度誤差、避障項觸發統計。用法見檔頭 docstring。

**評估結果（`final_policy.pt`，16 台，質量推力隨機化 + 起點擾動皆開，代表最接近真實部署的條件）**：

| 指標 | 數值 | 對照：手寫控制器（`--source scripted`） |
|---|---|---|
| 撐滿 700 步 | 16/16 | 16/16 |
| 方向正確（實際繞行 vs 語言指令） | 16/16 | 16/16 |
| 35 秒內繞滿一圈 | **0/16** | 16/16（平均 31.7 s） |
| 每步平均獎勵 | 7.6–7.8 | 7.94（獎勵上限 8.0） |
| 半徑 RMS 誤差 | 20–24 cm | 1.6–1.7 cm |
| 高度 RMS 誤差 | 14–18 cm（**穩定偏低 13–18 cm**） | 1.5–1.6 cm |
| 機頭偏離箱子 | 6–9°（平均） | 0.1° |
| 繞行速度 | 0.21–0.25 m/s（目標 0.5） | 0.51 m/s |
| 避障項觸發比例 | **93–98%** | 3% |

**發現且已在 `tools/eval_orbit_policy.py` 量化的問題：policy 學會了「飛低蹭避障加分」的漏洞**：
避障觸發時高度中位數 0.84–0.85 m，非常接近地面。避障公式 `d < 0.95 m 時給 +d`（`d` 為鏡頭前
120° 錐內最近點距離）本身是上游原樣沿用的（`envs/drone_vla_orbit.py` 的「安全外框」註解段，`obst_threshold`），
**但門檻從上游的 0.5 m 改成 0.95 m 是本專案（我）改的，改的時候沒檢查地面會不會被算成障礙物——
地面本來就在 1–2 m 內，門檻一放大到 0.95 m 之後地面幾乎必然觸發，等於白送分數**。獎勵拆解顯示避障項平均 +0.83～+0.85
分／步，是所有項目裡（除存活外）數值最大的一項，等於在鼓勵貼地飛。**這是任務設計疏失（我改門檻時
沒檢查地面），不是上游問題**，待補的修法：避障距離計算排除地面（例如只看地面以上的點，或用點雲原始
的「非地面」篩選），或把避障門檻改回上游的 0.5 m（本機體半徑 0.465 m 更大，需另外評估安全餘裕）。

**另一個原因：機頭朝向跨過 180°（無人機在箱子正東方，角度 0°）時，四元數觀測換到訓練沒見過的寫法。**
同一個姿態有 (x,y,z,w) 與 (−x,−y,−z,−w) 兩種寫法；訓練起點全部是 w ≤ 0，繞過 0° 時數值會連續地
變成 w > 0 那一種，對 policy 是沒看過的輸入。證據（`best_policy_0753.pt`，固定起點，質量推力隨機化關）：

| 起點 | 原本寫法：繞了 | `--canon-quat`（評估時把觀測統一成 w ≤ 0，物理上等價） |
|---|---|---|
| 逆時針 340°、345°、350°、354°、357° | +25°、+19°、+7°、+10°、−3°（穿過 0° 幾度就卡住，或根本過不去） | **+109°、+123°、+228°、+228°、+295°**（穿過去繼續繞） |
| 順時針 3° | +12°（卡住） | **−266°** |
| 順時針 6～60°、逆時針 300～330° | 走到 0° 前約 10～20° 就減速停下 | 相同（還沒穿過 0°，換寫法本來就沒差） |

所以有兩個效應：(1) 穿過 0° 後看到沒學過的寫法——評估時換寫法就能繞過去，已證實；
(2) 接近 0° 就先減速——訓練時穿過去的無人機表現都差，Critic 把那一帶評成低分，Actor 學會不靠近。
(2) 只能重新訓練解決。修法：觀測不用四元數本身，改用連續、唯一的表示（例如去掉 yaw 的傾斜姿態 +
轉到機頭座標系的速度），這樣也順便解決部署時「PX4 yaw 要對齊場景座標」的問題（§8）。

在「隨機起點」的評估裡換寫法幾乎沒差（只有 1/16 台不同），是因為大多數台在走到 0° 前就已經減速停下，
沒有機會用到換過的寫法——**不能用那組結果排除這個原因**。
（2026-09-22 更正：先前這段曾誤寫成「四元數跳半球可以排除」，與上表矛盾，已改正。）

## 8. 簡報素材（2026-09-22）

輸出都在 `presentation/`（不進 git，可用下列指令重新產生）：

| 素材 | 指令 | 說明 |
|---|---|---|
| 繞圈影片（手寫控制器） | `python tools/render_orbit_video.py --task 0 --out .../orbit_cw_scripted.mp4`（逆時針 `--task 1`） | 1920×1080：機載畫面 + 俯視軌跡圖 |
| 繞圈影片（訓練後 policy） | `python tools/render_orbit_video.py --task 0 --source policy --checkpoint .../from_pro6000/final_policy.pt --max-sec 70 --out .../orbit_cw_policy.mp4` | 同上版面。policy 只學連續繞圈，**不含**「繞完回起點懸停」（機上判斷程式尚未實作），所以不會有懸停收尾 |
| 繞圈影片（v2 policy，2026-09-27） | `python tools/render_orbit_video.py --task 0 --source policy --cfg examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml --checkpoint repos/grad_nav/examples/logs/DroneVLAOrbitEnv/gradnav_MoE/sunny_baseball_field/09-26-2026-17-05-22/final_policy.pt --max-sec 35 --out /home/jeremy/drone/presentation/orbit_cw_policy_v2.mp4`（逆時針 `--task 1`、`orbit_ccw_policy_v2.mp4`） | 同上版面，底部標「GRaD-Nav++ policy（v2）」。**v2 一定要加 `--cfg`**（觀測格式不同，用 v1 設定不會報錯、只會飛錯）。順時針 25.1 s、逆時針 25.4 s 繞滿一圈，繞滿後再錄 3 s 結束（28.0／28.4 s）。已抽畫面檢查：箱子全程在畫面中間、方向正確 |
| 架構流程圖（8 頁；2026-09-28 前是 6 頁） | `python tools/make_architecture_diagram.py --export` | `presentation/diagram/grad_nav_orbit_architecture.drawio` 與每頁 PNG／SVG。座標寫死在程式裡，並自動檢查連線穿過方塊、文字壓線、連線交叉。2026-09-28 更新：② 獎勵表分 v1／v2 權重（★ 標改的兩項）；新增「②-2 為什麼 v2 能繞一圈」（三個原因、推力比較、打分檢查）與「②-3 v1 vs v2 實測」（兩張俯視軌跡從評估圖裁切、逐項比較表）；② ②-2 ②-3 的數字由程式直接讀評估 JSON；⑤ 推論改成 9/23 已實作的 deploy/orbit_policy/；① ⓪ ④ 補 v2 的觀測、點雲、訓練時間。8 頁 0 錯誤，逐頁看過匯出的 PNG |

流程圖內容對照程式碼整理並核對訓練設定檔數字：**繞圈任務用的視覺特徵是 32 維、VLM 特徵 512 維**
（`drone_orbit_sunny.yaml` 的 `env_hyper`，與其他任務預設的 64／256 不同），觀測維度因此是
17+24+32=**73**，圖上原先誤植為 105/64/256（沿用參數預設值，沒有對照實際訓練設定檔），已修正。
「推論」頁的部署程式**尚未實作**（圖上以虛線框標示）。新發現一項部署事項：policy 觀測含世界座標的
姿態 q 與速度 v，真機要把 PX4 的 yaw 對齊到場景（ArUco）座標，待驗證。

**`tools/render_orbit_video.py` 找到並修正一個方向錯亂的風險**：`DroneVLAOrbitEnv.reset()` 在
`self.visualize=False`（本腳本用 `render=False`）時，每次呼叫都會重新隨機抽一個任務方向，蓋掉
`set_task_eval()` 指定的方向——這是訓練時故意要的行為（論文：每次 reset 都重新隨機分配任務），
但單機示範影片的 `env.reset()` 只呼叫一次卻也會觸發。實測 12 次呼叫有 7 次被蓋掉。已在 `reset()`
之後重新強制指定任務與方向，再重算觀測。**這支上一版腳本產出的兩支手寫控制器影片方向是否正確是
機率性的（各半），已用修好的版本全部重新產生，不再沿用舊檔。**

同一支腳本的 policy 模式另有一個問題（2026-09-22 改正後重新產生兩支 policy 影片）：原本先用環境建立時
**隨機初始化**的 SqueezeNet／CLIP 投影層算第一筆觀測，之後才載入存檔，所以前 10 步（VLM 特徵每 10 步才更新）
policy 拿到的語言特徵是錯的。改成載入存檔後重算一次觀測。`tools/eval_orbit_policy.py` 是先載入存檔
才 reset，沒有這個問題。

## 9. 待辦

- **避障項貼地漏洞**（使用者決定：先用現有結果做簡報，之後再排時間修）：見 §7，門檻 0.95 m
  讓地面持續觸發避障加分，鼓勵貼地飛。需修正點雲避障距離排除地面，或重新評估門檻與機體
  安全餘裕的取捨，改完之後**要重新訓練整整 1000 輪（實測約 9.5 小時）才看得到效果**，
  且目前的 `final_policy.pt`／四支影片／評估數據都是**修正前**的版本，之後會被取代
- **繞不滿一圈**：已知原因是 §7 的四元數觀測（在 0° 附近卡住），可能還有貼地漏洞的影響與
  跟隨速度的權重偏弱（policy 平均只有 0.23 m/s）。修法：觀測改用連續、唯一的姿態表示，與避障修正
  一起做，**重新訓練一次**再用 `tools/eval_orbit_policy.py` 評估
- **渲染加速**：`utils/gs_local.py` 的 `GS.render` 逐台相機呼叫 `get_outputs_for_camera`，128 環境就投影 193 萬高斯
  128 次。改成 gsplat 一次多相機渲染預期可快數倍；必須驗證與原本逐像素相同
- 其他 5 個環境檔的上游問題（§3 的 1–6）
- 部署：**2026-09-23 模型已部署到 Jetson `~/drone_ws_jeremy/orbit_policy/`**（推論程式、權重、專用 conda 環境，與訓練環境逐步比對 PASS；推力換算、高度對齊 0.313 m、四元數統一 w ≤ 0 已實作），說明見 `deploy/orbit_policy/README.md`。**同日完成飛行程式** `orbit_flight_node.py`：飛手 Position 起飛、OFFBOARD 接手（接手條件含機頭方向與離起點距離），影子模式（預設，只記錄）／實飛模式（角速度＋推力 20 Hz），機頭累計 360°、卡住、反方向、逾時都會煞停後降落，安全機制繼承 `~/drone_ws_jeremy` 的 takeoff_land_barometer（撥 POSITION／Land 立刻停止所有 setpoint、kill switch、上鎖、斷線、超出範圍先換位置 setpoint 再 AUTO.LAND）；CLIP 改背景執行緒；policy 放在獨立子行程（和 rclpy 同一行程會搶 GIL，一步 44～62 ms 跟不上 20 Hz；分開後 34～38 ms）。離線假 PX4 任務 28 個情境桌機、Jetson 都通過，真 policy 的影子／實飛情境在 Jetson 通過（細節 `deploy/orbit_policy/README.md`）。還沒做：地面乾跑（真 MAVROS＋相機）→ 影子模式實飛 → 拆槳 → 實飛、語言指令輸入（目前用參數 `instruction` 選兩句之一）
- 反應時間與延遲仍是假設值；需要一次辨識飛行（`SDLOG_PROFILE` 改 9 需使用者同意）
- **2026-09-26：上面「避障項貼地漏洞」「繞不滿一圈」兩項已在 v2 修正（§10）；2026-09-27 評估確認解決（§10.6：16/16 繞滿一圈、避障觸發 0%）。下一步是 §10.7 的部署端修改**

## 10. v2：獎勵與觀測修正（2026-09-26）

### 10.1 為什麼 v1 繞不滿一圈：獎勵的最高分不在「完美繞圈」

v1 的獎勵 13 項裡，只有 track（速度與繞圈速度場的誤差平方）鼓勵繞圈，沒有「繞了多少」的獎勵。
§7 的評估逐項拆解（`final_policy.pt`，16 台，隨機化全開）：policy 每步平均 7.70、最高一台 8.13，
**比手寫控制器完美繞圈的 7.97 還高**；避障項 +0.84／步是除存活外最大的一項，track 只扣 −0.49。

用手寫控制器模擬各種飛法、分別用 v1／v2 打分（`tools/eval_orbit_policy.py --source scripted --scripted-*`，
每方向 4 台、700 步、隨機化關；結果 `notes/eval_sunny_baseball_field/score_check_v2/`）：

| 飛法 | v1 每步 | v1 避障 | v2 每步 | v2 避障 | v2 進度 |
|---|---|---|---|---|---|
| 完美繞圈 0.5 m/s、高 1.0 m | 7.93 | +0.00 | **9.89** | +0.00 | +1.96 |
| 正常速度但飛低 0.85 m | **8.68** | +0.83 | 9.81 | +0.00 | +1.96 |
| 慢飛 0.24 m/s ＋ 飛低 0.85 m（v1 policy 的樣子） | 8.58 | +0.83 | 8.70 | +0.00 | +0.94 |
| 貼近箱子繞（半徑 1.5 m） | 5.54 | +0.10 | 7.49 | +0.10 | +1.95 |
| 停在圓上不動 | 7.48 | +0.00 | 7.48 | +0.00 | +0.00 |
| 反方向繞 | 5.95 | +0.00 | 3.99 | +0.00 | −1.96 |

- v1：最高分是「飛低」（8.68），完美繞圈（7.93）只排第三；「繞」與「停住」只差 0.45／步，而飛低白拿 +0.83
- v2：完美繞圈最高。「正常速度但飛低 15 cm」只少 0.08／步——地面漏洞關掉後，高度只靠 height（−1.5 × 誤差²）與
  track 的垂直修正維持，15 cm 誤差本來就只扣這麼多（v1 也一樣，不是新漏洞）。重新訓練後若高度誤差仍大，
  再考慮加重 height 權重（使用者這次選「其他不動」）
- 貼近箱子繞：箱子進入 0.95 m 時避障項 +0.10，遠小於半徑懲罰，沒有新漏洞

### 10.2 三個修正（`envs/drone_vla_orbit.py`，每個一個 env_hyper 開關，沒寫 = v1）

設定檔 `examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml`（與 v1 只差三個開關與 `config.name`）。

| 開關 | v2 值 | 內容 | 原因 |
|---|---|---|---|
| `ORBIT_PROGRESS_REWARD` | 2.0 | 新增 progress = 2 × clip(指定方向切線速度 / 0.5, −1, 1) | 「繞完一圈才給」的一次性獎勵在可微分 RL 梯度為 0（`algorithms/gradnav_vla_moe.py` 的 actor loss 是 32 步獎勵經動力學反傳），critic 也分不出起點與繞完一圈（同一位置）。改成每步發：整回合加總 = 繞過的弧長；線性，越接近目標速度推力不會變弱（track 是平方，會變弱） |
| `ORBIT_OBST_MIN_Z` | 0.30 | 避障點雲去掉 z < 0.30 m 的點（77,751 → 14,967 點） | 草地 99% 低於 0.15 m；箱子 0–1.77 m（皮尺 171 cm），0.30 m 以上保留；地面下的 3DGS 雜點（最低 −1.4 m）一併去掉。v1 門檻 0.95 m（本專案從上游 0.5 m 改大，見 §7）讓地面持續觸發 +d |
| `ORBIT_OBS_FRAME` | heading | policy 觀測 2:6 改「去掉 yaw 的四元數」（統一 w ≥ 0），14:17 改機頭座標系速度（前、左、上）；critic 9:13 改 [機頭水平方向 hx, hy, 機身座標的上方向 x, y]，3:6 改機頭座標系速度（VAE 的速度預測目標讀同一欄） | §7：繞一圈四元數變號，訓練起點全 w ≤ 0，繞過 0° 看到沒見過的寫法而卡住。新表示與世界 yaw 無關，圓上任何位置的理想繞圈輸入都一樣（只剩影像不同）；部署時也不必把 PX4 yaw 對齊場景座標。觀測維度 73、欄位位置都不變 |

其他不動：13 項獎勵的公式與權重、look（機頭對準，v1 效果好：平均偏 7.8°、每步只扣 0.04）、網路、訓練超參數。

兩版共通的重構（不改數值）：`calculateReward` 改從 `calculateObservations` 存的世界座標狀態讀位置／速度／姿態
（v2 的 critic 欄位不再是世界座標）；逐項獎勵存在 `env.last_reward_terms`，`tools/eval_orbit_policy.py` 改讀它
（不再重抄公式）；另累計給訓練紀錄（下節）。

### 10.3 訓練紀錄加上逐項獎勵

v1 的訓練紀錄只有回合總分（紀錄檔的 `ep loss` 與 wandb 的 `actor loss` 都是「總分取負號」），**沒有逐項**，事後補不回來。
`algorithms/gradnav_vla_moe.py` 現在每輪多印一行 `reward terms iter N: survive …, progress …, total …`
（該輪 32 步 × 全部環境的每步平均），並記進 wandb（`reward/<項目>`，另加 `episode_reward` = 正的回合總分）。
畫圖：`python tools/plot_training_curve.py <train_*.log> --out <png>`（有逐項行時另存 `<png>_terms.png`）。
v1 的曲線：`notes/eval_sunny_baseball_field/training_curve_run1.png`（第 1 輪 −272 → 第 1000 輪 5122，每步 7.34）。
v1 的紀錄檔與 wandb 離線紀錄已拷回 `repos/grad_nav/examples/logs/DroneVLAOrbitEnv/from_pro6000/run1_logs/`。

### 10.4 驗證

| 檢查 | 結果 |
|---|---|
| 新姿態表示（數值測試） | 純 yaw → (0,0,0,1)（誤差 1e-7）；多轉世界 yaw、q → −q 都不變（4e-7、0）；傾斜 10° 繞 720°：原四元數 w 在 −1～+1 換號，新表示全程不變（2e-7）；加回 yaw 還原旋轉矩陣誤差 1e-6；梯度有限 |
| v1 沒被改壞 | 用 v1 設定重跑 §7 的 `final_policy.pt` 評估（`--dr --stochastic-init`），16 台所有指標與逐項獎勵與 9/22 的 JSON **完全相同**（差 0） |
| 打分檢查 | §10.1 的表：v2 完美繞圈最高 |
| 試跑訓練 | v2、本機 16 台 × 3 輪：反向傳播無錯誤、逐項獎勵每輪印出、避障項為 0（軌道附近已無障礙點）、畫圖工具可畫逐項圖 |

### 10.5 v2 正式訓練

**2026-09-26 16:55 改到本機 5070 Ti 重跑**（使用者交給我決定）：pro_6000 共用 GPU 時 68 分鐘只跑到第 23 輪
（約 170 秒／輪，對方的 Jupyter 佔 SM 79%），剩下 977 輪推算還要 26–32 小時；本機實測 128 台前幾輪 77 秒／輪，
從頭跑推算 13–14 小時。pro_6000 那次在第 24 輪中止（SIGINT 沒停下，改 SIGTERM），紀錄與 checkpoint 留在 pro_6000，
wandb run `918hautg` 改名「v2 試跑（pro_6000 共用 GPU，第 24 輪中止）」，**不是正式結果**。
本機訓練的紀錄檔、wandb 資訊見下方「本機」小節。

本機電源設定 `sleep-inactive-ac-type 'suspend'`、`sleep-inactive-ac-timeout 0`（0 = 永不自動睡眠），長時間訓練不會被睡眠打斷。

為什麼 CPU 比較好的 pro_6000 在空機時也只快約 1.4 倍（使用者問「強化學習是不是比較吃 CPU」，2026-09-26 實測）：
本機 128 台訓練時 GPU 使用率中位 92%（平均 82%、p10 40%），訓練程式只用滿 **1 個** CPU 核心（100%），
其他 23 個執行緒閒置；時間 80% 在 3DGS 渲染（pro_6000 v1 全程 82%）。GRaD-Nav++ 的物理模擬、渲染、反向傳播全在
GPU，不是「很多 CPU 核心各跑一份模擬器」的傳統 RL，核心數沒用，只有單核速度影響下指令給 GPU 的空檔。
渲染是一台一台呼叫（128 次小渲染），填不滿大 GPU——pro_6000 的 GPU 運算單元約 2.7 倍卻只快 1.4 倍。
加速要靠批次渲染（§9 待辦），不能在訓練中途改。

#### 本機（正式，2026-09-26 17:05 啟動）

- 指令：`/home/jeremy/drone/tools/train_orbit.sh examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml`（PID 21309）
- 紀錄檔：`repos/grad_nav/examples/logs/DroneVLAOrbitEnv/train_20260926_170517.log`；
  checkpoint：`repos/grad_nav/examples/logs/DroneVLAOrbitEnv/gradnav_MoE/sunny_baseball_field/09-26-2026-17-05-22/`
- wandb **離線**（本機未登入；啟動前等了 10 分鐘沒偵測到登入）。登入後補上傳：
  `~/anaconda3/envs/droneenv/bin/python -m wandb sync repos/grad_nav/examples/logs/DroneVLAOrbitEnv/wandb/offline-run-20260926_170537-f4v6ul0h`
- 18:25 使用者在本機登入 wandb 後，改用 `wandb beta sync --live`（wandb 0.25 的 beta 功能，紀錄還在寫就同步）
  即時上傳，不必重跑：在 `repos/grad_nav/examples/logs/DroneVLAOrbitEnv/` 執行
  `setsid nohup ~/anaconda3/envs/droneenv/bin/python -m wandb beta sync --live wandb/offline-run-20260926_170537-f4v6ul0h > wandb_live_sync_f4v6ul0h.log 2>&1 &`
  （PID 24219）。run `f4v6ul0h` 改名「v2 正式訓練（本機 5070 Ti，2026-09-26 17:05）」：
  wandb 專案（未公開）的 run `f4v6ul0h`。
  已用 API 確認伺服器收到 90 筆、15 項 `reward/*`
- 前 2 輪 74、53 fps（與 128 台測速相同）；實際前 93 輪平均約 51 秒／輪，比估計快
- 早期觀察（第 90 輪，只跑了 9%）：回合長度 452 步（v1 同輪 139）；progress −0.16 → +0.68 → **+1.76**（第 30／60／90 輪，
  滿分 +2）；obst ≈ 0（地面漏洞確實關掉）；height −0.004（高度誤差約 5 cm，沒貼低）。**要觀察**：look −0.69 → −0.82 →
  −1.06（約平均偏 50°，v1 最後 7.8°）、radius 約 −1.7 ～ −2.3（半徑誤差約 0.9 m）。先學會往前繞、還沒學好邊繞邊對準；
  若到第 300 輪左右 look／radius 仍沒往 0 走，考慮加重 look 權重
- 22:26 第 422 輪（約 48 秒／輪，預計 9/27 06:00 左右跑完）：**look 在第 230 輪左右收斂到接近 0**（第 422 輪 −0.045，
  約平均偏 10°；第 395 輪附近有一次掉到 −0.8 又回來）；radius −0.25（約 35 cm）；progress +1.88（約 0.47 m/s）；
  height −0.004（約 5 cm）；obst 0；回合長度 688／700。第 90 輪的「先學繞、還沒學對準」已自行改善，不用改權重。
  曲線：`notes/eval_sunny_baseball_field/training_curve_v2_local{,_terms}.png`。訓練中的數字含探索雜訊與重置，
  和 §7 的確定性評估不能直接比，要等跑完用 `tools/eval_orbit_policy.py --cfg ...v2.yaml` 評估
- 看曲線：`python tools/plot_training_curve.py repos/grad_nav/examples/logs/DroneVLAOrbitEnv/train_20260926_170517.log --out /tmp/v2.png`

#### pro_6000（中止）

- 指令：`~/drone/tools/train_orbit.sh examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml`（PID 1444070）
- 紀錄檔：pro_6000 `~/drone/repos/grad_nav/examples/logs/DroneVLAOrbitEnv/train_20260926_154501.log`；
  checkpoint：`.../gradnav_MoE/sunny_baseball_field/09-26-2026-15-45-06/`
- wandb 即時上傳（2026-09-26 起在 pro_6000 登入；本機未登入）：專案
  `TaskAwareMoEActor-drone_vla_orbit-sunny_baseball_field`（未公開），
  v2 run `918hautg`（先改名「v2 進度獎勵+去地面+無yaw觀測」，中止後再改成上面的「試跑…中止」），v1 的離線紀錄同日 `wandb sync` 上傳為
  run `judkr64x`（改名「v1 第一次訓練 (2026-09-21)」，只有 `actor loss` = 總分取負號與回合長度，沒有逐項）。
  注意 v2 多了進度項（完美繞圈每步 +2），**兩版的總分不能直接比**，要比回合長度與訓練後的評估指標
- **速度：pro_6000 的 GPU 同時有別人的訓練**（另一位使用者的 Jupyter，SM 約 40–60%），
  前 17 輪約 166 秒／輪（v1 GPU 空著時前幾輪約 55 秒、全程平均 34 秒）。依 v1 的前後期比例推算全程約 26–33 小時。
  使用者選擇繼續共用。對照：本機 5070 Ti、128 台實測前幾輪約 77 秒／輪（GPU 記憶體峰值 5.4 GB），推算全程約 13–14 小時
- 同一台 GPU 上 v1／v2 程式本身速度相同（本機 16 台 × 3 輪：65.1 s 對 63.3 s；避障計算 0.56 → 0.40 s，點變少）
- 看進度：紀錄檔裡 critic 的進度用 `\r` 覆寫同一行，`grep -c "^iter"` 會漏數；用
  `tr '\r' '\n' < <紀錄檔> | grep -c "^iter"`，或 `tools/plot_training_curve.py`（Python 的 splitlines 會切 `\r`）

### 10.6 v2 訓練完成與評估（2026-09-27）

本機 9/26 17:05 → 9/27 05:31 跑完 1000 輪（約 12.4 小時，平均約 45 秒／輪）。最後一輪回合長度 700.0、回合總分 6385；
`best_policy.pt`（05:21，最高分 6392）、`final_policy.pt`、每 50 輪一份 `policy_iter*.pt`，在
`repos/grad_nav/examples/logs/DroneVLAOrbitEnv/gradnav_MoE/sunny_baseball_field/09-26-2026-17-05-22/`。
wandb 同步完成（`Finished syncing`）。

評估（`tools/eval_orbit_policy.py --ckpt .../final_policy.pt --cfg examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml --dr --stochastic-init --tag v2_final_policy`，
與 §7 的 v1 評估同條件：16 台、質量推力隨機化 + 起點擾動；結果 `notes/eval_sunny_baseball_field/policy_eval_v2_final_policy_v2_dr_init.{png,json}`）：

數字一律是「16 台平均（16 台的最小–最大）」，直接由兩份評估 JSON 算出（2026-09-28 更正：原本這張表的 v1 抄自 §7
的「順／逆時針兩組各自的平均」、v2 卻是逐台範圍，兩種統計混在一起；半徑誤差尤其誤導——兩版其實差不多）：

| 指標 | v1 `final_policy.pt`（§7） | **v2 `final_policy.pt`** | 手寫控制器 |
|---|---|---|---|
| 撐滿 700 步 | 16/16 | 16/16 | 16/16 |
| 方向正確 | 16/16 | 16/16 | 16/16 |
| 35 秒內繞滿一圈 | **0/16** | **16/16（平均 24.9 s）** | 16/16（31.7 s） |
| 35 秒繞了 | 165°（33–279°） | 508°（497–519°，約 1.4 圈） | 398°（393–403°） |
| 繞行速度 | 0.23 m/s（0.09–0.35） | 0.60 m/s（0.58–0.62；目標 0.5） | 0.51 m/s |
| 半徑 RMS 誤差 | 22.9 cm（11–38） | 19.8 cm（13–27） | 1.7 cm |
| 半徑平均偏差 | −3.0 cm（有內有外） | **−14.5 cm（穩定偏內）** | +0.2 cm |
| 高度 RMS 誤差 | 14.9 cm（12–17） | 4.7 cm（3–6） | 1.5 cm |
| 高度平均偏差 | −14.7 cm | −4.4 cm | +0.0 cm |
| 機頭偏離箱子（平均） | 7.9°（4.3–14.3） | 3.2°（2.0–4.1；單步最大 18°，起飛初期） | 0.1° |
| 避障觸發比例 | 94%（84–100%） | 0% | 3%（0–7%） |

- **四元數在 0° 卡住的問題解決**：16 台都繞了 497° 以上，每一台都至少穿過 0°（箱子正東）一次
- **繞得比目標快約 20%**（0.6 m/s，一圈約 25 s；個別瞬間到 1.0 m/s）：進度項在 0.5 m/s 截頂，超速只剩 track 的平方
  懲罰（0.6 m/s 只扣 0.02），低於目標卻每 1 m/s 少 4 分，加上動作雜訊，偏快比較划算。機頭轉速約 0.25 rad/s
  （模擬上限 0.5）。若要準確 0.5 m/s：加重 track、或把截頂點調低，需重新訓練
- 半徑穩定偏內 14.5 cm，原因未查
- 每步獎勵拆解：存活 +8、繞圈進度 +1.964、垂直加速度 −0.184、track −0.163、動作大小 −0.082、半徑 −0.081、其他都小於 0.04；
  v1 的垂直加速度 −0.345（上下抖）也減半

### 10.7 部署到 Jetson（2026-09-29 完成）

v2 的 policy 觀測不同，部署端一起改（`deploy/orbit_policy/`，細節見其 `README.md`，操作見新的 `USAGE.md`）：

- **觀測格式跟著部署包走**：`export_bundle.py` 把 `obs_frame`（v2 = `heading`）寫進 `weights.pt` 的 meta，
  `orbit_runtime.py` 依它組觀測（沒有這個鍵 = v1 `world`），呼叫端不能選。`--cfg` 改成必填，而且會比對 checkpoint 旁訓練時存的
  `cfg.yaml`，`env_hyper` 不一致就停下（實測：拿 v1 設定匯出 v2 checkpoint 被擋下）。`cfg.yaml` 夾著 `!!python/object/apply:torch.device`，
  用只略過 python 標籤的 YAML loader 讀
- `orbit_geometry.py` 新增 `tilt_quat()`、`heading_frame_vel()`：與訓練環境逐式比對差 < 5e-7；用 ENU 或場景座標算結果相同（< 1e-15），
  所以 v2 **不需要把 PX4 yaw 對齊場景**（`yaw_offset` 只剩紀錄用途；箱子中心仍由起點機頭方向算，機頭仍要對準箱子）
- **反向檢查**：v2 權重故意配 v1 觀測，觀測差 1.8、送飛控的角速度差 0.59 rad/s——配錯不會報錯，但比對抓得出來
- 桌機 `bundle/` = v2，原本的 v1 改名 `bundle_v1/`；`.gitignore` 改成 `deploy/**/bundle*/`（原本只擋 `bundle/`，`bundle_v1/` 會被存進 git）
- 啟動檔新增 `bundle_dir` 參數（`bundle_dir:=bundle_v1` 換回 v1）；飛行程式與 `parity_check.py` 會印出部署包的觀測格式

驗證：

| 項目 | 桌機（RTX 5070 Ti） | Jetson（Orin Nano Super） |
|---|---|---|
| `parity_check.py`（v2） | PASS，指令差 2.7e-6 | PASS，指令差 4.35e-6；一般步 18.2 ms、含 CLIP 84.4 ms |
| `parity_check.py`（`bundle_v1/`，新 runtime） | PASS | — |
| 座標換算（含 v2 新增 6 項）、CLIP 背景執行緒、policy 子行程 | 全過 | 全過；子行程來回中位數 32.6 ms |
| 假 PX4 任務 28 個情境 | —（桌機沒有 `~/drone_ws_jeremy/src`） | 28/28 |
| `real_shadow`、`real_active`（真 v2 policy） | — | 都通過；`real_active` 假相機只有漸層圖，policy 下降 −0.82 m/s → 安全機制降落（驗證的是安全機制） |
| 記憶體（使用者 VS Code 遠端連著，約 0.7 GB） | — | parity 最多用 2.75 GB；真 policy 任務最多 2.9 GB、剩 4.4 GB（不含 MAVROS、相機驅動） |

Jetson 上備份標籤 `ORBITV2-20260929-211155`（9 個檔），`~/drone_ws_jeremy/CLAUDE.md` 已加一節（備份 `CLAUDE.md.bak-ORBITV2-20260929-222937`）。
Jetson 的 IP 9/29 換過一次（原本的位址被別台電腦佔用）。

**還沒做**：地面乾跑（真 MAVROS＋相機，拆槳）→ 影子模式實飛 → 拆槳測試（指令正負號、推力換算）→ `policy_mode:=active`。
知識庫（`wiki/howto/offboard-flight-procedure.md`、`log.md`）的記錄要問使用者；Jetson 沒有 tmux（要裝需問）。
