# drone-3dgs-nav：用手機影片建 3D 場景，訓練並部署無人機的 VLA 飛行控制

> English: the detailed scene-building guide is in [README.en.md](README.en.md); the simulator inference guide is in [orbit_policy/README.md](orbit_policy/README.md).

這個 repo 收錄一套從頭到尾的流程：

1. **建場景**：用手機拍一段影片，重建出**公制尺度**（場景裡的 1 單位就是 1 公尺）的 3D Gaussian Splatting 場景。3D Gaussian Splatting（簡稱 3DGS）用大量的 3D 小色塊表示一個場景，可以很快畫出任何視角的影像。
2. **訓練**：在這個場景裡，用 GRaD-Nav++ 的可微分強化學習，訓練一個 VLA（Vision-Language-Action）模型。VLA 模型看相機畫面、照文字指令輸出飛行動作。這裡的任務是依指令「順時針」或「逆時針」繞著一疊箱子飛。
3. **部署**：把模型放到無人機的機載電腦上，在真實場地飛行。

**實飛狀態：已完成戶外飛行驗證（2026 年 10 月，模型 v4）。**

使用的硬體：Holybro Pixhawk 6X 飛控（PX4 v1.17）、NVIDIA Jetson Orin Nano Super 機載電腦、Orbbec Gemini 2 相機（使用 640×360 彩色影像）。

<img src="orbit_policy/figures/sim_top_view.png" width="49%"> <img src="orbit_policy/figures/sim_onboard_camera.png" width="49%">

*左：模擬器裡的兩趟飛行（俯視）。右：模型看到的畫面（256×144）。*

---

## 流程與檔案位置

| 步驟 | 做什麼 | 主要檔案 | 說明文件 |
|---|---|---|---|
| 1. 拍攝 | 準備 ArUco 尺度標記（印出來放在場景裡、用來定尺度的黑白方塊）、手機錄影、相機內參 | `tools/make_aruco.py`、`tools/calibrate_camera.py`、`tools/preflight_capture.py`、`configs/camera/`、`configs/captures/` | `README.en.md` 第 4 節、`notes/03`、`notes/04`、`notes/08` |
| 2. 建場景 | 影片 → 3DGS 場景 → 驗證尺度 → 匯出點雲 | `tools/run_pipeline.sh`、`tools/build_gsplat.py`、`tools/verify_scale.py`、`tools/export_pointcloud.py`、`tools/prepare_pointcloud.py`、`configs/sousvide/` | `README.en.md` 第 4～6 節、`scenes/*/README.md`、`notes/05-06`、`notes/07`、`notes/09` |
| 3. 訓練 | 在 3DGS 場景裡訓練繞箱子的 VLA 模型 | `configs/grad_nav/grad_nav_simulator_v4.patch`、`configs/grad_nav/grad_nav_training_v4.patch`、`tools/train_orbit.sh`、`tools/check_orbit_env.py`、`tools/plot_training_curve.py` | 本文「訓練」一節、`configs/grad_nav/README.md`、`notes/10`～`notes/12` |
| 4. 驗收與打包 | 挑存檔、壓力測試、做成部署包 | `tools/orbit_v4_probe.py`、`tools/orbit_v3_accept.py`、`deploy/orbit_policy/export_bundle.py` | `notes/11`、`notes/12` |
| 5. 推論：模擬器 | 在 3DGS 模擬器裡閉迴路飛行、核對權重 | `orbit_policy/run_in_sim.py`、`orbit_policy/parity_check.py`、`orbit_policy/orbit_runtime.py` | `orbit_policy/README.md`（英文） |
| 6. 推論：實機 | 機上飛行程式、飛手接手與安全機制、離線測試 | `deploy/orbit_policy/`、`deploy/ros2_ws/src/`、`configs/drone/` | `deploy/orbit_policy/USAGE.md`（操作步驟）、`deploy/orbit_policy/README.md`（技術細節） |

`notes/` 是逐章的實作紀錄：`00`～`07` 是英文，`08`～`12` 是中文。紀錄裡寫了每個和原作者不同的地方，以及為什麼要改。

---

## 下載：權重、訓練存檔、場景

大檔案不放在 git 裡，放在 GitHub 的 Release（附在 repo 旁邊、專門放大檔案的下載頁）：

| 內容 | Release | 檔案 | 大小 |
|---|---|---|---|
| v4 部署包（實飛用的版本） | [`orbit-policy-v4`](https://github.com/JeremyHo1123/drone-3dgs-nav/releases/tag/orbit-policy-v4) | `weights.pt`、`reference.pt` | 15 MB、38 MB |
| v2 部署包（對照組：訓練時沒有延遲模型） | [`orbit-policy-v2`](https://github.com/JeremyHo1123/drone-3dgs-nav/releases/tag/orbit-policy-v2) | `weights.pt`、`reference.pt` | 15 MB、38 MB |
| 訓練存檔 v2、v3、v4（可以接著訓練） | [`orbit-policy-training-checkpoints`](https://github.com/JeremyHo1123/drone-3dgs-nav/releases/tag/orbit-policy-training-checkpoints) | `v2_final_policy.pt`、`v3_policy_iter150.pt`、`v4_policy_iter225.pt` | 各約 21 MB |
| 陽光棒球場的 3DGS 場景（VLA 訓練與模擬用） | [`sunny_baseball_field-v1`](https://github.com/JeremyHo1123/drone-3dgs-nav/releases/tag/sunny_baseball_field-v1) | `step-000029999.ckpt` | 1.38 GB |
| scene04 戶外廣場的 3DGS 場景（範例） | [`scene04-v1`](https://github.com/JeremyHo1123/drone-3dgs-nav/releases/tag/scene04-v1) | `step-000029999.ckpt` | 1.83 GB |
| 原作者程式的快照（grad_nav、SousVide／FiGS／hloc，備份用） | [`upstream-snapshot-20261215`](https://github.com/JeremyHo1123/drone-3dgs-nav/releases/tag/upstream-snapshot-20261215) | `grad_nav_95218ab.tar.gz`、`SousVide_a2400aa_FiGS_11ad36c_hloc_e334220.tar.gz` | 0.7 MB、22.6 MB |

- `weights.pt` 是模型的權重，也就是模型訓練完學到的數字。
- `reference.pt` 是核對檔：訓練環境事先算好的標準答案。`parity_check.py` 用它確認推論程式算出一模一樣的指令。
- 訓練存檔是訓練過程中存下的完整狀態，可以從這裡接著訓練。v4 的部署包就是用 `v4_policy_iter225.pt` 做的。

sha256 指紋是由檔案內容算出來的一串編碼，內容差一個位元，指紋就完全不同。下載後可以用 `sha256sum` 核對：

```
11a49b6297d86720aac0ff2155a7819816c6fedfd5c623a081190f21769637f2  orbit-policy-v4/weights.pt
781404bcd1769242acb3e61764821cad52e902f40935e1020d85ac5b71b4ba44  orbit-policy-v4/reference.pt
f5c13ad40b884704e572d7c4047c9faa7ba8bd6128f0b08d4deda66bc75225fd  orbit-policy-v2/weights.pt
4d227569c2c36c10cc5ea3808c066fd219e8e077676b64ea63fbdc66052b53b3  orbit-policy-v2/reference.pt
8fc440b8df443337536af18bddc0edf736f378937f05eb1981b077361c33aa77  orbit-policy-training-checkpoints/v2_final_policy.pt
f83b7f68e3529cb97722d4e5bb87b32d49b04862dab874061459954bb570406a  orbit-policy-training-checkpoints/v3_policy_iter150.pt
17a1f1a731040d0f56514a63517dae413f7999bc705690ea5574952ac95e3cbd  orbit-policy-training-checkpoints/v4_policy_iter225.pt
0b8eda0ec68c2eb3f888c11373e1f2bf9ae2a3446236a15ef56438c564a71a5c  sunny_baseball_field-v1/step-000029999.ckpt
ff5b1de2195a98770d84a18b154f2a755404fc0316f0fa90a7e361fd203e1d3a  scene04-v1/step-000029999.ckpt
6f68c65da1e6431b165ad378df5d4a4a691430abd85965f1368060164a918de8  upstream-snapshot-20261215/grad_nav_95218ab.tar.gz
8b7c626a2d02b2eb7f11bcf9f91642f2d8dec9ae32287d83bea9903081e2ae76  upstream-snapshot-20261215/SousVide_a2400aa_FiGS_11ad36c_hloc_e334220.tar.gz
```

**關於資料集**：這個方法用強化學習訓練。模型在模擬器裡自己試飛，靠獎勵分數學會飛，不需要人飛的示範資料。訓練時用到的資料只有兩樣：3DGS 場景（上表），以及從場景匯出的稠密點雲（`scenes/*/` 裡的 `*_dense.ply`，用 `tools/prepare_pointcloud.py` 整理成障礙物點雲）。手機的原始影片沒有公開。

---

## 開始之前：下載原作者的程式

本 repo 只放本計畫寫的程式，以及 patch 檔。patch 是一種文字檔，記錄「我們在原作者的程式裡改了哪些行」。建場景、訓練、在模擬器裡飛，都要先下載原作者的程式、切到指定版本、再套上 patch：

```bash
git clone https://github.com/JeremyHo1123/drone-3dgs-nav.git ~/drone
cd ~/drone && mkdir -p repos

# GRaD-Nav++（訓練與模擬器）：版本 95218ab，依序套上兩份 patch
git clone https://github.com/Qianzhong-Chen/grad_nav.git repos/grad_nav
git -C repos/grad_nav checkout 95218ab
git -C repos/grad_nav apply --whitespace=nowarn ../../configs/grad_nav/grad_nav_simulator_v4.patch
git -C repos/grad_nav apply --whitespace=nowarn ../../configs/grad_nav/grad_nav_training_v4.patch

# SousVide／FiGS（建場景）：版本 a2400aa（其中 FiGS 是 11ad36c、Hierarchical-Localization 是 e334220）
git clone --recursive https://github.com/StanfordMSL/SousVide.git repos/SousVide
git -C repos/SousVide checkout a2400aa
git -C repos/SousVide submodule update --init --recursive
git -C repos/SousVide/FiGS/Hierarchical-Localization apply ../../../../configs/sousvide/hierarchical_localization.patch

# 確認三份 patch 都真的套上了：三行都要印出結果，沒有印出就表示那一份沒套上
grep -n "DroneVLAOrbitEnv" repos/grad_nav/envs/__init__.py
grep -n "def restart_envs" repos/grad_nav/algorithms/gradnav_vla_moe.py
grep -n "PATCH(drone-3dgs-nav)" repos/SousVide/FiGS/Hierarchical-Localization/hloc/reconstruction.py
```

哪些事需要原作者的程式：

| 要做的事 | 需要 grad_nav | 需要 SousVide |
|---|---|---|
| 在無人機上飛（機上推論） | 不用 | 不用 |
| 核對權重（`parity_check.py`） | 不用 | 不用 |
| 在模擬器裡飛（`run_in_sim.py`） | 要 | 不用 |
| 訓練、驗收、打包 | 要 | 不用 |
| 用新的影片建場景 | 不用 | 要 |

在無人機上飛不需要原作者的程式，因為推論用到的模型程式已經複製一份在 `orbit_policy/gradnav_models/` 和 `deploy/orbit_policy/gradnav_models/`。

**萬一原作者的 repo 無法下載**：改用 Release [`upstream-snapshot-20261215`](https://github.com/JeremyHo1123/drone-3dgs-nav/releases/tag/upstream-snapshot-20261215) 的快照。

```bash
cd ~/drone/repos
tar -xzf grad_nav_95218ab.tar.gz
tar -xzf SousVide_a2400aa_FiGS_11ad36c_hloc_e334220.tar.gz
# 一定要先 git init：~/drone 本身是 git repo，不先 init 的話，git apply 會顯示成功但什麼都沒改
git -C grad_nav init -q
git -C SousVide/FiGS/Hierarchical-Localization init -q
cd ~/drone
# 接著執行上面的三行 git apply（跳過 git clone、checkout、submodule 那幾行），再用三行 grep 確認
```

快照沒有放 Hierarchical-Localization 的 `third_party/`。用新的影片建場景時，要另外下載其中的 SuperGluePretrainedNetwork，指令寫在那個 Release 的說明裡。

注意事項：

- **請把本 repo 放在 `~/drone`**。訓練和驗收工具預設在 `~/drone/repos/grad_nav` 找 grad_nav。只有 `tools/test_command_latency.py` 第 21 行寫死 `/home/jeremy/drone/repos/grad_nav`，使用前請改成自己的路徑。
- Python 環境（CUDA 12.8 以上、PyTorch cu128、gsplat 1.4.0）的安裝步驟在 `README.en.md` 第 1 節，第 3 節是檢查環境的指令。`tools/train_orbit.sh` 預設用 `~/anaconda3/envs/droneenv/bin/python`。
- 不需要編譯 acados。acados 是 SousVide 用來產生模仿學習資料的求解器，本計畫走強化學習，用不到它。

---

## 建場景（步驟 1、2）

詳細步驟在英文的 [README.en.md](README.en.md) 第 4 節以後，以及 `notes/00`～`notes/09`。要點：

- **場景必須是公制尺度。** 尺度錯了，動力學、避障距離、獎勵全部跟著錯，而且程式不會報錯，只會表現變差。每個場景都要拿捲尺量過的物體核對。本 repo 的兩個場景誤差都在 1% 以內，見 `scenes/*/README.md`。
- 一次跑完整條管線：`tools/run_pipeline.sh`（用法寫在檔案開頭）。
- 只想用現成的場景：下載上面的 3DGS Release，照 `scenes/sunny_baseball_field/README.md` 擺好資料夾。

---

## 訓練（步驟 3、4）

GRaD-Nav++ 用可微分強化學習：128 架模擬無人機在同一張顯示卡上同時飛，獎勵的梯度直接傳回模型。實飛的 v4 是分三段訓練出來的：

| 版本 | 設定檔（在 `repos/grad_nav/` 底下） | 從哪裡開始 | 這一段加了什麼 |
|---|---|---|---|
| v2 | `examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml` | 從頭訓練 | 繞箱子任務、前進獎勵 |
| v3 | `examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v3_latency.yaml` | 接著 v2 的 `final_policy.pt` | 真機的指令延遲與馬達反應。v2 在真機上會上下振盪，原因就是訓練時沒有延遲 |
| v4 | `examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v4_integrator.yaml` | 接著 v3 第 150 輪的存檔 | 高度積分器（把高度誤差累加起來修正推力），以及和機上程式一致的回合開頭。部署的是第 225 輪 |

訓練前要先準備兩樣東西，patch 裡沒有：

1. **障礙物點雲**：用 `tools/prepare_pointcloud.py` 產生，指令在 `notes/10` 第 4 節。輸出放到 `repos/grad_nav/envs/assets/point_cloud/sunny_baseball_field.ply`。
2. **場景資料**：在 `repos/grad_nav/envs/assets/gs_data/` 建立指向 3DGS 場景資料夾的捷徑（symlink），做法在 `orbit_policy/README.md` 的「Run it in the simulator」。

啟動訓練（在背景執行，紀錄檔的位置會印出來）：

```bash
# v2：從頭訓練
~/drone/tools/train_orbit.sh examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml

# v4：接著 v3 的存檔訓練（ORBIT_CKPT 可以用 Release 裡的 v3_policy_iter150.pt）
ORBIT_LOGROOT=examples/logs/DroneVLAOrbitEnv_v4_integrator \
ORBIT_CKPT=<v3 的存檔.pt> \
  ~/drone/tools/train_orbit.sh examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v4_integrator.yaml
```

訓練完以後：

- 畫訓練曲線：`tools/plot_training_curve.py <紀錄檔> --out <png>`
- 挑存檔、做壓力測試：`tools/orbit_v4_probe.py`、`tools/orbit_v3_accept.py`，做法在 `notes/12` 第 7、8 節
- 做成部署包：`deploy/orbit_policy/export_bundle.py`（用法寫在檔案開頭），做完用 `parity_check.py` 核對

---

## 推論：在模擬器裡飛（步驟 5）

完整說明在英文的 [orbit_policy/README.md](orbit_policy/README.md)。最短的檢查：

```bash
gh release download orbit-policy-v4 -R JeremyHo1123/drone-3dgs-nav --dir orbit_policy/bundle_v4
(cd orbit_policy && python parity_check.py --bundle bundle_v4)       # 不需要模擬器；印出 PASS 就對了
python orbit_policy/run_in_sim.py --bundle orbit_policy/bundle_v4    # 需要 grad_nav 和場景
```

沒有 GitHub 的指令列工具 `gh` 的話，直接從上面的 Release 網頁下載 `weights.pt`、`reference.pt`，放進 `orbit_policy/bundle_v4/`。

---

## 推論：在無人機上飛（步驟 6）

**真機飛行有危險。請先完整讀過 [deploy/orbit_policy/USAGE.md](deploy/orbit_policy/USAGE.md)，並由飛手全程監看，隨時可以用遙控器接手。**

| 檔案 | 是什麼 |
|---|---|
| `deploy/orbit_policy/orbit_flight_node.py` | 機上飛行主程式：起飛、判斷能不能把控制權交給模型、讓模型飛、飛行中監控，出問題時交還飛手或降落 |
| `deploy/orbit_policy/orbit_flight.launch.py` | 啟動檔：一起啟動 MAVROS、感測器讀取程式和飛行主程式 |
| `deploy/orbit_policy/orbit_runtime.py`、`policy_worker.py`、`gradnav_models/` | 模型推論。推論在另一個行程（process）裡跑，卡住時不會拖住主程式 |
| `deploy/orbit_policy/setup_jetson_env.sh`、`jetson_install_v4.sh` | 在 Jetson 上建立專用的 Python 環境、安裝部署包 |
| `deploy/orbit_policy/test/` | 離線測試：用假的飛控跑完整的飛行流程，不需要無人機 |
| `deploy/ros2_ws/src/takeoff_land/`、`deploy/ros2_ws/src/takeoff_land_barometer/` | 起降、飛手接手、起飛前檢查的 ROS 2 套件。來自[避障專案](https://github.com/Michael-BJ/Flight_autonomous_drone)，經原作者同意收錄，含本計畫的修改 |
| `configs/drone/` | 機體參數、相機內參、PX4 參數 |

ROS 2 是機器人程式之間傳資料的框架，這裡用 Humble 版。MAVROS 是讓 ROS 2 程式和 PX4 飛控溝通的程式。

`deploy/` 裡的機上程式，和 2026 年 10 月實飛時 Jetson 上的檔案相同（核對方法見最後一節）。在 Jetson 上的資料夾擺法照 `USAGE.md`：

```bash
mkdir -p ~/drone_ws_jeremy/src
cp -r deploy/orbit_policy ~/drone_ws_jeremy/orbit_policy
cp -r deploy/ros2_ws/src/takeoff_land deploy/ros2_ws/src/takeoff_land_barometer ~/drone_ws_jeremy/src/
cd ~/drone_ws_jeremy && source /opt/ros/humble/setup.bash && colcon build --base-paths src --packages-select takeoff_land takeoff_land_barometer
bash ~/drone_ws_jeremy/orbit_policy/setup_jetson_env.sh
```

機上版的推論程式只從部署包裡讀 CLIP 模型，不會自己上網下載。CLIP 是 OpenAI 公開的看圖模型，這個模型用它理解相機畫面。所以 Release 下載的部署包要先補上 CLIP：

```bash
cd ~/drone_ws_jeremy/orbit_policy
# 1. 把 Release 的 weights.pt、reference.pt 放進 bundle_v4/
# 2. 下載 CLIP 的三個檔。model.safetensors 不在 Hugging Face 的主版本，只在 5ef227a7 這個版本裡
python - <<'EOF'
from huggingface_hub import hf_hub_download
d = "bundle_v4/clip-vit-base-patch16"
for f in ("config.json", "preprocessor_config.json"):
    hf_hub_download("openai/clip-vit-base-patch16", f, local_dir=d)
hf_hub_download("openai/clip-vit-base-patch16", "model.safetensors",
                revision="5ef227a78de3f75873f373246dac80def63b0003", local_dir=d)
EOF
# 3. 核對：印出 PASS 才可以飛
python parity_check.py --bundle bundle_v4
```

下載後的 sha256 應該是：

```
846bf12e84b91c2a65b44833a915241443b39356f1000ac1345c61d7bf8a209e  bundle_v4/clip-vit-base-patch16/model.safetensors
eaf1c9089a8553c913d27ea66407f8bfc2be9989c80c9f331ddb3d63d4c5e8ad  bundle_v4/clip-vit-base-patch16/config.json
910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd  bundle_v4/clip-vit-base-patch16/preprocessor_config.json
```

---

## 授權

| 部分 | 授權 |
|---|---|
| 本計畫自己寫的程式與文件 | 著作權屬於作者 |
| 由 grad_nav 衍生的部分：`orbit_policy/gradnav_models/`、`deploy/orbit_policy/gradnav_models/`、`configs/grad_nav/` 的兩份 patch、所有權重與訓練存檔 | grad_nav 的 **NVIDIA Source Code License**：只能非商業使用（研究或評估）。全文見 [orbit_policy/LICENSE-grad_nav.md](orbit_policy/LICENSE-grad_nav.md) |
| `configs/sousvide/hierarchical_localization.patch` | 修改的是 SousVide 引用的 Hierarchical-Localization，依該專案的授權 |
| `deploy/ros2_ws/src/takeoff_land*` | 來自避障專案，經原作者同意收錄 |
| CLIP 模型 | 從 Hugging Face 下載，依其授權 |

---

## 驗證紀錄（2026-12-15）

在訓練主機上開一個乾淨的資料夾，照本文的步驟重做一次：

| 檢查 | 結果 |
|---|---|
| 原作者的 grad_nav `95218ab` 依序套上兩份 patch | 成功。訓練 patch 的 7 個檔，和當初訓練用的檔案逐位元組相同。模擬環境 patch 的 12 個檔程式結構相同，只差註解與錯誤訊息的語言（中文改成英文） |
| 從 Release 下載 v4 權重 | sha256 相符 |
| `orbit_policy/parity_check.py`（模擬器用的版本） | PASS |
| `deploy/orbit_policy/parity_check.py`（機上版，照上一節補上 CLIP） | PASS。下載的 CLIP 三個檔，和實飛時部署包裡的檔案 sha256 相同 |
| `orbit_policy/run_in_sim.py` 飛 200 步 | 正常。推論程式和模擬器算出的指令，最大只差 3.8e-09 |
| 用 v4 的設定檔從頭訓練 8 分鐘 | 正常開始訓練，跑完 9 輪，損失持續下降 |
| `deploy/` 和 2026 年 10 月實飛時 Jetson 上的檔案比對（用交機前在 Jetson 上算的 sha256） | 59 個檔逐位元組相同，包含飛行主程式、啟動檔、推論程式、離線測試和兩個 ROS 2 套件。不同的 3 個：`USAGE.md`、`README.md`（拿掉了 IP 等個人資料）、`export_bundle.py`（預設路徑改成 `~/drone`；這支在訓練主機上執行，不在機上執行） |

這次沒有重做的事：

- 完整訓練一次（要好幾個小時）。
- 從手機影片完整重建一次場景。模擬器測試用的是訓練主機上現有的場景檔，沒有重新下載 Release 上的場景。
- 機上程式的離線測試（需要 ROS 2 環境），以及在無人機上重新飛行。
