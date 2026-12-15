# 繞箱子 policy 使用說明（v2，2026-09-29；2026-10-01 改成程式自己起飛；2026-10-19 改成程式自己解鎖；2026-10-30 預設改成 v4）

這份說明給**用筆電 VS Code 連到 Jetson、到現場讓無人機繞箱子一圈**的人看。
技術細節（觀測怎麼組、指令怎麼換算、安全機制的完整清單）在同一個資料夾的 `README.md`。

---

## 0. 先知道的四件事

1. **Jetson 上現在預設是 v4 模型**（`bundle_v4/` 資料夾，2026-10-29 訓練，2026-10-30 部署）。
   v4 在訓練模擬器裡加了真機的指令延遲與馬達反應，並加了「高度積分器」：推力會依「目標高度 − 現在高度」慢慢多給或少給一點，
   消除固定的高度偏差（機體輕重、電池電壓下降都會造成）。啟動參數 `thrust_exponent` 預設已改成 **1.3**（v4 用 1.3 訓練）；
   給錯值時程式在地上載入模型那一步就會拒絕並停下（第 5.3 節第 1 步）。
   v2 保留在 `bundle/`（**2026-10-19 實飛上下振盪，不要再用**），第一版 v1 在 `bundle_v1/`。紀錄：`notes/12-orbit-v4-height-integrator.md`。
2. **v4 還沒在真機上飛過。** 模擬中（加真機延遲，延遲 30～130 ms、馬達反應最慢 180 ms 都測過）16 台都在約 28 秒內繞完一圈，
   上下速度 97% 以上的時間在 ±0.3 m/s 內，高度誤差約 3 cm。
   2026-10-01 第一次試影子模式，5 次都沒接手（高度不在接手高度帶、GPS 在地上就飄造成「離起點太遠」等），之後改成下面第 3 點的做法。
   真機要照這個順序，一步過了才做下一步：
   **地面乾跑 → 拆槳測試自動起飛 → 影子模式實飛 → 拆槳測試旋轉指令 → 實飛模式**（第 5～8 節）。
3. **起飛：程式自己解鎖、自己起飛（2026-10-19 起，影子和實飛模式都是）。** 你只要把 SwG 放在 **Offboard**、
   **油門放中間**：程式做完地上的自我檢查，看到開關在 Offboard 就**直接解鎖（沒有倒數）**，用位置指令起飛到 0.75 m、
   停穩，再做接手檢查（第 5.4 節）。SwD 不用動。整個程式只解鎖一次。
   **油門一定要在程式解鎖「之前」放到中間**：解鎖後搖桿一動（包括油門），PX4 就當成你要接手，切到 Position，程式結束。
   油門在中間的好處：你撥 Position 接手時，飛機會停在當下的高度懸停；油門在最低的話會往下降。
   模型只學過「已經在圓上懸停」之後怎麼繞，所以起飛這段是程式用一般的位置控制做，不是模型。
   **降落由程式負責**：煞停 → 懸停 → 以 0.3 m/s 下降到 0.25 m → 交給 PX4 自動降落並上鎖，印出 `DONE`。
   飛行中飛手**全程不碰搖桿**，只有要中止時才撥開關。
   想用 10/01 的做法（你自己解鎖、撥 Offboard）：啟動加 `auto_arm:=false`（第 5.4 節最後）。
4. **要中止：撥遙控器，不要在終端機按 Ctrl-C。**
   - 撥 **Position**：PX4 立刻離開 Offboard，飛手直接接手飛（油門在中間就懸停）。程式約 1 秒內發現，停止送指令並**結束**；
     起飛、爬升途中撥也一樣（2026-10-19 起）。要再飛：降落、上鎖、重新啟動程式。
   - 撥 **Land**：PX4 自己降落。
   - 在繞圈中按 Ctrl-C 會直接切斷指令，PX4 會照最後一筆旋轉指令再飛最多 1 秒才開始降落，比撥遙控器差。

這台機載電腦是 **Jetson Orin Nano Super（8 GB）**，不是舊款的 Jetson Nano。記憶體 CPU 和 GPU 共用，只有 8 GB，
所以第 1.5、4.2 節有幾條「省記憶體」的規定。之後如果換成 Orin NX 16GB，環境要重建（`setup_jetson_env.sh`），所有測試也要重跑。

---

## 1. 第一次設定：筆電用 VS Code 連到 Jetson

### 1.1 筆電要裝的東西

- VS Code
- VS Code 擴充套件 **Remote - SSH**（Microsoft 出的，在擴充套件市集搜尋 `Remote - SSH`）

### 1.2 SSH 金鑰（讓連線不用每次打密碼）

筆電如果還沒有 SSH 金鑰，先產生一把（一路按 Enter 即可）：

```bash
ssh-keygen -t ed25519
```

把公鑰放到 Jetson 上（會問一次 Jetson 的密碼）。`<jetson-ip>` 換成 Jetson 當下的 IP、`<帳號>` 換成 Jetson 上的帳號：

- **Windows（PowerShell）**：
  ```powershell
  type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh <帳號>@<jetson-ip> "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys"
  ```
- **Mac／Linux**：
  ```bash
  ssh-copy-id <帳號>@<jetson-ip>
  ```

### 1.3 SSH 設定檔

在筆電的 SSH 設定檔加上這一段（Windows：`C:\Users\<你的帳號>\.ssh\config`；Mac／Linux：`~/.ssh/config`）：

```
Host jetson
    HostName <jetson-ip>
    User <帳號>
    ConnectTimeout 30
    ServerAliveInterval 10
    ServerAliveCountMax 6
```

- `ConnectTimeout 30`：Jetson 走共用 Wi-Fi，延遲有時會突然跳到幾百毫秒，逾時設短了會連不上。
- `ServerAliveInterval`：每 10 秒確認一次連線，網路短暫不穩時比較不會斷。

### 1.4 用 VS Code 連線

1. VS Code 按 `F1`（或 `Ctrl+Shift+P`），輸入 `Remote-SSH: Connect to Host`，選 `jetson`。
2. 連上後，選「開啟資料夾（Open Folder）」，輸入 **`/home/jeremy/drone_ws_jeremy/orbit_policy`**。
   **只開這個資料夾**，不要開整個家目錄：VS Code 會監看、索引整個資料夾，家目錄太大會吃記憶體。
3. 開終端機：選單「終端機 → 新增終端機」（或 `` Ctrl+` ``）。這個終端機是在 **Jetson 上**跑的。

### 1.5 VS Code 的省記憶體設定（重要）

Jetson 上的 VS Code 目前裝了這些擴充套件：Claude Code、Python、Pylance、debugpy、Python Environments、繁體中文語言包。
其中 **Pylance**（打開 Python 檔時會在背景分析程式碼）和 **Claude Code** 最吃記憶體。
2026-09-23 第一次在 Jetson 跑模型時，就是 VS Code 遠端加 Claude Code 佔了約 2 GB，導致載入模型失敗
（錯誤訊息 `NvMapMemAlloc error 12`）。

建議在這個資料夾停用這兩個：

1. 左邊點「擴充功能」圖示。
2. 找到 **Pylance**，點齒輪 → **停用（工作區）**／Disable (Workspace)。
3. 找到 **Claude Code**，同樣 **停用（工作區）**。

「工作區」的意思是只在這個資料夾停用，其他專案不受影響。

2026-09-29 實測（VS Code 連著、上面兩個沒在分析）：VS Code 伺服器約佔 0.7 GB；跑模型時最多用到 2.9 GB，還剩 4.4 GB。
這還不包含真機才會開的 MAVROS 和相機驅動，所以第 5 節的地面乾跑要**用你實際飛行時的狀態**（VS Code 開著、同樣的擴充套件）量一次。

### 1.6 IP 變了怎麼辦

Jetson 的 IP 會變（至今換過 .150、.154、.157）。連不上時：

- 在 Jetson 接螢幕鍵盤，打 `ip -br addr show wlP1p1s0`：這是 Jetson 的 Wi-Fi 網卡，它的位址就是。
  網段不一定是 192.168（用手機熱點時常見 172.20.10.x）。不要用「第一個 192.168 開頭的位址」來判斷，Jetson 還有其他網路介面。
- 或到路由器的管理頁面找名稱是 `ubuntu` 的裝置；用手機熱點時，在手機熱點的「已連線裝置」清單找 `ubuntu`。

找到後改筆電 SSH 設定檔裡的 `HostName`。

---

## 2. 每次開終端機要做的事

Jetson 開新的終端機時，會**自動進入 conda 的 base 環境**（Python 3.13），而且已經載入 ROS 2 Humble。
依用途不同，要做的設定不一樣，**兩種不要混用**：

### A. 測試用終端機（自我檢查、看紀錄）

```bash
source ~/miniconda3/bin/activate ~/drone_ws_jeremy/orbit_policy/env
cd ~/drone_ws_jeremy/orbit_policy
```

這個 `env` 是專門為這個 policy 建的環境（Python 3.10 + Jetson 版 PyTorch）。
Jetson 系統內建的 CUDA 函式庫被換成了伺服器版，**系統的 PyTorch 和其他 conda 環境都用不了 GPU**，一定要用這個。

### B. 飛行用終端機（啟動飛行程式）

```bash
conda deactivate
source /opt/ros/humble/setup.bash && source ~/drone_ws_jeremy/install/setup.bash
export ROS_LOCALHOST_ONLY=0
export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/drone_ws_jeremy/orbit_policy/fastdds_localhost_shm_10mb.xml
```

- `conda deactivate`：離開 base 環境。ROS 2 的指令要用系統的 Python 3.10，用 base 的 3.13 會出錯。
- 最後兩行（**飛行安全＋相機影像不中斷**，2026-10-06 起；以前是 `export ROS_LOCALHOST_ONLY=1`，**不要再設成 1**）：
  - 設定檔 `fastdds_localhost_shm_10mb.xml` 讓 ROS 2 只跟 Jetson 自己的程式溝通（網路傳輸只走 `127.0.0.1`），
    效果和以前的 `ROS_LOCALHOST_ONLY=1` 相同。Jetson 走共用 Wi-Fi，同一個網路上如果有別台電腦也在跑 ROS 2
    （例如桌機跑 PX4 模擬＋MAVROS），不隔開的話兩邊的 `/mavros/…` 資料可能混在一起，甚至別台的指令送到真的飛控。
    飛行需要的程式全部在 Jetson 上，隔開不影響飛行（飛控走 USB、QGC 走數傳，都不是 ROS 2）。
    2026-10-06 從桌機實測：設定檔生效時桌機看不到 Jetson 的任何主題；不隔開時看得到 `/camera/…`。
  - 設定檔同時把共享記憶體區塊（同一台電腦的程式之間傳大資料用的記憶體）從預設 512 KB 加大到 10 MB。
    預設值比一張相機影像（691,200 bytes）還小，模型在 GPU 上跑的時候，相機影像會停 0.5～2.4 秒，飛行程式就印
    `camera image stale` 煞停或拒飛。**2026-10-01、10-02 試飛相機「斷線」就是這個原因**（10-06 實驗室重現並驗證，見 README.md）。
  - 為什麼 `ROS_LOCALHOST_ONLY` 要改成 0：它是 1 的時候，ROS 2 Humble 會另外再加一組預設設定，
    每個程式同時有 512 KB 和 10 MB 兩塊共享記憶體（10-06 實測），效果不確定。
  - 啟動檔自己也會設這兩個值（找不到設定檔就拒絕啟動），所以飛行程式、MAVROS、相機的設定一定一致。
    另外開終端機用 `ros2 topic echo` 看飛行資料時，**那個終端機也要先打這兩行**：兩邊設定不同可能完全收不到資料，而且不會報錯
    （2026-09-29 在 Jetson 實測：舊設定一邊有設、一邊沒設，收到 0 筆）。
- 飛行程式本身會自動用 `env` 的 Python，**這個終端機不要啟動 `env`**。
- 用 `which python3` 確認是 `/usr/bin/python3`。如果不是，再 `conda deactivate` 一次。

---

## 3. 自我檢查（到現場前、或改過程式後做一次）

在**測試用終端機**（第 2 節 A）：

```bash
python parity_check.py
```

約 30 秒。它用訓練環境事先記下的標準答案，一步一步比對 Jetson 上算出來的數字。要看到：

```
部署包 /home/jeremy/drone_ws_jeremy/orbit_policy/bundle_v4：觀測格式 heading（v2 起），來源 10-29-2026-22-41-47/policy_iter225_reward6504.898.pt
推力換算 T_hover 0.65、thrust_exponent 1.3；高度積分器 {'k_I': 0.05, ...}；回合開頭 deploy_warm
...
PASS （門檻 0.001）
```

- **`bundle_v4`、來源 `10-29-2026-22-41-47/policy_iter225…`**：確認現在檢查的是 v4（不加參數就是檢查 `bundle_v4`；要檢查 v2 用 `--bundle bundle`）。
- **`高度積分器 {…}`、`回合開頭 deploy_warm`**：v4 的兩個新功能有讀到。
- **`PASS`**：部署程式算出來的指令（含高度積分器加的推力）和訓練環境一樣（v2：2026-09-29 實測最大差 4.4 × 10⁻⁶；v4 的數字見 notes/12）。
- 如果出現 `NvMapMemAlloc error 12` 或 `NVML ... INTERNAL ASSERT`：記憶體不夠。照第 1.5 節停用擴充套件、關掉其他程式，再跑一次。

---

## 4. 到現場之前

### 4.1 器材與場地

- 多顆充飽的 6S 電池、遙控器、筆電、捲尺（量 2.5 m）、錄影用的手機。
- **場景要和拍攝時一樣**：模型只認得 `sunny_baseball_field` 這個場景。箱子、周圍的東西不能搬動；光線太暗（低於拍攝時約 40%）會失效。
- 繞圈範圍（以箱子為中心，半徑約 1.3～3.7 m 的環）要淨空，人員遠離。
- 筆電和 Jetson 要在**同一個網路**。如果球場沒有實驗室的 Wi-Fi，出發前要先讓 Jetson 記住你到現場會用的網路（例如手機熱點）。

### 4.2 飛行時要不要開著 VS Code

| 做法 | 優點 | 缺點 |
|---|---|---|
| **VS Code 遠端（照第 1.5 節停用 Pylance、Claude Code）** | 好操作，檔案和終端機在同一個視窗 | 佔約 0.7 GB 記憶體；**要先在地面乾跑確認暖機檢查通過** |
| 純 SSH 終端機（筆電上 `ssh jetson`） | 最省記憶體 | 看檔案比較不方便 |

不管哪一種，**飛行程式都要在 tmux 裡跑**（第 5.2 節）。

tmux 是一個「讓程式在 Jetson 上繼續跑、不依賴你這條連線」的工具（2026-09-29 已安裝）。
不用 tmux 的話，Wi-Fi 一斷，你就看不到、也接不回那個終端機：飛行程式可能過一陣子（甚至幾分鐘）才被結束（效果同 Ctrl-C），
也可能一直跑下去。不管哪一種，這時要中止都只能靠遙控器。
用了 tmux，斷線只是你暫時看不到畫面，飛行程式照樣在跑；重新連上後 `tmux attach -t orbit` 就接回來了。
（飛手隨時可以撥 Position 接手，這點兩種情況都一樣。）

### 4.3 遙控器開關（RadioLink AT10II）

| 開關 | 通道 | 用途 | 開機時要在 |
|---|---|---|---|
| SwG（三段） | CH5 | 模式：Land（1065 µs）／Offboard（1499 µs，中間）／Position（1933 µs） | **Position**；準備好起飛再撥 **Offboard**（見下） |
| SwD | CH9 | 解鎖（Arm） | 未解鎖，之後都不用動（2026-10-19 起程式自己解鎖） |
| SwF | CH11 | Kill（立刻斷馬達） | 關 |
| 油門 | CH3 | 程式飛的時候 PX4 不看它；你撥 Position 接手時才有作用 | **中間**（1353 µs），程式解鎖前就放好 |

**SwG 在 Offboard 時，程式一做完自我檢查就會解鎖、起飛。** 要等人走開再起飛，就先放 Position，準備好再撥 Offboard；
一直放 Offboard 也可以，但自我檢查什麼時候做完不一定（通常 1～2 分鐘），所以啟動程式前人就要離開飛機。

油門桿的中點（懸停）沒有段落感，建議在滑軌旁做記號。PX4 在 Position 模式「不升不降」的範圍是 **1310～1396 µs**
（中間 ±10%，`MAN_DEADZONE` 0.1）。程式等待解鎖時每 3 秒印一次目前的油門值（`throttle ch3=… us`），可以照著對。

---

## 5. 現場流程（每一次飛行都一樣）

### 5.1 放飛機

1. 飛機放在**離箱子中心 2.5 m** 的地方（量到飛控中心），**機頭對準箱子**，地面要平。
   - 程式會把「機頭正前方 2.5 m」當成箱子中心，安全範圍靠這個中心判斷。機頭偏 10°，中心就偏約 0.4 m。
   - v2 從圓上任何方位出發都可以。建議固定從「箱子中心朝拍攝時放 ArUco tag 的方向」出發（方位 277.6°），比較好重現。
2. 遙控器先開，開關照第 4.3 節的位置，**油門放中間**。
3. 接上電池，飛控和 Jetson 會一起開機。**記下時間，至少等 3 分鐘才啟動飛行程式**（第 5.2 節），不是只等到起飛：
   這塊飛控開機後 2 分鐘內氣壓計會漂約 3.5 m，而飛行程式一啟動就會量地面高度基準，太早啟動基準就是錯的。
   換電池等於重開，要重新等。

### 5.2 啟動飛行程式

**從接上電池算起不到 3 分鐘，不要啟動**（見第 5.1 節第 3 步）。

先開一個 tmux（名字叫 `orbit`，順便打開滑鼠捲動，才能用滾輪往回看輸出）：

```bash
tmux new -s orbit \; set -g mouse on
```

畫面最下面出現一條綠色的狀態列，就代表你在 tmux 裡面了。接下來的指令**全部在這個 tmux 裡打**。
tmux 裡一樣會自動進 conda base，所以先做第 2 節 B 的飛行用終端機設定：

```bash
conda deactivate
source /opt/ros/humble/setup.bash && source ~/drone_ws_jeremy/install/setup.bash
export ROS_LOCALHOST_ONLY=0
export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/drone_ws_jeremy/orbit_policy/fastdds_localhost_shm_10mb.xml
which python3            # 要是 /usr/bin/python3
```

確認 ROS 2 上沒有其他節點（應該沒有輸出；`ros2 daemon stop` 是讓它用新的設定重新找一次）：

```bash
ros2 daemon stop; ros2 node list
```

先確認沒有殘留的程式（兩行都應該沒有輸出）：

```bash
pgrep -a -f '[m]avros_node'
pgrep -a -f '[t]akeoff_land|[f]m_inference|[f]orward_move|[h]old_position|[o]rbit_flight_node'
```

確認飛控和相機有接上（兩行都要有輸出）：

```bash
ls -l /dev/ttyACM0
lsusb | grep -i orbbec
```

啟動（**第一次一定用影子模式**，也就是不加 `policy_mode:=active`）：

```bash
ros2 launch ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py                   # 順時針、影子模式
ros2 launch ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py instruction:=1    # 逆時針、影子模式
```

| 參數 | 意思 |
|---|---|
| `instruction:=0` | 順時針（預設） |
| `instruction:=1` | 逆時針 |
| `policy_mode:=shadow` | 影子模式（預設）：接手後只懸停，模型只計算、記錄，**不控制飛機** |
| `policy_mode:=active` | 實飛模式：模型真的控制飛機繞圈。**第 8 節的條件都達到才用** |
| `bundle_dir:=bundle thrust_exponent:=1.67` | 換回 v2（10/19 實飛振盪，通常不用）。兩個參數要一起給 |
| `bundle_dir:=bundle_v1 thrust_exponent:=1.67` | 換回第一版模型（通常不用） |

啟動檔會先關掉殘留的 MAVROS 和其他飛行程式（飛控的 USB 一次只能給一個程式用），5 秒後開相機，14 秒後開飛行程式。
啟動時會先印一行 `[DDS] all nodes: FASTRTPS_DEFAULT_PROFILES_FILE=… (UDP 127.0.0.1 only + shared memory 10 MB)`
（2026-10-06 起，見第 2 節 B）。如果印的是 `Fast DDS settings file not found … refusing to start`，代表設定檔不見了，**不要飛**。

**斷線了怎麼辦**：重新連上 Jetson（VS Code 或 SSH），開一個終端機，打

```bash
tmux attach -t orbit
```

就回到剛才的畫面，飛行程式一直在跑。關掉 VS Code 的終端機分頁**不會**結束 tmux 裡的程式。

### 5.3 地上的自我檢查（PREFLIGHT）：這時不要碰飛機

飛行程式依序檢查，每一步都會印在終端機上：

1. 載入模型。要看到 `bundle …/bundle_v4 (observation format heading: v2)`（heading 是 v2 起共用的觀測格式，模型是 v4）。
   如果停在 `部署包要求 thrust_exponent = 1.3，啟動參數是 …`：啟動參數和模型不一致，照訊息改啟動參數再啟動（這時還在地上、沒解鎖）。
2. 連上飛控；如果飛控**已經解鎖就拒絕**。
3. 遙控器接管參數：要看到 `[SAFETY] COM_RC_OVERRIDE=3 — verified OK.`。
   如果看到 `Could not read COM_RC_OVERRIDE … VERIFY MANUALLY in QGC`，程式會繼續，但**這時不要飛**：
   先 Ctrl-C（還沒解鎖，安全），用 QGC 確認這個參數是 3，再重新啟動。
   接著（2026-10-19 起）從飛控讀遙控器設定，印 `[AUTOARM] RC settings on PX4 — mode switch ch5: … 1457-1631 us = slot 4 Offboard …`：
   確認你的 Offboard 位置（1499 µs）在 PX4 裡真的是 Offboard、有一格是 Position，並印出油門中點與「不升不降」的範圍。
   對不上就拒飛（例：`the mode switch OFFBOARD position (1499 us) is slot 4 on PX4 = Position … not Offboard`）。
4. GPS：3D 定位、8 顆以上衛星、HDOP ≤ 2.0，連續 5 秒。120 秒內沒達到就拒飛（印 `Aborting — GPS not safe to fly on.`），
   換到天空開闊的地方再試。
5. MAVROS 位置資料至少每秒 10 次；相機 640×360、內參和訓練時的相機差不到 3%。
6. 地面高度基準：氣壓計先收 30 秒，通常 45～60 秒。
7. **記下起點**：位置和機頭方向（飛機要靜止：位置晃動 ≤ 0.3 m、機頭晃動 ≤ 3°）。
   解鎖前程式會**再記一次**（第 5.4 節），以那一次為準：飛機停在地上時 GPS 位置 30～60 秒就會飄 0.6～1.4 m，
   太早記的起點會讓「離起點 ≤ 0.8 m」的接手檢查失敗（2026-10-01 實飛就是這樣）。
8. 暖機：用真實相機畫面跑 40 步。每步中位數超過 45 ms 就**拒飛**（代表跟不上每秒 20 次的控制）。
9. Kill 開關有放開。

全部通過後會出現 **`>>> ARMING`** 的黃色橫幅（`THE PROGRAM ARMS THE DRONE ITSELF …`）。**從這時起螺旋槳隨時會轉。**

### 5.4 程式自己解鎖、起飛（ARMING → ASSIST，2026-10-19 起）

1. 程式開始送「停在原地」的指令，同時記錄飛機在地上的位置，**至少 4.5 秒**。這段時間飛機放著不要動、不要轉：
   程式要用「解鎖前 2～4 秒」的資料重記起點、機頭方向和地面高度（解鎖後螺旋槳怠速會干擾氣壓計，所以取解鎖之前的）。
2. 等待中每 3 秒印一行目前的狀態，例如：
   `[AUTOARM] waiting: mode switch not in OFFBOARD (ch5=1933 us = Position) — switch to OFFBOARD to take off | … throttle ch3=1353 us (+0.00) in the middle: POSITION would hover; kill released (590 s left)`。
   10 分鐘內條件沒到齊就結束、不解鎖（`auto_arm_timeout_s`）。
3. 解鎖的條件**全部**成立時，程式**馬上解鎖（沒有倒數）**：
   - SwG 在 **Offboard**（1457～1631 µs，PX4 第 4 格）
   - Kill 開關放開
   - 飛機在地上（離地面基準 0.2 m 以內）、傾斜 ≤ 15°、還沒解鎖
   - 位置資料、遙控器資料都在更新
   PX4 那時不在 Offboard（例如有人用 QGC 切過模式），程式會先要求 Offboard。**油門不是條件**（你的選擇），
   但解鎖時油門不在中間，會印黃色提醒 `throttle ch3=… NOT in the middle … POSITION would DESCEND`。
4. 程式印 `>>> ARMING`、`ARMING NOW — the propellers spin …`，再印 `[AUTOARM] ARMED by this program (request 1), PX4 mode OFFBOARD`。
5. 程式印 `[ASSIST] TAKING OFF to 0.75 m …`，自己垂直起飛（模擬約 3 秒），停穩後印 `[ASSIST] at 0.7x m … — checking the handoff`，
   再 2 秒印 **`HANDOFF ACCEPTED`**。
6. 從解鎖起**不要碰搖桿**：搖桿一動，PX4 就切到 Position（`COM_RC_OVERRIDE` 3，搖桿每秒移動超過行程的 15% 就算），程式結束。

**程式只解鎖一次。** 解鎖後飛機被上鎖（例：沒裝槳飛不起來，PX4 10 秒後自己上鎖），程式就結束；要再試，重新啟動程式。
**解鎖前被別人解鎖**（例：撥了 SwD）也會結束，飛機交給飛手。

**舊做法（`auto_arm:=false`，2026-10-01 的流程）**：程式只會印 `>>> WAIT PILOT`，不會自己解鎖。
看到後等 3 秒以上，SwG 在 Position 撥 SwD 解鎖（油門最低），5 秒內把 SwG 撥到 Offboard，程式起飛並接手。
也可以 Position 模式手飛起飛，在任何高度撥 Offboard，程式以每秒 0.3 m 把高度移到 0.75 m 再接手。
這個做法在接手前撥 Position，程式會等你再撥回 Offboard（不會結束）。

| 項目 | 值 |
|---|---|
| 接手高度帶（離地面基準） | 影子、實飛都是 **0.55～0.95 m**（訓練起點 0.39～0.99 m 之內）。2026-10-01 下午曾把影子改成 0.90～1.35 m，程式能自己調高度後改回來，影子模式的紀錄才有參考價值 |
| 程式的目標高度 | 中間 **0.75 m**（飛控離地約 1.06 m）。要改：`assist_target_alt:=0.8`（要在接手高度帶內） |
| 更舊的做法（自己對準高度帶，不讓程式調） | 啟動加 `auto_arm:=false assist_handoff:=false` |
| 解鎖前也要求油門在中間 | 啟動加 `auto_arm_require_throttle_mid:=true`（預設不要求） |

解鎖時終端機會印的訊息：

| 訊息 | 意思 |
|---|---|
| `[ANCHOR] start point re-taken at the arm: (x,y) … = 0.xx m / +x.x deg from the PREFLIGHT one` | 正常。0.5～1 m 是 GPS 在地上的漂移 |
| `[ANCHOR] ground reference re-taken at the arm: +0.xx m vs PREFLIGHT` | 正常。氣壓計在地上的漂移（2026-10-01 實測 −0.02～+0.18 m） |
| `[ANCHOR] start point not re-taken (…) — keeping the current one` | 飛機在動（或舊做法解鎖太快），沿用之前記的起點。可以繼續，但「離起點」檢查比較容易失敗 |
| `[ANCHOR] the drone was rotated … deg after PREFLIGHT` 或 `… m from the PREFLIGHT start point … it was moved` | 啟動後飛機被轉動（> 10°）或搬動（> 3 m）。**程式不會解鎖**（2026-10-19 起在解鎖前就檢查），印 `NOT arming` 並結束：把飛機放回起點對準箱子、重新啟動 |
| `[AUTOARM] PX4 refused to arm 3 times …` | PX4 拒絕解鎖，原因在上面 MAVROS 印的 `Arming denied: …`。程式結束，沒有解鎖 |
| `[AUTOARM] PX4 did not enter OFFBOARD within 5 s …` | 程式要求 Offboard 但 PX4 沒切過去。程式結束，沒有解鎖 |

啟動時第一個 `[HANDOFF] MANUAL TAKE-OFF … hovers -1.0-4.0 m` 那行的數字不用管，後面 `[ORBIT] … HANDOFF BAND` 與 `[ORBIT] ASSIST:` 那兩行才是實際用的。

### 5.5 程式判斷能不能接手（HANDOFF）

程式先把高度調到 0.75 m（上一節），然後固定在那一點，下面這些**連續 2 秒都成立**才接手：

- 高度在 0.55～0.95 m、上下速度 ≤ 0.3 m/s、水平速度 ≤ 0.5 m/s、離切換點 ≤ 0.5 m
- 機頭和起點記下的方向差 ≤ 15°、離起點 ≤ 0.8 m（起點 = 解鎖時重記的）、傾斜 ≤ 10°
- 位置、速度、相機畫面都在更新

通過會印 **`HANDOFF ACCEPTED`**。
沒通過會印 **`NOT taking over: <原因>`**，飛機原地懸停。這時撥 Position 接手（程式結束），降落、修正原因後重新啟動程式
（舊做法 `auto_arm:=false`：撥回 Position，修正後再撥 Offboard）。
原因的例子：`nose +30 deg off the start heading (limit +-15) — point it at the box`（機頭沒對準）、
`1.22 m from the start point on the ground (limit 0.80 m)`（離起點太遠）、
`assist stopped: no lift-off 8 s after the take-off command … — propellers? battery?`（起飛失敗，見第 9 節）。

**程式調高度（爬升或下降）的時候**，超出下面任何一項 → 先送「停在原地」再交給 PX4 AUTO.LAND，程式結束（印 `>>> ABORT`、`SANITY: ASSIST: …`）：

| 情況 | 門檻 |
|---|---|
| 傾斜 | 超過 20° |
| 水平速度 | 超過 1.0 m/s |
| 上下速度 | 超過 0.8 m/s |
| 高度 | 高於「0.95 m 和開始調整時的高度，取較高者」再加 0.3 m（例：地上起飛 → 1.25 m） |
| 位置資料 | 超過 0.5 秒沒更新 |

### 5.6 接手之後

- **影子模式**：懸停 2 秒，再懸停 15 秒。這 15 秒模型用真實畫面每秒算 20 次指令，**只記錄、不送給飛控**。
  接著以 0.3 m/s 下降到 0.25 m，交給 PX4 自動降落、上鎖，印出 **`DONE`**。
- **實飛模式**：模型每秒送 20 次旋轉速度＋推力指令，直到機頭累計轉滿 360°（繞完一圈）。
  繞完、卡住（10 秒內轉不到 15°）、轉反方向 30°、或超過 90 秒，程式都會煞停 → 懸停 5 秒 → 降落。

程式自己會中止的情況分兩種，處理方式不同：

**飛出安全範圍** → 先送約 0.1 秒「停在原地」的位置指令（讓 PX4 拉平），**馬上交給 PX4 AUTO.LAND**，程式結束。
終端機會印 `>>> ABORT` 和 `SANITY: …`（後面是原因），不會再印 `DONE`。

| 情況 | 門檻 |
|---|---|
| 高度（離地） | 低於 0.35 m 或高於 1.6 m |
| 離預定的圓 | 超過 1.2 m |
| 傾斜 | 超過 25° |
| 水平速度 | 超過 1.5 m/s |
| 上下速度 | 超過 0.8 m/s |
| 位置資料 | 超過 0.5 秒沒更新 |

**模型或相機出問題** → 煞停、原地懸停 5 秒、以 0.3 m/s 慢慢下降，再交給 AUTO.LAND；最後照樣印 `DONE`（結果寫 `BRAKED` 和原因）。

| 情況 | 門檻 |
|---|---|
| 相機畫面 | 超過 0.5 秒沒更新 |
| 模型太慢 | 連續 3 步各超過 150 ms |
| 模型輸出 | 算出 NaN（不是數字）、背景 CLIP 出錯 |
| 模型子行程 | 沒回應或當掉 |
| 模型指令 | 超過 0.3 秒沒更新（這時由另一個計時器直接煞停） |

### 5.7 飛手隨時可以做的事

| 動作 | 結果 |
|---|---|
| SwG 撥 **Position** | PX4 立刻離開 Offboard，**飛手直接接手飛**（油門在中點會懸停）；程式約 1 秒內發現並停止送任何指令、結束 |
| SwG 撥 **Land** | PX4 自己降落並上鎖 |
| 動搖桿 | 自動退出 Offboard，飛手接手 |
| SwF **Kill** | 立刻斷馬達。**只在已經落地、馬達卻停不下來時用**；空中撥會直接摔。撥下後**至少 5 秒不要撥回**，等 QGC 顯示已上鎖：5 秒內撥回，馬達會重新轉起來。撥過 Kill 程式就會結束（印 `KILL SWITCH ENGAGED`），要重新啟動 |

- SwG 的三段是 Land／**Offboard（中間）**／Position。撥出 Offboard 之後，**至少 2 秒內不要再撥到或經過中間格**：
  程式要約 1 秒才會發現模式變了，這段時間撥回 Offboard，任務會繼續、程式偵測不到。
- Position 和 Land 之間要**一次撥到底**，不要停在中間格。
- 程式發現之後就結束了，之後再撥回 Offboard 沒有作用。想自己飛，撥 Position。
- **接手之前**（程式還在起飛、調高度、做接手檢查）撥 Position、撥 Land 或動搖桿：2026-10-19 起**程式一樣結束**
  （印 `PX4 left OFFBOARD (…) before the handoff — the pilot has the drone`、`>>> ABORT`），不會再插手。
  油門在中間，Position 會停在當下高度懸停；油門在最低會往下降（最快 0.5 m/s）。
  （舊做法 `auto_arm:=false`：程式停止調整、回到等待，可以再撥 Offboard 重來。）
- PX4 原始碼查證（v1.17.0）：解鎖後搖桿（含油門）每秒移動超過行程的 15%，PX4 就從 Offboard 切到 Position
  （`ManualControl.cpp` 116–122 行、`Commander.cpp` 2936–2969 行）；**解鎖前**怎麼動都沒有影響。

### 5.8 落地之後

1. 等終端機出現 **`>>> DONE`** 的橫幅（下一行寫著 `…, landed & disarmed`），**再從 QGC 或遙控器確認已上鎖、槳已停**，才靠近飛機。
   如果 `DONE` 之前出現 `land detector slow — forcing disarm`，當作可能還沒上鎖：確認已落地後撥 SwD 上鎖；槳還在轉才用 Kill（見第 5.7 節）。
   **如果印的是 `>>> ABORT`**，程式已經結束，不會再印 `DONE`。下一行是原因，例如：
   `SANITY: …`（飛出安全範圍）、`RC OVERRIDE — pilot has control`（撥了 Position 或動了搖桿）、
   `KILL SWITCH — motors cut by the pilot`、`UNEXPECTED DISARM`（被上鎖）、`FCU LINK LOST`（跟飛控斷線）。
   這時看飛機：在 AUTO.LAND 就等它落地、自己上鎖；撥過 Position 的話由飛手降落，再上鎖
   （SwD 一直在「未解鎖」位置的話，要先撥到解鎖位置再撥回來，PX4 才會收到上鎖；或撥 Land 讓 PX4 自己降落上鎖）。
2. 確認已上鎖、槳停了，再按 **Ctrl-C** 結束啟動檔。
3. 用第 5.2 節的兩行 `pgrep` 確認都清乾淨了。
4. 打 `exit` 關掉 tmux（下一次飛行再 `tmux new -s orbit …` 開新的）。
5. SwD 在未解鎖的位置；SwG 撥回 Position（下一次準備好再撥 Offboard）。

---

## 6. 飛行紀錄

紀錄放在 `~/drone_ws_jeremy/orbit_policy/logs/`（檔名是時間和模式）：

| 檔案 | 內容 |
|---|---|
| `orbit_<時間>_<模式>.json` | 用的模型（`bundle`、`obs_frame`）、任務與方向、影子／實飛模式、起點、地面高度基準、機頭 yaw 差、箱子中心、`T_hover` 與推力指數；2026-10-01 起另有 `preflight_xy`／`preflight_ground_z`（PREFLIGHT 記的）、`anchor`（解鎖時重記的結果與差多少）、`assist`（每次程式調高度的起點、最高、秒數、結果）。解鎖時與調完高度時會重寫（其他啟動參數不在這裡，看終端機輸出或 `~/.ros/log/`） |
| `orbit_<時間>_<模式>.csv` | 每一步一列：位置、姿態、速度、模型的指令、每一步耗時、畫面延遲 |
| `orbit_<時間>_<模式>_images.npz` | 每 10 步存一張相機畫面（320×180） |

什麼時候會產生：地上的自我檢查**記下起點**（第 5.3 節第 7 步）之後，就會建立 `.json` 和 `.csv`（地面乾跑也會）；
`.csv` 要到接手之後才有資料列，`_images.npz` 也只有接手之後才會出現。
所以地面乾跑、暖機拒飛、或一直沒接手的那次，只會有 `.json` 和一個只有標題列的 `.csv`；在記下起點之前就中止（GPS、相機等），不會留下任何檔案。

在 VS Code 左邊的檔案列表點開 `.json`、`.csv` 就能看。
影子模式的 CSV 可以看「模型在真實畫面上想怎麼飛」：這是決定能不能進下一步的依據。
要我幫你分析的話，把檔名告訴我即可。

---

## 7. 換回第一版模型（v1）

```bash
ros2 launch ~/drone_ws_jeremy/orbit_policy/orbit_flight.launch.py bundle_dir:=bundle_v1 thrust_exponent:=1.67
```

v1 有已知問題（繞不滿一圈、會在箱子正東方卡住、飛得偏低），而且 v1 **一定要從方位 277.6° 出發、機頭對準箱子**。一般不需要用。

---

## 8. 測試的順序（從沒飛過到真的讓模型飛）

| 順序 | 做什麼 | 怎麼做 | 看什麼 |
|---|---|---|---|
| 1 | **地面乾跑** | **拆掉螺旋槳**，SwG 放 **Position**，照第 5 節啟動，跑到 `>>> ARMING` 就按 Ctrl-C（開關不在 Offboard 就不會解鎖，安全） | 地上的自我檢查全部通過；`camera OK: … 640x360 at XX Hz` 的 XX 接近 30（相機設定每秒 30 張）；MAVROS 頻率、暖機耗時正常；記憶體夠（另開終端機跑 `free -h`）。2026-10-01 實飛時這些都已通過（相機 24～29 Hz、位姿 30 Hz、暖機中位數 34 ms） |
| 2 | **拆槳測試程式自己解鎖、起飛**（馬達會轉；2026-10-19 起的流程**真機還沒跑過，一定要先做**） | **拆掉螺旋槳**，油門放中間，SwG 放 Position，影子模式啟動；`>>> ARMING` 後等幾秒，看等待訊息的開關、油門數值對不對，再把 SwG 撥 Offboard | 印 `[ANCHOR] … re-taken`、`ARMING NOW`、`ARMED by this program (request 1), PX4 mode OFFBOARD`、`[ASSIST] TAKING OFF`；約 8 秒後 `[ASSIST] no lift-off …`；約 10 秒時 PX4 自己上鎖，程式印 `DISARMED after this program armed it` 並結束、**沒有再解鎖**。再試兩次：(a) 解鎖後把 SwG 撥 Position → 程式印 `PX4 left OFFBOARD … this program stops now`、`>>> ABORT`；(b) 解鎖後推油門 → PX4 印 `Pilot took over using sticks`、程式結束 |
| 3 | **影子模式實飛** | 裝槳，油門放中間，影子模式，人離開後 SwG 撥 Offboard，程式自己解鎖、起飛 | 接手成功；懸停時高度穩不穩；**紀錄裡模型算出的指令合不合理**；`.csv` 的 `img_age_ms`（每一步用的畫面有多舊）一直遠低於 500（超過 500 ms 在實飛模式會煞停）；`.json` 的 `assist` 最高高度（有沒有衝過頭） |
| 4 | **拆槳測試旋轉指令**（馬達會轉） | **拆掉螺旋槳**。2026-10-19 起用 `rate_sign_test.py`（只送旋轉＋推力指令，程式不解鎖、不切模式）。開兩個 tmux 視窗，都先做第 2 節 B：視窗 1 `ros2 launch takeoff_land mavros_only.launch.py`，等 `px4_sensor_reader` 開始印資料（它啟動時會清掉傳資料用的暫存檔，所以要先開）；視窗 2 `/usr/bin/python3 ~/drone_ws_jeremy/orbit_policy/rate_sign_test.py --props-off`。看到 `>>> 可以解鎖` → SwD 解鎖（油門最低）→ 3 秒內 SwG 撥 Offboard → 不碰搖桿，約 5 秒後程式要求上鎖 | `>>> 結果：PASS`：PX4 收到 roll +0.30、pitch −0.30、yaw −0.30（policy 用前、左、上，PX4 用前、右、下，正負號不同是對的），油門 15 → 30 %。PX4 會印 `Takeoff detected`（推力超過 0.09 它就當作起飛，正常）；這時撥 SwD 上鎖會被拒絕，要中止就撥 SwG 或 Kill（拆槳時可以直接用）。紀錄在 `logs/ratetest_<時間>.csv`、`.json`，細節在程式開頭的說明 |
| 5 | **實飛模式** | 前面都過了才做，加 `policy_mode:=active` | 繞圈速度（模擬約 0.6 m/s）、半徑（模擬平均偏內約 15 cm） |

任何一步有問題就停下來，把紀錄拿回來分析，不要直接跳到下一步。
**不要用手把飛機舉到接手高度來騙過接手檢查**：一旦接手，程式會真的開始控制馬達。

---

## 9. 常見問題

| 狀況 | 原因與處理 |
|---|---|
| VS Code 連不上 | IP 變了（第 1.6 節）；或 Wi-Fi 延遲太高，確認 SSH 設定有 `ConnectTimeout 30` |
| 啟動時出現 `No module named 'takeoff_land_barometer'`，或 rclpy／Python 版本相關的錯誤 | 忘了第 2 節 B 的 `source ~/drone_ws_jeremy/install/setup.bash`，或沒有 `conda deactivate` |
| 載入模型失敗 `NvMapMemAlloc error 12` | 記憶體不夠。停用 Pylance、Claude Code（第 1.5 節），關掉其他程式，重新啟動（程式本身會自動重試一次） |
| 暖機拒飛（每步中位數 > 45 ms） | Jetson 太忙。關掉其他程式、VS Code 裡正在跑的東西，再試一次 |
| 相機內參檢查失敗 | 相機不是 Gemini 2 640×360，或相機驅動沒開好。重新啟動 |
| `camera image stale (… s)`、`no camera stream …` | 先確認啟動時有印 `[DDS] all nodes: …`。2026-10-06 以前沒有這個設定，模型在 GPU 上跑時相機影像會停 0.5 秒以上（10-01、10-02 試飛就是這樣，原因見 README.md）。有印還是發生的話，記下時間、保留 `~/.ros/log`，回報（核心的 USB 紀錄在 `/var/log/kern.log`，重開機也會保留） |
| 程式還沒開始就把 SwG 撥到 Offboard | 2026-10-19 更正：PX4 v1.17.0 在**未解鎖時一律接受切換**（`UserModeIntention.cpp` 54–55 行），QGC 會顯示 Offboard。以前這裡寫「PX4 會拒絕」是錯的。這時程式還沒送指令，PX4 不會讓飛機解鎖；程式開始後條件到齊就會解鎖 |
| `>>> ARMING` 之後一直沒解鎖 | 看每 3 秒印的 `[AUTOARM] waiting: <原因>`：開關不在 Offboard、Kill 開著、遙控器沒資料、飛機不在地上…。最多等 10 分鐘（`(… s left)`），超過印 `not armed within 600 s` 並結束、沒有解鎖 |
| 舊做法（`auto_arm:=false`）出現 `WAIT PILOT` 之後很久都沒起飛 | 程式最多等 15 分鐘（只算 PX4 不在 Offboard 的時間）。超過會印 `no handoff within 900 s — exiting` 並結束，飛機留在 Position。處理：飛手手動降落、上鎖，Ctrl-C，確認殘留程式清乾淨後重新啟動 |
| `ros2 node list` 有輸出（啟動前） | 同一個網路上有別的 ROS 2 程式，或 Jetson 上有殘留的節點。確認這個終端機有第 2 節 B 的兩行 `export`（`ROS_LOCALHOST_ONLY=0` 與 `FASTRTPS_DEFAULT_PROFILES_FILE`）、再跑一次 `ros2 daemon stop; ros2 node list`；還有輸出就用第 5.2 節的 `pgrep` 找出殘留程式 |
| `NOT taking over: …` | 看後面的原因（高度、機頭方向、離起點太遠…）。撥 Position 接手（程式結束），降落修正後重新啟動 |
| `NOT taking over: assist stopped: no lift-off …` | 程式給了起飛指令 8 秒，高度還不到 0.25 m（沒裝槳、電量太低、槳裝反…）。程式已把目標改回地面，PX4 會在解鎖後 10 秒自己上鎖，程式接著結束（只解鎖一次）。確認原因後重新啟動 |
| `NOT taking over: assist stopped: did not reach 0.75 m within 30 s` | 程式調了 30 秒還沒到目標高度。飛機停在原地；撥回 Position 自己飛，降落後檢查（氣壓計、電量） |
| `NOT arming: the drone was rotated … / … it was moved …` | 啟動之後飛機被轉動或搬動，起點和箱子中心都不可信，程式沒有解鎖就結束。飛機放回起點（機頭對準箱子），重新啟動 |
| 解鎖後沒多久 PX4 自己上鎖了 | 解鎖後 10 秒內沒起飛（`COM_DISARM_PRFLT`），例如沒裝槳。程式只解鎖一次，會接著結束；確認原因後重新啟動 |
| 解鎖後一推油門程式就結束 | 正常：解鎖後搖桿一動，PX4 就切 Position（`Pilot took over using sticks`）。油門要在程式解鎖**之前**放中間 |
| 起飛後 `>>> ABORT`、`SANITY: ASSIST: …` | 程式在調高度時超出第 5.5 節的範圍（傾斜、速度、高度），已交給 PX4 AUTO.LAND。等它落地上鎖，把紀錄給開發者看 |
| 想確認 Jetson 上是哪一版模型 | 第 3 節的 `python parity_check.py`，看「觀測格式」那一行 |
| 飛行中 VS Code／SSH 斷線 | 飛行程式在 tmux 裡繼續跑。飛手照常盯著飛機（隨時可撥 Position）；重新連上後 `tmux attach -t orbit` |
| `tmux new` 說 `duplicate session: orbit` | 上一次的 tmux 還開著：`tmux attach -t orbit` 接回去看；確定不要了用 `tmux kill-session -t orbit` |
| 在 tmux 裡想往回看輸出 | 用滑鼠滾輪（開 tmux 時加了 `set -g mouse on`）；按 `q` 回到最下面。完整的輸出也存在 `~/.ros/log/` |
