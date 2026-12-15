# camtest — 相機影像中斷排查工具（2026-10-06）

2026-10-01、10-02 試飛時飛行程式印 `camera image stale` 停下來。這些工具在 Jetson 上重現問題、找出原因
（Fast DDS 共享記憶體區塊預設 512 KB 比一張影像小），並驗證修正（`../../fastdds_localhost_shm_10mb.xml`）。
原因、實驗數據與結論見 `../../README.md`「相機影像中斷的原因與修正」。

**都不開 MAVROS、不碰飛控、馬達不會轉。** 但會開相機驅動；開之前確認沒有飛行程式在用相機。

## 放到哪裡跑

結果會寫在工具旁邊的 `runs/`，所以**不要在工作區裡直接跑**。複製到 Jetson 的 `/tmp/camtest`（重開機會清掉）：

```bash
# 桌機
scp deploy/orbit_policy/test/camtest/* jetson_public:/tmp/camtest/
```

在 Jetson 上用**系統 Python**（`conda deactivate`），不要先 source 工作區。所有工具用 `ROS_DOMAIN_ID=73`，和飛行（domain 0）分開。
測完記得 `rm -rf /tmp/camtest`；用了 `log_level:=info` 時，相機 SDK 的紀錄寫在 `~/.ros/Log/camera/OrbbecSDK.log.txt`（不在 `/tmp`），也要清。

## 工具

| 檔案 | 做什麼 |
|---|---|
| `cam_soak.py` | 獨立監看程式：訂閱 `/camera/color/image_raw`（和飛行程式相同的 QoS），記錄每張影像的**到達時間**（`frames.csv`），每 5 s 印一行頻率，間隔 > 0.5 s 印 `GAP` |
| `run_cam_test.sh <標籤> <秒數> [相機參數…]` | 只開相機（設定和 `orbit_flight.launch.py` 相同，另加 `log_level:=info`）＋ `cam_soak.py`；時間到用 SIGINT 停（等同 Ctrl-C），存核心 USB 紀錄 |
| `chain2.sh [秒數] [次數] [間隔]` | 測試 2：驅動被停掉（會 segfault）後重開，連做數次，並記 `/dev/shm` |
| `camB.py`、`testB.sh [影子秒數≤300] [次數]` | 測試 B：**真的** `OrbitFlightNode`（真 policy、GPU）＋離線測試工具的假 PX4（關掉假影像）＋真相機，同時開 `cam_soak.py` 與 `tegrastats`。飛行程式自己收到每張影像的時間存在 `node_frames.csv`。紀錄寫在 `runs/`，不寫進工作區 |
| `mini_dds_check.launch.py` | 載入正式的 `orbit_flight.launch.py`，只用它的 `_dds_settings()` 與 `_CAMERA` 跑相機＋監看，確認 DDS 設定真的傳到子程式（`[env of a child]`、`[shm]` 兩行） |
| `analyze_run.py <run 資料夾> [SDK 日誌]` | 分析一次結果：頻率、間隔分布、每 30 s 張數、SDK 端 fps |
| `fastdds_shm_10mb.xml` | 測試 C 用：共享記憶體 10 MB，**沒有限制網路介面（同網段的電腦看得到）。只供實驗對照，不要用在飛行** |

## 換 Fast DDS 設定

`run_cam_test.sh`、`testB.sh` 讀兩個環境變數：`CAMTEST_LOCALHOST`（預設 1）、`CAMTEST_TAG`（加在結果資料夾名稱）；
`FASTRTPS_DEFAULT_PROFILES_FILE` 照常傳下去。例：

```bash
# 2026-10-06 採用的設定（設定 F）：負載測試
CAMTEST_TAG=F CAMTEST_LOCALHOST=0 \
FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/drone_ws_jeremy/orbit_policy/fastdds_localhost_shm_10mb.xml \
setsid nohup bash /tmp/camtest/testB.sh 300 2 > /tmp/camtest/testF.console 2>&1 < /dev/null &
```

確認設定生效：`ls -la /dev/shm | grep -E 'fastrtps_[0-9a-f]{16}$'`，大小 549408 = 預設 512 KB、10510880 = 10 MB。
`ROS_LOCALHOST_ONLY=1` 加上設定檔時，每個程式會同時有兩塊（Humble 另外加預設傳輸），不要這樣用。

## 從桌機確認隔離

設定 F 只走 `127.0.0.1`，同網段的桌機應該看不到 Jetson 的主題。桌機（Jazzy）：

```bash
env -i HOME=$HOME PATH=/usr/bin:/bin ROS_DOMAIN_ID=73 bash -c \
  'source /opt/ros/jazzy/setup.bash && ros2 topic list --no-daemon --spin-time 8'
```

只看到 `/parameter_events`、`/rosout`（桌機自己的）= 隔離有效；看得到 `/camera/…` = 沒隔離。

## 注意

- 背景跑 `ros2 launch` 又要用 SIGINT 停時，腳本要 `set -m`，否則 SIGINT 會被忽略（2026-10-06 實測）
- `testB.sh` 的飛行程式出事後會等相機那邊跑完；要提早結束：`pkill -INT -f "[c]am_soak\.py --duration"`
- 中途停掉 `camB.py` 時，policy 子程式（`policy_worker.py`）可能留著，用 `pgrep -a -f "[p]olicy_worker"` 檢查
