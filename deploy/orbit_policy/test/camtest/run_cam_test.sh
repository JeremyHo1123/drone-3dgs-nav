#!/bin/bash
# run_cam_test.sh — 只開相機（設定和 orbit_flight.launch.py 的 _CAMERA 相同）＋ cam_soak.py 監看，
# 時間到用 SIGINT 停（等同在終端機按 Ctrl-C）。2026-10-06 相機斷線排查用，不碰飛控、不開 MAVROS。
#
# 用法：bash run_cam_test.sh <標籤> <秒數> [額外的相機 launch 參數 ...]
#   bash run_cam_test.sh fresh1 600                       # 照飛行設定跑 10 分鐘
#   bash run_cam_test.sh mjpg1 300 color_format:=MJPG      # 換參數比較
# 結果在 <本資料夾>/runs/<日期時間>-<標籤>/：info.txt（摘要）、monitor.out、frames.csv、launch.out、
# kern_usb.txt（這段時間的核心 USB 訊息）、Log/（相機 SDK 自己的日誌，log_level:=info）
# 注意：不要在 source setup.bash 之前 set -u（setup.bash 會讀未定義變數）

LABEL=${1:?usage: run_cam_test.sh <label> <seconds> [launch args...]}
DUR=${2:?usage: run_cam_test.sh <label> <seconds> [launch args...]}
shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HERE/runs/$(date +%m%d-%H%M%S)-$LABEL
mkdir -p "$OUT" && cd "$OUT" || exit 1

if pgrep -f '[c]omponent_container.*camera' >/dev/null; then
    echo "ABORT: a camera driver is already running:" | tee info.txt
    pgrep -a -f '[c]omponent_container.*camera' | tee -a info.txt
    exit 2
fi

source /opt/ros/humble/setup.bash
# CAMTEST_LOCALHOST=0 + FASTRTPS_DEFAULT_PROFILES_FILE：測試 Fast DDS 設定（Humble 在 ROS_LOCALHOST_ONLY=1 時會換掉傳輸設定）
export ROS_DOMAIN_ID=73 ROS_LOCALHOST_ONLY=${CAMTEST_LOCALHOST:-1} ROS_LOG_DIR=$OUT/roslog
set -m   # 背景工作自成一個 process group：SIGINT 不會被忽略，可以像 Ctrl-C 一樣送給整組

KSTART=$(wc -l < /var/log/kern.log)
echo "start $(date '+%F %T')  label=$LABEL  duration=${DUR}s  extra args: $*" | tee info.txt
echo "ROS_LOCALHOST_ONLY=$ROS_LOCALHOST_ONLY  FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-none}" | tee -a info.txt
for d in /sys/bus/usb/devices/*; do
    if [ "$(cat "$d/idVendor" 2>/dev/null)" = "2bc5" ]; then
        echo "camera at $(basename "$d"): speed=$(cat "$d/speed") Mbit/s, devnum=$(cat "$d/devnum")" | tee -a info.txt
    fi
done
free -m | awk 'NR==2 {print "memory available: " $7 " MB"}' | tee -a info.txt

ros2 launch orbbec_camera gemini2.launch.py \
    enable_color:=true color_width:=640 color_height:=360 color_fps:=30 \
    enable_depth:=false enable_ir:=false enable_point_cloud:=false \
    enable_colored_point_cloud:=false depth_registration:=false publish_tf:=false \
    enable_sync_output_accel_gyro:=false enable_accel:=false enable_gyro:=false \
    log_level:=info "$@" > launch.out 2>&1 &
LPID=$!
echo "launch pid $LPID (process group $LPID)" | tee -a info.txt

/usr/bin/python3 "$HERE/cam_soak.py" --duration "$DUR" --out frames.csv > monitor.out 2>&1

echo "stop  $(date '+%F %T')  SIGINT to the launch process group (like Ctrl-C)" | tee -a info.txt
kill -INT -- -"$LPID" 2>/dev/null
for _ in $(seq 1 30); do kill -0 "$LPID" 2>/dev/null || break; sleep 1; done
if kill -0 "$LPID" 2>/dev/null; then
    echo "launch still running 30 s after SIGINT -> SIGKILL" | tee -a info.txt
    kill -KILL -- -"$LPID" 2>/dev/null
fi
wait "$LPID"
echo "ros2 launch exit status $?" | tee -a info.txt
grep -a -E "component_container-[0-9]+\]: process has" launch.out | tee -a info.txt
grep -a -E "usb connect type|device unique id|color Frame" launch.out | sed -E 's/^[0-9.]+ //' | tee -a info.txt

sleep 3   # 等核心把相機重新交給 uvcvideo 的訊息寫完
tail -n +"$((KSTART + 1))" /var/log/kern.log | grep -a -E "usb|uvc|xhci" > kern_usb.txt
echo "kernel USB lines during the run: $(wc -l < kern_usb.txt)  (disconnects: $(grep -c 'USB disconnect' kern_usb.txt))" | tee -a info.txt
grep -a -E "first image|SUMMARY|  gap |STILL STALE" monitor.out | sed -E 's/^\[[A-Z]+\] \[[0-9.]+\] \[cam_soak_monitor\]: //' | tee -a info.txt
echo "done  $(date '+%F %T')  -> $OUT" | tee -a info.txt
