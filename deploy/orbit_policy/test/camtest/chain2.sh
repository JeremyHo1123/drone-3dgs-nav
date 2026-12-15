#!/bin/bash
# chain2.sh — 測試 2：相機驅動被 Ctrl-C 停掉（通常會當掉）之後重開，連做數次。
# 每次之間停 PAUSE 秒（現場兩次啟動之間約 1–3 分鐘），並記下 /dev/shm（ROS 2 共享記憶體檔、相機 SDK 鎖檔）
# 用法：bash chain2.sh <每次秒數> <次數> <間隔秒數>
DUR=${1:-300}; N=${2:-3}; PAUSE=${3:-60}
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=$HERE/chain2.log
for i in $(seq 1 "$N"); do
    {
        echo "===== run $i/$N  $(date '+%F %T')  /dev/shm before start ====="
        ls -la --time-style=+%H:%M:%S /dev/shm | grep -E "fastrtps|orbbec|sem\."
        pgrep -a -f '[c]omponent_container' || echo "(no component_container running)"
    } >> "$LOG"
    bash "$HERE/run_cam_test.sh" "test2_$i" "$DUR" >> "$LOG" 2>&1
    {
        echo "===== run $i/$N finished $(date '+%F %T')  /dev/shm after stop ====="
        ls -la --time-style=+%H:%M:%S /dev/shm | grep -E "fastrtps|orbbec|sem\."
    } >> "$LOG"
    [ "$i" -lt "$N" ] && sleep "$PAUSE"
done
echo "chain2 done $(date '+%F %T')" >> "$LOG"
