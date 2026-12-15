#!/bin/bash
# testB.sh — 測試 B：真相機（run_cam_test.sh，含獨立監看 cam_soak.py）＋ camB.py（真飛行程式＋假 PX4）
# 相機一直開著，飛行程式連續跑 N 次任務（像試飛當天一樣重開飛行程式）。
# 不開 MAVROS、不碰真的飛控。紀錄在 runs/<時間>-testB_orbit/（m1、m2…）與 runs/<時間>-testB_cam/
# 用法：bash testB.sh [影子秒數，1–300，預設 300] [任務次數，預設 2]
# 注意：不要在 source setup.bash 之前 set -u
SHADOW=${1:-300}
N=${2:-2}
HERE=$(cd "$(dirname "$0")" && pwd)
CAM_DUR=$((N * (SHADOW + 140) + 60))
OUT=$HERE/runs/$(date +%m%d-%H%M%S)-testB${CAMTEST_TAG}_orbit
mkdir -p "$OUT"
echo "start $(date '+%F %T')  shadow=${SHADOW}s x ${N} missions  camera=${CAM_DUR}s" | tee "$OUT/info.txt"
echo "ROS_LOCALHOST_ONLY=${CAMTEST_LOCALHOST:-1}  FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-none}" | tee -a "$OUT/info.txt"

# 0. 負載與溫度（每 2 s）
tegrastats --interval 2000 --logfile "$OUT/tegrastats.log" &
TPID=$!

# 1. 相機＋獨立監看（自己的資料夾 runs/*-testB_cam；時間到自己用 SIGINT 停相機）
bash "$HERE/run_cam_test.sh" "testB${CAMTEST_TAG}_cam" "$CAM_DUR" > "$OUT/cam_runner.out" 2>&1 < /dev/null &
CPID=$!
sleep 10

# 2. 真飛行程式＋假 PX4（orbit_policy/env 的 Python，和飛行啟動檔相同的環境變數）
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=73 ROS_LOCALHOST_ONLY=${CAMTEST_LOCALHOST:-1}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
ENV=$HOME/drone_ws_jeremy/orbit_policy/env
export LD_LIBRARY_PATH=$ENV/lib/tegra-cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
for i in $(seq 1 "$N"); do
    M=$OUT/m$i
    mkdir -p "$M"
    export ROS_LOG_DIR=$M/roslog
    free -m | awk -v i="$i" 'NR==2 {print "mission " i ": memory available before start: " $7 " MB"}' | tee -a "$OUT/info.txt"
    echo "mission $i start $(date '+%F %T')" | tee -a "$OUT/info.txt"
    "$ENV/bin/python" "$HERE/camB.py" "$M" "$SHADOW" "$((SHADOW + 200))" > "$M/orbit.out" 2>&1
    echo "mission $i end   $(date '+%F %T')  camB exit status $?" | tee -a "$OUT/info.txt"
    if pgrep -a -f '[p]olicy_worker.py' >> "$OUT/info.txt"; then
        echo "WARNING: policy worker still running after mission $i" | tee -a "$OUT/info.txt"
    fi
    [ "$i" -lt "$N" ] && sleep 20
done

# 3. 等相機那邊自己結束，再停 tegrastats
wait "$CPID"
kill "$TPID" 2>/dev/null
echo "done  $(date '+%F %T')" | tee -a "$OUT/info.txt"
