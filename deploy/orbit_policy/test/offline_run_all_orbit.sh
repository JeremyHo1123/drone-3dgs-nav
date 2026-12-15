#!/bin/bash
# 全部 orbit_flight_node 離線任務（2026-09-23）。每個情境各用一個 ROS_DOMAIN_ID、只限本機，
# 同時跑 JOBS 個。紀錄在 mission_logs/<情境>.log，最後印出總表。
# 用法：DRONE_WS_JEREMY=~/drone_ws_jeremy ./offline_run_all_orbit.sh [情境 ...]
# 不指定情境時跑 real_* 以外的全部（real_* 需要 torch，見 offline_run_orbit_mission.py）
# 桌機（Jazzy）：先離開 conda，source /opt/ros/jazzy/setup.bash；Jetson（Humble）：source humble + install
cd "$(dirname "$0")"
mkdir -p mission_logs
JOBS=${JOBS:-5}
BASE=${DOMAIN_BASE:-100}
if [ $# -gt 0 ]; then SC="$*"; else
  SC=$(python3 -c "import re; t=open('offline_run_orbit_mission.py').read(); print(' '.join([n for n in re.findall(r'^    \"([a-z_]+)\": +dict', t, re.M) if not n.startswith('real_')]))")
fi
i=0
for sc in $SC; do
  ROS_DOMAIN_ID=$((BASE + i)) ROS_LOCALHOST_ONLY=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
    timeout 300 python3 offline_run_orbit_mission.py "$sc" > "mission_logs/$sc.log" 2>&1 &
  i=$((i + 1))
  if (( i % JOBS == 0 )); then wait; fi
done
wait
pass=0; fail=0
for sc in $SC; do
  if grep -q "^RESULT_OK" "mission_logs/$sc.log"; then echo "PASS  $sc"; pass=$((pass + 1));
  else echo "FAIL  $sc"; grep "\[FAIL\]" "mission_logs/$sc.log" | sed 's/^/        /'; fail=$((fail + 1)); fi
done
echo "== $pass passed, $fail failed"
[ $fail -eq 0 ]
