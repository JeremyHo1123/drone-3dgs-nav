#!/bin/bash
source /opt/ros/humble/setup.bash
source ~/drone_ws_jeremy/install/setup.bash
cd "$(dirname "$0")"
mkdir -p mission_logs
# Batch 1: the six scenarios from 2026-09-13. Batch 2: ground-gate scenarios
# added 2026-09-14. Every scenario gets its own ROS_DOMAIN_ID, so the fake
# PX4s never see each other or a real MAVROS on domain 0.
run_batch() {
  local i=$1; shift
  for sc in "$@"; do
    ROS_DOMAIN_ID=$i RMW_IMPLEMENTATION=rmw_fastrtps_cpp timeout 300 /usr/bin/python3 offline_run_mission.py $sc > mission_logs/$sc.log 2>&1 &
    i=$((i+1))
  done
  wait
}
B1="tl_nominal tl_jump tl_baro_lost tl_kill fm_nominal tl_bigoffset"
B2="tl_noisy_drift tl_baro_warmup orig_bigoffset orig_wander"
# Batch 3 (2026-09-14 BAROSLOW): barometer transient in the hover + gain 1.0 comparisons
B3="tl_baro_transient tl_baro_transient_climb tl_baro_transient_g1 tl_nominal_g1"
# Batch 4 (2026-09-14 PX4HGT): PX4 height source read through MAVROS
B4="tl_px4_baro tl_px4_unknown"
# Batch 5 (2026-09-15 FWDFF): 8 m forward leg with a PX4-like xy loop, old vs speed ramp + velocity feed-forward
B5="fwd_03_old fwd_03_ff fwd_06_old fwd_06_ff"
run_batch 11 $B1
run_batch 21 $B2
run_batch 31 $B3
run_batch 41 $B4
run_batch 51 $B5
for sc in $B1 $B2 $B3 $B4 $B5; do
  echo "== $sc"; grep '^RESULT' mission_logs/$sc.log || tail -3 mission_logs/$sc.log
done
