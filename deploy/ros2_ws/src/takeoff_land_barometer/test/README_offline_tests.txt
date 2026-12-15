Offline tests (no MAVROS, no arming, no hardware). Run with the SYSTEM python
under the ROS env (conda deactivate first):

  source /opt/ros/humble/setup.bash && source ~/drone_ws_jeremy/install/setup.bash
  /usr/bin/python3 offline_test_estimator.py           # estimator + closed-loop sim
  /usr/bin/python3 offline_test_ground_gate.py         # ground_gate.py (2026-09-14)
  ./offline_run_all_missions.sh                         # 13 fake-PX4 missions (~6 min, 3 parallel batches)
  /usr/bin/python3 ../../fm_deploy_barometer/test/offline_test_recovery.py   # return-home mixin + node

offline_run_mission.py <scenario> runs one fake-PX4 mission and prints a
RESULT json line (scenarios listed in the file). These files are named
offline_* so `colcon test` / pytest does not collect them.

2026-09-14 BAROSLOW (baro_altitude.py revision: EKF altitude + slow, bounded
barometric drift correction). Expected mission outcomes that CHANGED:
  tl_jump            the EKF jump now moves the drone like takeoff_land and
                     the altitude estimate shows it -> max_alt_error abort,
                     AUTO.LAND (the first version hid jumps)
  tl_nominal         default baro_gain 0.3 corrects only ~30 % of the slow
                     drift -> larger hover error than before (compare
                     tl_nominal_g1, gain 1.0)
New: tl_baro_transient(_g1) — barometer 2.5 m high for 12 s in the hover;
tl_baro_transient_climb — the same error starting during the climb (like
the real flights). The RESULT line has air_min_true_alt / air_max_abs_err
(true altitude from first reaching the target band until landing/abort),
min_true_alt_after_1m and abort_reason.

2026-09-14 NANGUARD + PX4HGT (night): offline_test_estimator.py section 11
checks that non-finite values never reach the setpoint; section 12 checks the
PX4 height-source classification and gain choice (GPS altitude fusion on ->
baro_gain, PX4 on the barometer -> baro_gain_px4_baro 0.0, unreadable -> 0.0).
The fake PX4 answers EKF2_HGT_REF / EKF2_GPS_CTRL / EKF2_BARO_CTRL (default
1 / 7 / 1, so the older scenarios keep baro_gain 0.3). Batch 4:
  tl_px4_baro     PX4 on the barometer, EKF carries a +1.5 m barometer error
                  -> px4_height_source BARO, baro_gain_used 0.0
  tl_px4_unknown  parameters never mirrored -> UNKNOWN, gain 0.0, completes

2026-09-15 FWDFF (forward_move: speed ramp + velocity feed-forward; used by
forward_move_barometer through inheritance). New unit test:
  /usr/bin/python3 ../../forward_move/test/offline_test_forward_profile.py
The fake PX4 has an optional PX4-like xy loop (scenario key xy_model="px4":
MPC_XY_P 0.95 + velocity feed-forward, 0.55 s velocity lag, 3 m/s^2 limit);
older scenarios keep the first-order xy model. Samples now also carry x, y,
sp_x, sp_y; the RESULT line has fwd_track_err_max / fwd_track_err_med /
fwd_true_dist. Batch 5 (8 m leg, PX4 on the barometer, max_pos_error 0.5):
  fwd_03_old  0.3 m/s, forward_ramp_s 0, no feed-forward (the 2026-09-15 flights)
  fwd_03_ff   0.3 m/s, ramp 1.5 s + feed-forward
  fwd_06_old  0.6 m/s, old behaviour -> expect ABORT (tracking error > 0.5 m)
  fwd_06_ff   0.6 m/s, ramp 1.5 s + feed-forward -> expect DONE
fm_nominal (old xy model, which ignores velocities) now also runs the default
1.5 s ramp, so its forward leg is 1.5 s longer.
