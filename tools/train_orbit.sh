#!/bin/bash
# 啟動 sunny_baseball_field「繞箱子檢查」任務的 GRaD-Nav++ 訓練（背景執行，關掉終端機也不會停）。
# 環境：repos/grad_nav/envs/drone_vla_orbit.py；設定：examples/cfg/gradnav_vla_moe/drone_orbit_sunny.yaml
#
# 用法（pro_6000 或本機皆可）：
#   ~/drone/tools/train_orbit.sh                 # 用預設設定檔
#   ~/drone/tools/train_orbit.sh <cfg.yaml>      # 指定設定檔（相對於 repos/grad_nav）
#   ~/drone/tools/train_orbit.sh examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v2.yaml   # v2（2026-09-26，notes/10 §10）
#
# 可選的環境變數（2026-10-20 加；不設 = 原本的行為）：
#   ORBIT_LOGROOT  紀錄檔、checkpoint、wandb 的根目錄（相對於 repos/grad_nav），預設 examples/logs/DroneVLAOrbitEnv
#   ORBIT_CKPT     給了就加 --checkpoint：從這個存檔接著訓練（algorithms/gradnav_vla_moe.py 會用載入的網路重建 optimizer）
# v3（真機延遲，2026-10-20，從 v2 接著訓練；notes/11）：
#   ORBIT_LOGROOT=examples/logs/DroneVLAOrbitEnv_v3_latency \
#   ORBIT_CKPT=$HOME/drone/repos/grad_nav/examples/logs/DroneVLAOrbitEnv/gradnav_MoE/sunny_baseball_field/09-26-2026-17-05-22/final_policy.pt \
#   ~/drone/tools/train_orbit.sh examples/cfg/gradnav_vla_moe/drone_orbit_sunny_v3_latency.yaml
#
# 輸出（<根目錄> = ORBIT_LOGROOT）：
#   紀錄檔      repos/grad_nav/<根目錄>/train_<時間>.log
#   checkpoint  repos/grad_nav/<根目錄>/gradnav_MoE/sunny_baseball_field/<時間>/
#               best_policy.pt、policy_iter*.pt、final_policy.pt
#
# wandb：~/.netrc 有 wandb 金鑰就即時上傳；沒有就離線記錄（之後登入可用 wandb sync 補傳，不會遺失）。
# 看進度：tail -f <紀錄檔> | grep "^iter"
# 畫曲線：python ~/drone/tools/plot_training_curve.py <紀錄檔> --out <png>（v2 另有逐項獎勵圖）
# 停止：kill <PID>（啟動時會印出）
set -e
GN=$HOME/drone/repos/grad_nav
PY=$HOME/anaconda3/envs/droneenv/bin/python
CFG=${1:-examples/cfg/gradnav_vla_moe/drone_orbit_sunny.yaml}
LOGROOT=${ORBIT_LOGROOT:-examples/logs/DroneVLAOrbitEnv}
cd "$GN"
unset PYTHONPATH            # 避免外洩的 ROS 2 PYTHONPATH 蓋掉 droneenv 的套件
export PYTHONUNBUFFERED=1   # 輸出寫到檔案時不緩衝，紀錄檔即時更新（否則約每 8 KB 才寫出一次，看起來像卡住）

if pgrep -f "[t]rain_gradnav_vla_moe.py --cfg .*drone_orbit" >/dev/null; then
  echo "[停止] 已經有繞圈任務的訓練在跑："; pgrep -af "[t]rain_gradnav_vla_moe.py --cfg .*drone_orbit"; exit 2
fi

CKPT_ARGS=()
if [ -n "${ORBIT_CKPT:-}" ]; then
  if [ ! -f "$ORBIT_CKPT" ]; then
    echo "[停止] 找不到 ORBIT_CKPT：$ORBIT_CKPT"; exit 2
  fi
  CKPT_ARGS=(--checkpoint "$ORBIT_CKPT")
fi

if grep -q "api.wandb.ai" ~/.netrc 2>/dev/null; then
  export WANDB_MODE=online
else
  export WANDB_MODE=offline
  echo "wandb 未登入，改用離線模式（登入後：$PY -m wandb sync $GN/$LOGROOT/wandb/offline-run-*）"
fi
export WANDB_DIR=$GN/$LOGROOT
mkdir -p "$WANDB_DIR"

LOG=$GN/$LOGROOT/train_$(date +%Y%m%d_%H%M%S).log
{ echo "# $(date '+%F %T') $(hostname) cfg=$CFG WANDB_MODE=$WANDB_MODE"
  if [ -n "${ORBIT_CKPT:-}" ]; then
    echo "# checkpoint $ORBIT_CKPT sha256 $(sha256sum "$ORBIT_CKPT" | cut -d' ' -f1)"
  fi
  echo "# grad_nav 修改狀態："; git status --short; } > "$LOG"
setsid nohup "$PY" examples/train_gradnav_vla_moe.py --cfg "$CFG" \
  --logdir "$LOGROOT/gradnav_MoE" "${CKPT_ARGS[@]}" >> "$LOG" 2>&1 < /dev/null &
echo "已啟動 PID $!"
echo "紀錄檔 $LOG"
