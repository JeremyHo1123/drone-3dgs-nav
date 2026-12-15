#!/bin/bash
# 2026-10-30：把繞箱子 policy v4（高度積分器，notes/12-orbit-v4-height-integrator.md）部署到 Jetson。在桌機執行：
#     bash ~/drone/deploy/orbit_policy/deploy_v4_to_jetson.sh                # 主機 jetson_public，最多等 120 分鐘
#     bash ~/drone/deploy/orbit_policy/deploy_v4_to_jetson.sh jeremy@<IP> 30  # IP 換了：直接給位址；最多等 30 分鐘
# Jetson 走 Wi-Fi，常常延遲很高、掉封包或換 IP（2026-10-30 凌晨 ping 0.5～3 s、ssh 逾時），所以：
#   1. 等連線穩定：連續 3 次 ssh 都在 45 s 內回應才開始
#   2. 傳套件（5 個程式／說明檔＋bundle_v4 的權重與比對紀錄，約 54 MB）到 Jetson 的 /tmp/v4kit：
#      rsync 斷點續傳、失敗自動重試；CLIP（600 MB）不傳，Jetson 上從 bundle/ 複製（同一份檔案）
#   3. 在 Jetson 上用 setsid nohup 跑 jetson_install_v4.sh、再跑 parity_check（bundle_v4 與 v2 的 bundle）：
#      ssh 中途斷線也會做完；這邊每隔一段時間重連看結果
#   4. 結果抓回 deploy/orbit_policy/logs/v4deploy_<時間>/，Jetson 的 /tmp/v4kit 刪掉
# Jetson 上不會解鎖、不會讓馬達轉、不改 PX4 參數。安裝的細節見 jetson_install_v4.sh。
set -uo pipefail
H=${1:-jetson_public}
WAIT_MIN=${2:-120}
HERE=$(cd "$(dirname "$0")" && pwd)
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=10 -o ServerAliveCountMax=6)
FILES="orbit_runtime.py parity_check.py orbit_flight.launch.py orbit_flight_node.py USAGE.md"
OUT=$HERE/logs/v4deploy_$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
exec > >(tee -a "$OUT/deploy.log") 2>&1
echo "# $(date '+%F %T') 部署 v4 到 $H（最多等連線 $WAIT_MIN 分鐘）"

# ---- 0. 套件
K=$(mktemp -d)/v4kit
mkdir -p "$K/bundle_v4"
for f in $FILES; do cp "$HERE/$f" "$K/"; done
cp "$HERE/bundle_v4/weights.pt" "$HERE/bundle_v4/reference.pt" "$K/bundle_v4/"
cp "$HERE/jetson_install_v4.sh" "$K/"
(cd "$K" && md5sum $FILES bundle_v4/weights.pt bundle_v4/reference.pt > NEW.md5)
(cd "$HERE/bundle_v4/clip-vit-base-patch16" && md5sum config.json model.safetensors preprocessor_config.json > "$K/CLIP.md5")
# 部署前 Jetson 上的版本（2026-10-30 03:05 唯讀查到，= repo commit 9c00ca7 的 deploy/orbit_policy）
cat > "$K/ORIG.md5" <<'EOF'
279732559c5c678131f1a255522fbd3f  orbit_runtime.py
1fbd922baa44076d21a9d2fffb833a68  parity_check.py
deabfe3d902e6dae49888c9180dbd7ee  orbit_flight.launch.py
38d74fc53bf925864d4c5e6aacf3489f  orbit_flight_node.py
236b89d15947969d5c6945317bf9125c  USAGE.md
EOF
echo "套件 $K（$(du -sh "$K" | cut -f1)）："; cat "$K/NEW.md5"

# ---- 1. 等連線穩定
ok=0; t_end=$(( $(date +%s) + WAIT_MIN * 60 ))
while [ "$(date +%s)" -lt "$t_end" ]; do
  if timeout 45 "${SSH[@]}" "$H" true 2>/dev/null; then ok=$((ok + 1)); else ok=0; fi
  [ "$ok" -ge 3 ] && break
  if [ "$ok" -gt 0 ]; then sleep 5; else echo "  $(date +%T) 連不上 $H，60 s 後再試"; sleep 60; fi
done
[ "$ok" -ge 3 ] || { echo "[停止] $WAIT_MIN 分鐘內連線都不穩定（$H）。IP 可能換了：Jetson 上打 ip -br addr show wlP1p1s0"; exit 3; }
echo "# $(date '+%F %T') 連線穩定，開始傳檔"

# ---- 2. 傳套件（可以斷點續傳）
r() { for i in $(seq 1 "$1"); do timeout "$2" "${SSH[@]}" "$H" "$3" && return 0; echo "  第 $i 次失敗，20 s 後重試"; sleep 20; done; return 1; }
sent=0
if command -v rsync > /dev/null && r 3 60 'command -v rsync > /dev/null'; then
  for i in $(seq 1 20); do
    rsync -a --partial --timeout=60 -e "ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=10" "$K/" "$H:/tmp/v4kit/" \
      && { sent=1; break; }
    echo "  rsync 第 $i 次失敗，30 s 後重試（會接著傳）"; sleep 30
  done
else
  echo "Jetson 上沒有 rsync，改用 scp（不能斷點續傳）"
  for i in $(seq 1 10); do
    timeout 1200 scp -o BatchMode=yes -o ConnectTimeout=30 -r "$K" "$H:/tmp/" && { sent=1; break; }
    echo "  scp 第 $i 次失敗，30 s 後重試"; sleep 30
  done
fi
[ "$sent" = 1 ] || { echo "[停止] 傳檔一直失敗"; exit 4; }
r 5 120 'cd /tmp/v4kit && md5sum -c --quiet NEW.md5' || { echo "[停止] Jetson 上收到的檔案 md5 不對"; exit 4; }
echo "# $(date '+%F %T') 傳檔完成，md5 正確"

# ---- 3. 安裝、比對（都在 Jetson 上背景執行，斷線也會做完）
r 5 60 'rm -f /tmp/v4kit/install.ok /tmp/v4kit/install.done; (setsid nohup bash -c "bash /tmp/v4kit/jetson_install_v4.sh /tmp/v4kit > /tmp/v4kit/install.log 2>&1; touch /tmp/v4kit/install.done" > /dev/null 2>&1 < /dev/null &)' \
  || { echo "[停止] 無法在 Jetson 上啟動安裝"; exit 5; }
for i in $(seq 1 60); do sleep 10; timeout 45 "${SSH[@]}" "$H" 'test -e /tmp/v4kit/install.done' 2>/dev/null && break; done
r 5 60 'cat /tmp/v4kit/install.log; test -e /tmp/v4kit/install.ok' || { echo "[停止] 安裝沒有成功（上面是 Jetson 的紀錄）"; exit 5; }
echo "# $(date '+%F %T') 安裝完成，開始在 Jetson 上跑 parity_check（約 1～2 分鐘）"
r 5 60 'rm -f /tmp/v4kit/parity.done; (setsid nohup bash -c "source ~/miniconda3/bin/activate ~/drone_ws_jeremy/orbit_policy/env && cd ~/drone_ws_jeremy/orbit_policy && python parity_check.py > /tmp/v4kit/parity_v4.log 2>&1; python parity_check.py --bundle bundle > /tmp/v4kit/parity_v2.log 2>&1; touch /tmp/v4kit/parity.done" > /dev/null 2>&1 < /dev/null &)' \
  || { echo "[停止] 無法在 Jetson 上啟動 parity_check"; exit 6; }
for i in $(seq 1 60); do sleep 10; timeout 45 "${SSH[@]}" "$H" 'test -e /tmp/v4kit/parity.done' 2>/dev/null && break; done

# ---- 4. 抓回紀錄、清掉 Jetson 的暫存
for i in 1 2 3 4 5; do
  timeout 120 "${SSH[@]}" "$H" 'cd /tmp/v4kit && tar cf - install.log parity_v4.log parity_v2.log 2>/dev/null' | tar xf - -C "$OUT" && break
  sleep 20
done
echo "======== parity_check：bundle_v4"; grep -E "部署包|推力換算|各項|^  |耗時|PASS|FAIL|Error|rror:" "$OUT/parity_v4.log" 2>/dev/null | grep -v -E "第 +[0-9]+ 步"
echo "======== parity_check：bundle（v2）"; grep -E "部署包|PASS|FAIL|Error|rror:" "$OUT/parity_v2.log" 2>/dev/null
if grep -q "^PASS" "$OUT/parity_v4.log" 2>/dev/null && grep -q "^PASS" "$OUT/parity_v2.log" 2>/dev/null; then
  r 3 60 'rm -rf /tmp/v4kit' && echo "Jetson 的 /tmp/v4kit 已刪除"
  echo "# $(date '+%F %T') 部署完成：Jetson 預設使用 bundle_v4、thrust_exponent 1.3。紀錄在 $OUT"
  rm -rf "$(dirname "$K")"
  exit 0
fi
echo "# $(date '+%F %T') parity_check 沒有兩個都 PASS（或紀錄沒抓回來）。Jetson 的 /tmp/v4kit 保留以便檢查；紀錄在 $OUT"
exit 7
