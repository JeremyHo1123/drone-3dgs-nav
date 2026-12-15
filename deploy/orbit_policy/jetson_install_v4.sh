#!/bin/bash
# 2026-10-30：在 Jetson 上安裝繞箱子 policy v4（高度積分器，notes/12-orbit-v4-height-integrator.md）。
# 平常由桌機的 deploy_v4_to_jetson.sh 把套件傳到 /tmp/v4kit 後在背景執行；也可以在 Jetson 上手動執行：
#     bash /tmp/v4kit/jetson_install_v4.sh /tmp/v4kit
# 做的事（可以重複執行，已經裝好的部分會跳過）：
#   1. 有飛行相關程式在跑就停下
#   2. 套件本身的 md5 不對（傳輸不完整）就停下
#   3. 5 個程式／說明檔：已經是新版 → 跳過；是部署前的原版 → 備份成 <檔名>.bak-V4INTEG-<時間> 再換新；
#      兩者都不是（有人在 Jetson 上改過）→ 停下，不覆蓋
#   4. bundle_v4/：weights.pt、reference.pt 從套件複製；CLIP 從 bundle/ 複製（同一份檔案，用 md5 確認）
#   5. 全部核對 md5、編譯檢查；成功時建立 <套件>/install.ok
# 不會解鎖、不會讓馬達轉、不改 PX4 參數、不動 bundle/（v2）與 bundle_v1/。
set -euo pipefail
K=${1:?用法：bash jetson_install_v4.sh <套件資料夾>}
cd ~/drone_ws_jeremy/orbit_policy
TS=$(date +%Y%m%d-%H%M%S)
FILES="orbit_runtime.py parity_check.py orbit_flight.launch.py orbit_flight_node.py USAGE.md"
echo "# $(date '+%F %T') 開始安裝 v4（套件 $K）"
if ps -eo cmd | grep -E "orbit_flight|policy_worker|mavros_node|ros2 launch|parity_check|rate_sign_test" | grep -v -E "grep|jetson_install_v4"; then
  echo "[停止] 有飛行相關程式在跑（上面那幾行）"; exit 2
fi
(cd "$K" && md5sum -c --quiet NEW.md5) || { echo "[停止] 套件檔案的 md5 不對（傳輸不完整？）"; exit 2; }
want() { grep "  $1\$" "$K/$2" | cut -c1-32; }
for f in $FILES; do
  cur=$(md5sum "$f" | cut -c1-32)
  if [ "$cur" != "$(want "$f" NEW.md5)" ] && [ "$cur" != "$(want "$f" ORIG.md5)" ]; then
    echo "[停止] $f 不是部署前的原版、也不是新版（md5 $cur）：有人在 Jetson 上改過，不覆蓋"; exit 2
  fi
done
for f in $FILES; do
  if [ "$(md5sum "$f" | cut -c1-32)" = "$(want "$f" NEW.md5)" ]; then
    echo "已是新版 $f"
  else
    cp -p "$f" "$f.bak-V4INTEG-$TS" && cp "$K/$f" "$f" && echo "更新 $f（原版備份成 $f.bak-V4INTEG-$TS）"
  fi
done
mkdir -p bundle_v4
for f in weights.pt reference.pt; do
  if [ -f "bundle_v4/$f" ] && [ "$(md5sum "bundle_v4/$f" | cut -c1-32)" = "$(want "bundle_v4/$f" NEW.md5)" ]; then
    echo "已有 bundle_v4/$f"
  else
    cp "$K/bundle_v4/$f" "bundle_v4/$f" && echo "放上 bundle_v4/$f"
  fi
done
[ -d bundle_v4/clip-vit-base-patch16 ] || { cp -a bundle/clip-vit-base-patch16 bundle_v4/ && echo "從 bundle/ 複製 CLIP"; }
md5sum -c --quiet "$K/NEW.md5" && echo "程式檔與 bundle_v4 的權重、比對紀錄：md5 全部和桌機相同"
(cd bundle_v4/clip-vit-base-patch16 && md5sum -c --quiet "$K/CLIP.md5") && echo "CLIP 檔：md5 和桌機相同"
for f in orbit_runtime.py parity_check.py orbit_flight_node.py; do env/bin/python -m py_compile "$f"; done
/usr/bin/python3 -m py_compile orbit_flight.launch.py
echo "編譯檢查 OK"
touch "$K/install.ok"
echo "# $(date '+%F %T') 安裝完成"
