#!/bin/bash
# 在 Jetson（Orin Nano Super，L4T R36.4.7 / JetPack 6.2）上建立繞圈 policy 專用的 conda 環境：<本資料夾>/env
#
# 為什麼需要：這台 Jetson 的系統 CUDA 函式庫被「ARM 伺服器版（sbsa）」蓋掉了
#   （/etc/apt/sources.list.d/cuda-ubuntu2204-sbsa.list；2026-04-22 起 apt 更新把 libcublas-12-6、cuda-cudart-12-6、
#    libcudnn9-cuda-12 換成 sbsa 版），PyTorch 一用 cuBLAS／cuDNN 就失敗（CUBLAS_STATUS_ALLOC_FAILED）。
# 這個腳本不動系統：把 JetPack 官方（repo.download.nvidia.com/jetson）的 Jetson 版函式庫解開放進本環境，
# 只有啟動本環境時才用它們。也設定 PYTHONNOUSERSITE=1，不讓 ~/.local 的 pip 套件（含 CUDA 13 的 nvidia-*）混進來。
#
# 用法：bash setup_jetson_env.sh            （約 20 分鐘，大部分是下載；可重複執行）
#       之後：source ~/miniconda3/bin/activate <本資料夾>/env
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ENV="$HERE/env"
CONDA=${CONDA:-$HOME/miniconda3/bin/conda}
DL="$HERE/.downloads"
TORCH_URL="https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl"
JETSON_REPO="https://repo.download.nvidia.com/jetson/common"
# JetPack r36.4 套件庫裡的 Jetson 版（與 sbsa 版同名同版號，但檔案不同；SHA256 取自 apt 索引）
DEBS="pool/main/libc/libcublas/libcublas-12-6_12.6.1.4-1_arm64.deb 3ff5d9c20e8cf1b8fd36841271846f2d2de23aaca9bf2e9213d5dac8e6488693
pool/main/c/cuda-cudart/cuda-cudart-12-6_12.6.68-1_arm64.deb 54456ed3372670d6a6d7e19d5971ec234800fe620dfb822aa751bc7d80f2a516
pool/main/c/cudnn/libcudnn9-cuda-12_9.3.0.75-1_arm64.deb 0f3a869f4b9f5c20912acfb043c911f210304a554de27c71346638ac73c96377"

echo "== 1/4 conda 環境（conda-forge，Python 3.10 = NVIDIA 這版 PyTorch 的版本）"
if [ ! -x "$ENV/bin/python" ]; then
  "$CONDA" create -y -q -p "$ENV" -c conda-forge --override-channels python=3.10 pip
fi

echo "== 2/4 PyTorch（NVIDIA 官方 Jetson 版，與系統 ~/.local 那份相同）、transformers（只用 CLIP 影像編碼器）"
export PYTHONNOUSERSITE=1
"$ENV/bin/pip" install -q --no-cache-dir "numpy==1.24.4" "$TORCH_URL" "transformers==4.46.3" "safetensors" "pyyaml"

echo "== 3/4 Jetson 版 cuBLAS / cudart / cuDNN → $ENV/lib/tegra-cuda"
mkdir -p "$DL" "$ENV/lib/tegra-cuda"
TMP=$(mktemp -d)
echo "$DEBS" | while read -r path sha; do
  f="$DL/$(basename "$path")"
  [ -f "$f" ] || wget -q "$JETSON_REPO/$path" -O "$f"
  echo "$sha  $f" | sha256sum -c --quiet -
  dpkg-deb -x "$f" "$TMP"
done
cp -a "$TMP"/usr/local/cuda-12.6/targets/aarch64-linux/lib/lib{cublas,cublasLt,cudart}.so.12* "$ENV/lib/tegra-cuda/"
cp -a "$TMP"/usr/lib/aarch64-linux-gnu/libcudnn*.so.9* "$ENV/lib/tegra-cuda/"
rm -rf "$TMP"

echo "== 4/4 啟動時的設定（只在本環境有效）"
mkdir -p "$ENV/etc/conda/activate.d" "$ENV/etc/conda/deactivate.d"
cat > "$ENV/etc/conda/activate.d/orbit_policy.sh" <<'EOS'
export _ORBIT_OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export _ORBIT_OLD_PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/tegra-cuda${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1
EOS
cat > "$ENV/etc/conda/deactivate.d/orbit_policy.sh" <<'EOS'
export LD_LIBRARY_PATH="$_ORBIT_OLD_LD_LIBRARY_PATH"; [ -z "$LD_LIBRARY_PATH" ] && unset LD_LIBRARY_PATH
export PYTHONNOUSERSITE="$_ORBIT_OLD_PYTHONNOUSERSITE"; [ -z "$PYTHONNOUSERSITE" ] && unset PYTHONNOUSERSITE
unset _ORBIT_OLD_LD_LIBRARY_PATH _ORBIT_OLD_PYTHONNOUSERSITE
EOS

echo "== 驗證"
source "$HOME/miniconda3/bin/activate" "$ENV"
python - <<'EOF'
import re, torch, transformers
a = torch.randn(512, 512, device="cuda"); b = a @ a
c = torch.nn.functional.conv2d(torch.randn(1, 3, 64, 64, device="cuda"), torch.randn(8, 3, 3, 3, device="cuda"))
torch.cuda.synchronize()
libs = sorted({l.split()[-1] for l in open("/proc/self/maps") if re.search(r"lib(cublas|cudnn|cudart)\.so", l)})
print("torch", torch.__version__, "| transformers", transformers.__version__, "| 矩陣乘法、卷積 OK")
print("實際載入：", *libs, sep="\n  ")
assert all("tegra-cuda" in p for p in libs), "載入的不是 Jetson 版函式庫"
EOF
echo "完成：source ~/miniconda3/bin/activate $ENV"
