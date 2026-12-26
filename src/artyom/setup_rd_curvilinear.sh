#!/usr/bin/env bash
# Sets up the authors' 3D solver RD-Curvilinear (https://github.com/LANEvol/RD-Curvilinear) inside WSL/Ubuntu,
# without installing anything system-wide and without the CUDA toolkit.
#
# The binary needs: an NVIDIA GPU + driver (in WSL2 the Windows driver provides it), CUDA 11 cuBLAS/cuSPARSE,
# OpenCV 4.2 core and TBB 2 (the versions of Ubuntu 20.04). Everything goes into ./third_party next to this script.
# Download size: roughly 0.6 GB (mostly the CUDA 11 cuBLAS wheel).
#
# Usage:   bash setup_rd_curvilinear.sh        then, in every new terminal:  source third_party/env.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THIRD_PARTY="$HERE/third_party"
mkdir -p "$THIRD_PARTY/downloads" "$THIRD_PARTY/libs"
cd "$THIRD_PARTY"

echo "== 1. Authors' solver repository"
if [ ! -d RD-Curvilinear ]; then
    git clone --depth 1 https://github.com/LANEvol/RD-Curvilinear.git
fi
chmod +x RD-Curvilinear/build/RD_Curvilinear

echo "== 2. CUDA 11 cuBLAS and cuSPARSE (pip wheels, only unpacked, not installed)"
if ! python3 -m pip --version >/dev/null 2>&1; then
    echo "pip is missing: run  sudo apt install python3-pip  and start this script again"; exit 1
fi
python3 -m pip download --no-deps -d downloads nvidia-cublas-cu11==11.11.3.6 nvidia-cusparse-cu11==11.7.5.86
python3 - <<'EOF'
import glob, zipfile
for wheel in glob.glob("downloads/nvidia_*cu11*.whl"):
    zipfile.ZipFile(wheel).extractall("libs/cuda11")
EOF

echo "== 3. OpenCV 4.2 core and TBB 2 from Ubuntu 20.04 packages (only unpacked)"
UBUNTU=http://archive.ubuntu.com/ubuntu/pool/universe
curl -sSfL -o downloads/libopencv-core4.2.deb "$UBUNTU/o/opencv/libopencv-core4.2_4.2.0+dfsg-5_amd64.deb"
curl -sSfL -o downloads/libtbb2.deb "$UBUNTU/t/tbb/libtbb2_2020.1-2_amd64.deb"
dpkg-deb -x downloads/libopencv-core4.2.deb libs/focal
dpkg-deb -x downloads/libtbb2.deb libs/focal

echo "== 4. Environment file"
LIBRARY_PATH="$THIRD_PARTY/libs/cuda11/nvidia/cublas/lib:$THIRD_PARTY/libs/cuda11/nvidia/cusparse/lib:$THIRD_PARTY/libs/focal/usr/lib/x86_64-linux-gnu"
cat > env.sh <<EOF
# source this file before running RD_Curvilinear by hand (the notebook sets the same path itself)
export RD_CURVILINEAR_BINARY="$THIRD_PARTY/RD-Curvilinear/build/RD_Curvilinear"
export RD_CURVILINEAR_LIBRARY_PATH="$LIBRARY_PATH"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$LIBRARY_PATH:\${LD_LIBRARY_PATH:-}"
EOF

echo "== 5. Checks"
# shellcheck disable=SC1091
source env.sh
if ldd "$RD_CURVILINEAR_BINARY" | grep -q "not found"; then
    echo "Missing libraries:"; ldd "$RD_CURVILINEAR_BINARY" | grep "not found"; exit 1
fi
echo "All shared libraries found."
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
else
    echo "nvidia-smi not found: the GPU is not visible in WSL. Install/update the NVIDIA Windows driver (WSL support)"
    echo "and run 'wsl --update' in Windows PowerShell; the solver cannot run without it."
fi
echo "Done. Test the authors' example with:"
echo "  source $THIRD_PARTY/env.sh && cd $THIRD_PARTY/RD-Curvilinear/example && \$RD_CURVILINEAR_BINARY controlFile.txt"
