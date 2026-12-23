#!/usr/bin/env bash
set -eu

cd -- "$(dirname -- "$0")"
exe=./target/release/molchanica
if [[ ! -x "$exe" ]] || ! LC_ALL=C grep -aqF 'libcuest.so' "$exe"; then
    echo "Build Molchanica with CUDA in WSL first. Run cargo build --release in the repo." >&2
    exit 1
fi

# Use XWayland for the wgpu window under WSLg.
if [[ -n "${DISPLAY:-}" ]]; then
    unset WAYLAND_DISPLAY WAYLAND_SOCKET
fi

lib="$HOME/.local/lib/molchanica"
export CUDA_HOME=/usr/local/cuda
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$lib:$lib/pyscf/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Keep WSL preferences and tools separate from Windows.
export MOLCHANICA_DATA_DIR="${MOLCHANICA_DATA_DIR:-$HOME/.local/share/molchanica-wsl}"
mkdir -p "$MOLCHANICA_DATA_DIR"

exec "$exe" "$@"
