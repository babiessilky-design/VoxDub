#!/usr/bin/env bash
# =============================================================================
# VoxDub Studio — Google Colab & Headless Linux One-Click Setup Script
# Creates an isolated Python 3.10 environment via `uv`, installs system media
# tools + fonts, verifies CUDA compatibility, and installs yt-dlp.
# =============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

echo "============================================================"
echo "  🎙️ VoxDub Studio — Environment Setup"
echo "============================================================"

# 1. System packages (FFmpeg, rubberband, audio libs, Qt headless libs, fonts)
echo "[1/4] Installing system dependencies..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  ffmpeg \
  espeak-ng \
  rubberband-cli \
  libsndfile1 \
  libsndfile1-dev \
  libxkbcommon-x11-0 \
  libdbus-1-3 \
  fontconfig \
  fonts-noto-cjk \
  fonts-liberation \
  fonts-dejavu \
  curl >/dev/null
fc-cache -f >/dev/null 2>&1 || true

# 2. Install `uv` if missing
echo "[2/4] Setting up uv & Python 3.10..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

uv python install 3.10

# 3. Sync isolated Python 3.10 virtual environment
echo "[3/4] Installing VoxDub Python dependencies (this takes ~2-4 min on first run)..."
uv sync --python 3.10 --no-dev
uv pip install --python .venv/bin/python yt-dlp "kokoro>=0.9.4" soundfile ormsgpack loguru pyrootutils descript-audio-codec nvidia-cublas-cu12 nvidia-cudnn-cu12

# Clone Fish Speech runtime for native local FP16 Fish Audio S2-Pro
if [ ! -d "$REPO_DIR/fish_speech" ]; then
  echo "🐟 Setting up Fish Speech runtime (Fish Audio S2-Pro local FP16)..."
  git clone --depth 1 https://github.com/fishaudio/fish-speech.git "$REPO_DIR/fish_speech" || true
fi

# 4. Smart CUDA verification for Colab T4 / L4 / A100 drivers
echo "[4/4] Verifying GPU / CUDA acceleration..."
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  if ! .venv/bin/python -c "import torch; assert torch.cuda.is_available(); _ = torch.zeros(1, device='cuda'); print('CUDA OK:', torch.cuda.get_device_name(0))" 2>/dev/null; then
    echo "⚠️  Default CUDA 12.8 wheel incompatible with host NVIDIA driver — switching to CUDA 12.6 wheel..."
    uv pip install --python .venv/bin/python --force-reinstall \
      torch==2.7.1 torchaudio==2.7.1 \
      --index-url https://download.pytorch.org/whl/cu126 || \
    uv pip install --python .venv/bin/python --force-reinstall \
      torch==2.6.0 torchaudio==2.6.0 \
      --index-url https://download.pytorch.org/whl/cu124
    .venv/bin/python -c "import torch; print('CUDA Ready:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
  fi
else
  echo "ℹ️  No NVIDIA GPU detected — running in CPU mode. (In Colab: Runtime → Change runtime type → T4 GPU)"
fi

echo ""
echo "✅ VoxDub Studio installation complete!"
