#!/usr/bin/env bash
# =============================================================================
# VoxDub Studio — Google Colab & Headless Linux One-Click Setup Script
# Creates an isolated Python 3.10 environment via `uv`, installs system media
# tools + fonts, verifies CUDA compatibility, and installs optional extras.
# =============================================================================
set -Eeuo pipefail

trap 'echo "❌ Setup failed on line $LINENO: $BASH_COMMAND (exit $?)" >&2' ERR

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

echo "============================================================"
echo "  🎙️ VoxDub Studio — Environment Setup"
echo "============================================================"

# 1. System packages (FFmpeg, rubberband, audio libs, Qt headless libs, fonts)
echo "[1/4] Installing system dependencies..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq || echo "⚠️  apt-get update returned a warning, continuing..."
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

echo "Using uv: $(uv --version)"
uv python install 3.10

# 3. Sync isolated Python 3.10 virtual environment
echo "[3/4] Installing VoxDub Python dependencies (this takes ~2-4 min on first run)..."
if ! uv sync --python 3.10 --no-dev --frozen; then
  echo "⚠️  uv sync --frozen failed, retrying without --frozen..."
  if ! uv sync --python 3.10 --no-dev; then
    echo "⚠️  uv sync failed, falling back to uv venv + uv pip install..."
    rm -rf .venv
    uv venv --python 3.10 .venv
    uv pip install --python .venv/bin/python -r pyproject.toml
  fi
fi

# Install essential Colab helpers cleanly (do not upgrade pinned torch/numpy)
echo "📦 Installing yt-dlp & CUDA runtime libs..."
uv pip install --python .venv/bin/python --no-deps yt-dlp || \
  uv pip install --python .venv/bin/python yt-dlp || \
  echo "⚠️  yt-dlp install failed (optional URL downloader may not work)"
uv pip install --python .venv/bin/python nvidia-cublas-cu12 nvidia-cudnn-cu12 || \
  echo "⚠️  Could not install nvidia-cublas-cu12/cudnn-cu12 via uv"

# Install optional local TTS extras individually so a PyPI conflict never aborts setup
echo "🎧 Installing optional local TTS extras (Kokoro & Fish Audio S2-Pro deps)..."
for pkg in "kokoro>=0.9.4" soundfile ormsgpack loguru pyrootutils descript-audio-codec; do
  uv pip install --python .venv/bin/python "$pkg" || \
    echo "⚠️  Optional package '$pkg' failed to install — continuing without aborting setup."
done

# Clone Fish Speech runtime for native local FP16 Fish Audio S2-Pro
if [ ! -d "$REPO_DIR/fish_speech" ]; then
  echo "🐟 Setting up Fish Speech runtime (Fish Audio S2-Pro local FP16)..."
  git clone --depth 1 https://github.com/fishaudio/fish-speech.git "$REPO_DIR/fish_speech" || \
    echo "⚠️  Could not clone fish_speech (Fish Audio local mode skipped)."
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
      --index-url https://download.pytorch.org/whl/cu124 || true
    .venv/bin/python -c "import torch; print('CUDA Ready:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
  fi
else
  echo "ℹ️  No NVIDIA GPU detected — running in CPU mode. (In Colab: Runtime → Change runtime type → T4 GPU)"
fi

echo ""
echo "✅ VoxDub Studio installation complete!"
