<div align="center">

# 🎙️ VoxDub Studio

### Open-Source AI Video Dubbing, Subtitle Translation & Zero-Shot Voice Cloning — Ready for Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/babiessilky-design/VoxDub/blob/main/VoxDub_Colab.ipynb)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Gradio WebUI](https://img.shields.io/badge/Interface-Gradio%20WebUI-FF7C00.svg)](webui.py)
[![GPU](https://img.shields.io/badge/Colab-Free%20T4%20GPU-76B900.svg?logo=nvidia&logoColor=white)](VoxDub_Colab.ipynb)

**English** | [**Français**](docs/README_FR.md) | [**中文**](docs/README_CN.md) | [**WebUI Guide**](docs/webui.md) | [**CLI Docs**](docs/cli.md)

</div>

---

**VoxDub Studio** turns any video (local file, **YouTube**, **TikTok**, **X**, or direct link) into a fully **dubbed & subtitled** video in another language — with optional **background music preservation** and **zero-shot voice cloning** — directly inside a sleek **Gradio WebUI** on **Google Colab's free GPU** or your local machine.

> Built on top of the open-source [pyVideoTrans](https://github.com/jianchang512/pyvideotrans) engine (GPL-v3), supercharged with a Colab-first Studio WebUI, one-click presets, direct URL importing, browser voice-clone uploads, Google Drive persistence, and Cloudflare/Gradio tunneling.

---

## ✨ What Makes VoxDub Studio Stand Out

| Feature | Description |
| :--- | :--- |
| ☁️ **1-Click Google Colab** | Isolated Python 3.10 setup via `uv`, auto-fixes Colab CUDA/cuDNN driver mismatches (`T4 / L4 / A100`), zero dependency hell. |
| 🌐 **Dual Public Tunnels** | Instant **`*.gradio.live`** share link **or** blazing-fast **Cloudflare Quick Tunnel (`*.trycloudflare.com`)** fallback. |
| 🔗 **Direct Video URL Import** | Paste a **YouTube, TikTok, X**, or direct video URL right inside the WebUI (`yt-dlp` built in) — no slow browser uploads needed. |
| ⚡ **7 One-Click Engine Presets** | Switch instantly between **Edge-TTS (Fast Free)**, **OmniVoice Clone**, **ChatterBox Multilingual**, **Fish Audio S2-Pro (Local FP16)**, **Kokoro Studio (Local)**, **F5-TTS Clone**, and **Cinema (Keep BGM)**. |
| 🎙️ **Interactive Voice Library** | **11 built-in FR / EN / ZH voices** (incl. `ref_homme_fr`, `ref_femme_fr`, `cosy`, `f5-tts_nverguo`) + browser audio preview, file upload or microphone recording (auto-converted to 24 kHz mono WAV), and automatic scanning of `f5-tts/` & `voice_library/`. |
| 👥 **Multi-Speaker Diarization** | Toggle speaker diarization (`built`, `pyannote`, `nemotron-3-diarization`) directly in the WebUI + built-in `YOUR_HF_TOKEN` Colab field. |
| 💾 **Google Drive Sync & Cache** | Auto-save dubbed MP4s & SRTs to Drive and cache Whisper/TTS models across Colab sessions for 5× faster startups. |
| 🌍 **Multilingual Studio UI** | Native **English**, **French (`--lang fr`)**, and **Chinese (`--lang zh`)** interface. |

---

## 🚀 Run Free on Google Colab (30 Seconds to Start)

Click the button below to launch **VoxDub Studio** on a free Google Colab GPU:

<p align="center">
  <a href="https://colab.research.google.com/github/babiessilky-design/VoxDub/blob/main/VoxDub_Colab.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" height="36"/>
  </a>
</p>

1. **Select a GPU**: In Colab, go to **Runtime → Change runtime type → T4 GPU**.
2. **Run Cell 1**: Checks your GPU and optionally mounts **Google Drive** (for persistent outputs & model cache).
3. **Run Cell 2**: Automatically installs FFmpeg, fonts, `uv`, Python 3.10, PyTorch CUDA, and `yt-dlp` (~2–4 min first time).
4. **Run Cell 3**: Choose your UI language (`en` / `fr` / `zh`) and tunnel (`gradio` or `cloudflare`), then click the public URL!

---

## 🧠 Supported AI Engines (Free Local + Cloud APIs)

| Stage | Built-in Free / Local Engines | Cloud & Commercial APIs |
| :--- | :--- | :--- |
| **Speech Recognition (ASR)** | **Faster-Whisper** (`large-v3-turbo`), OpenAI Whisper, Qwen-ASR, FunASR, HuggingFace ASR | OpenAI, Deepgram, ElevenLabs, Gemini, Google STT, Bailian |
| **Subtitle Translation** | **Google Translate**, Microsoft Translate, **M2M100** (offline), Local LLM / Ollama | DeepSeek, ChatGPT, Claude, Gemini, DeepL, OpenRouter |
| **AI Dubbing & Voice Cloning** | **OmniVoice** (ultra-stable clone), **Fish Audio S2-Pro** (local FP16 Dual-AR), **ChatterBox Multilingual**, **Kokoro Studio** (native local neural TTS), **F5-TTS**, **Edge-TTS**, Qwen3-TTS, MOSS-TTS, Piper, gTTS | ElevenLabs, OpenAI TTS, Gemini TTS, Azure, FishAudio Cloud, MiniMax |
| **Audio & Video Polish** | **UVR / Roformer Vocal & BGM Separation**, Noise Reduction, Auto Audio/Video Sync, Custom ASS Hard/Soft Subtitles | — |

---

## 💻 Local & Server Deployment

### Option 1: Quick Launch with `uv` (Recommended)

**Prerequisites:** [FFmpeg](https://ffmpeg.org/download.html) + [`uv`](https://docs.astral.sh/uv/)

```bash
git clone https://github.com/babiessilky-design/VoxDub.git
cd VoxDub
uv sync --python 3.10 --no-dev
uv pip install yt-dlp

# Launch Studio WebUI (English)
uv run webui.py

# Launch in French with a public share link
uv run webui.py --lang fr --share

# Custom output directory + optional password protection
uv run webui.py --lang en --output-dir ./my_dubs --auth admin:secret
```

### Option 2: Docker (CPU or NVIDIA GPU)

```bash
# Build (add --build-arg USE_CUDA=true for NVIDIA GPU)
docker build -t voxdub-studio .

# Run WebUI on port 7860
docker run -d -p 7860:7860 \
  -v ./output:/app/output \
  --name voxdub voxdub-studio
```

### Option 3: Desktop App & Headless CLI

VoxDub preserves full compatibility with the original desktop GUI (`sp.py`) and CLI (`cli.py`):

```bash
# Desktop GUI
uv run sp.py

# Headless CLI video dubbing
uv run cli.py --task vtv --name "./video.mp4" \
  --source_language_code en --target_language_code fr \
  --voice_role "fr-FR-HenriNeural" --cuda
```

---

## ⚙️ WebUI CLI Flags

| Flag | Description |
| :--- | :--- |
| `--colab` | Enable Colab mode (auto-enables public `--share`, disables local browser popup). |
| `--lang <en\|fr\|zh>` | Set the WebUI interface language (`en` by default). |
| `--output-dir <path>` | Save dubbed videos, audio, and SRT files to a custom folder (e.g. Google Drive). |
| `--share` / `--no-share` | Enable or disable Gradio's public `*.gradio.live` link. |
| `--auth <user:pass>` | Protect the public WebUI with a username and password. |
| `--host` / `--port` | Bind address and port (default `0.0.0.0:7860`). |

---

## 🤝 Credits & License

- **License**: Distributed under the **GNU General Public License v3.0 (GPL-v3)** — see [LICENSE](LICENSE).
- **Upstream Engine**: Built on [pyVideoTrans](https://github.com/jianchang512/pyvideotrans) by `jianchang512`. All upstream GPL-v3 licensing terms and third-party model licenses continue to apply.

---

<div align="center">

If **VoxDub Studio** helps you dub your videos faster, consider giving it a ⭐ **Star** on GitHub!

</div>
