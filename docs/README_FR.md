<div align="center">

# 🎙️ VoxDub Studio

### Doublage Vidéo IA Open-Source, Traduction de Sous-titres & Clonage Vocal — Prêt pour Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/babiessilky-design/VoxDub/blob/main/VoxDub_Colab.ipynb)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](../LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Gradio WebUI](https://img.shields.io/badge/Interface-Gradio%20WebUI-FF7C00.svg)](../webui.py)

[**English**](../README.md) | **Français** | [**中文**](README_CN.md)

</div>

---

**VoxDub Studio** permet de traduire, sous-titrer et **doubler automatiquement n'importe quelle vidéo** (fichier local ou lien **YouTube / TikTok / X**) avec **conservation de la musique de fond** et **clonage vocal zero-shot**, le tout depuis une **interface Web Gradio** exécutable gratuitement sur **Google Colab (GPU T4)**.

> Basé sur le moteur open-source [pyVideoTrans](https://github.com/jianchang512/pyvideotrans) (GPL-v3), amélioré pour offrir une expérience clé en main sur Google Colab.

---

## 🚀 Lancer gratuitement sur Google Colab (en 1 clic)

1. Clique sur le bouton **Open in Colab** ci-dessus.
2. Active le GPU gratuit : **Exécution → Modifier le type d'exécution → GPU T4**.
3. Exécute **l'étape 1** (vérification GPU + option de sauvegarde automatique sur Google Drive).
4. Exécute **l'étape 2** (installation automatique dans un environnement Python 3.10 isolé via `uv` + détection CUDA/cuDNN + FFmpeg + `yt-dlp`).
5. Exécute **l'étape 3** : choisis `UI_LANGUAGE = "fr"` et le tunnel (`gradio` ou `cloudflare`), puis clique sur le lien public qui s'affiche !

---

## ✨ Fonctionnalités clés

- **⚡ 7 Préréglages moteurs en 1 clic** : *Edge-TTS (Rapide Gratuit)*, **OmniVoice (Clonage)**, **ChatterBox Multilingue**, **Fish Audio S2-Pro (Local FP16)**, **Kokoro Studio (Local natif)**, **F5-TTS (Clonage)** et *Cinéma (garder la musique)*.
- **🎙️ Bibliothèque de Voix interactive** : **11 voix intégrées (FR / EN / ZH)** dont `ref_homme_fr.wav`, `ref_femme_fr.wav`, `cosy.wav` & `f5-tts_nverguo.wav`, écoute directe dans le navigateur, ajout par fichier ou micro (conversion auto WAV 24 kHz mono) et scan automatique de `f5-tts/` et `voice_library/`.
- **👥 Diarisation Multi-Locuteurs** : activable directement dans l'interface (`built`, `pyannote`, `nemotron-3`) avec champ `YOUR_HF_TOKEN` intégré dans le notebook Colab.
- **🔗 Import direct par URL** : colle un lien YouTube, TikTok, X ou MP4 directement dans l'interface WebUI (`yt-dlp` intégré).
- **💾 Sauvegarde Google Drive & Cache modèles** : ne retélécharge plus Whisper, OmniVoice ou ChatterBox entre deux sessions Colab.
- **🌐 Double tunnel public** : lien Gradio (`*.gradio.live`) ou **Cloudflare Tunnel (`*.trycloudflare.com`)** ultra-rapide si Gradio est lent.

---

## 💻 Installation locale

```bash
git clone https://github.com/babiessilky-design/VoxDub.git
cd VoxDub
uv sync --python 3.10 --no-dev
uv pip install yt-dlp

# Lancer l'interface WebUI en français
uv run webui.py --lang fr
```

---

## 📜 Licence & Crédits

Distribué sous licence **GPL-v3** ([LICENSE](../LICENSE)), basé sur [pyVideoTrans](https://github.com/jianchang512/pyvideotrans).
