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

- **⚡ 4 Préréglages en 1 clic** : *Doublage Rapide Gratuit*, *Cinéma (garder la musique)*, *Clonage Vocal (F5-TTS)*, *Sous-titres Uniquement*.
- **🔗 Import direct par URL** : colle un lien YouTube, TikTok, X ou MP4 directement dans l'interface WebUI (`yt-dlp` intégré).
- **🎙️ Clonage vocal depuis le navigateur** : importe un extrait vocal (`.wav / .mp3 / .m4a`) directement dans l'onglet *Audio de référence* (conversion automatique en WAV 24 kHz mono).
- **💾 Sauvegarde Google Drive & Cache modèles** : ne retélécharge plus Whisper ou F5-TTS entre deux sessions Colab.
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
