import base64
import importlib.util
import os
import sys
import threading
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import requests
import soundfile as sf

from videotrans.configure.config import ROOT_DIR, logger, params, tr
from videotrans.configure.excepts import StopTask
from videotrans.tts._base import BaseTTS
from videotrans.util.help_misc import vail_file
from videotrans.util.help_role import get_f5tts_role

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("FISH_MAX_SEQ_LEN", "4096")

_FISH_LOCK = threading.Lock()
_FISH_MODEL_CACHE = None
_FISH_DECODE_FN = None
_FISH_DECODER_CACHE = None
_FISH_PROMPT_CACHE: Dict[str, object] = {}


def _ensure_fish_speech_path() -> None:
    """Expose cloned fish_speech repository directory on sys.path if present."""
    for candidate in (
        Path(ROOT_DIR) / "fish_speech",
        Path(ROOT_DIR) / "fish_speech" / "fish_speech",
        Path("/content/VoxDub/fish_speech"),
    ):
        cand_str = str(candidate)
        if candidate.is_dir() and cand_str not in sys.path:
            sys.path.insert(0, cand_str)


def _fish_local_available() -> bool:
    _ensure_fish_speech_path()
    return importlib.util.find_spec("fish_speech") is not None


def _load_direct_codec(codec_checkpoint_path: str, device: str, precision):
    """Hydra-free pure-Python instantiation of the Fish Audio S2-Pro DAC codec."""
    import torch
    from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations

    try:
        from fish_speech.models.dac.modded_dac import (
            DAC,
            ModelArgs,
            WindowLimitedTransformer,
        )
        from fish_speech.models.dac.rvq import DownsampleResidualVectorQuantize
    except ImportError:
        from fish_speech.fish_speech.models.dac.modded_dac import (
            DAC,
            ModelArgs,
            WindowLimitedTransformer,
        )
        from fish_speech.fish_speech.models.dac.rvq import (
            DownsampleResidualVectorQuantize,
        )

    transformer_general_config = partial(
        ModelArgs,
        block_size=8192,
        n_local_heads=-1,
        head_dim=64,
        rope_base=10000,
        norm_eps=1e-5,
        dropout_rate=0.1,
        attn_dropout_rate=0.1,
        channels_first=True,
    )
    post_cfg = ModelArgs(
        block_size=2048,
        n_layer=8,
        n_head=16,
        dim=1024,
        intermediate_size=3072,
        n_local_heads=-1,
        head_dim=64,
        rope_base=10000,
        norm_eps=1e-5,
        dropout_rate=0.1,
        attn_dropout_rate=0.1,
        channels_first=True,
    )
    pre_cfg = ModelArgs(
        block_size=2048,
        n_layer=8,
        n_head=16,
        dim=1024,
        intermediate_size=3072,
        n_local_heads=-1,
        head_dim=64,
        rope_base=10000,
        norm_eps=1e-5,
        dropout_rate=0.1,
        attn_dropout_rate=0.1,
        channels_first=True,
    )
    quantizer = DownsampleResidualVectorQuantize(
        input_dim=1024,
        n_codebooks=9,
        codebook_size=1024,
        codebook_dim=8,
        quantizer_dropout=0.5,
        downsample_factor=(2, 2),
        post_module=WindowLimitedTransformer(
            causal=True, window_size=128, input_dim=1024, config=post_cfg
        ),
        pre_module=WindowLimitedTransformer(
            causal=True, window_size=128, input_dim=1024, config=pre_cfg
        ),
        semantic_codebook_size=4096,
    )
    codec = DAC(
        sample_rate=44100,
        encoder_dim=64,
        encoder_rates=[2, 4, 8, 8],
        decoder_dim=1536,
        decoder_rates=[8, 8, 4, 2],
        encoder_transformer_layers=[0, 0, 0, 4],
        decoder_transformer_layers=[4, 0, 0, 0],
        transformer_general_config=transformer_general_config,
        quantizer=quantizer,
    )

    state_dict = torch.load(
        codec_checkpoint_path, map_location="cpu", mmap=True, weights_only=True
    )
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    if any("generator" in k for k in state_dict):
        state_dict = {
            k.replace("generator.", ""): v
            for k, v in state_dict.items()
            if "generator." in k
        }
    rebuilt_buffers = {
        f"{name}.{buffer}" if name else buffer
        for name, module in codec.named_modules()
        for buffer in module._non_persistent_buffers_set
    }
    state_dict = {k: v for k, v in state_dict.items() if k not in rebuilt_buffers}
    codec.load_state_dict(state_dict, strict=True)
    codec.eval()
    for module in list(codec.modules()):
        if is_parametrized(module, "weight"):
            remove_parametrizations(module, "weight", leave_parametrized=True)
        elif hasattr(module, "weight_g"):
            torch.nn.utils.remove_weight_norm(module)
    codec.to(device=device, dtype=precision)
    return codec


def _load_fish_local_models(local_dir: str, device: str):
    """Load and cache Fish Audio S2-Pro Dual-AR Transformer & DAC Codec in FP16."""
    global _FISH_MODEL_CACHE, _FISH_DECODE_FN, _FISH_DECODER_CACHE
    import torch

    with _FISH_LOCK:
        if (
            _FISH_MODEL_CACHE is not None
            and _FISH_DECODER_CACHE is not None
            and _FISH_DECODE_FN is not None
        ):
            return _FISH_MODEL_CACHE, _FISH_DECODER_CACHE, _FISH_DECODE_FN

        _ensure_fish_speech_path()
        precision = torch.float16 if device.startswith("cuda") else torch.float32
        os.makedirs(local_dir, exist_ok=True)
        codec_file = os.path.join(local_dir, "codec.pth")

        if not os.path.exists(codec_file) or not os.listdir(local_dir):
            logger.info("Downloading Fish Audio S2-Pro weights (fishaudio/s2-pro)...")
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id="fishaudio/s2-pro",
                local_dir=local_dir,
                local_dir_use_symlinks=False,
            )

        if _FISH_MODEL_CACHE is None or _FISH_DECODE_FN is None:
            from fish_speech.models.text2semantic.inference import init_model

            logger.info(f"Loading Fish Audio S2-Pro Dual-AR Transformer ({precision}) on {device}...")
            model, decode_one_token = init_model(
                checkpoint_path=local_dir,
                device=device,
                precision=precision,
                compile=False,
            )
            _FISH_MODEL_CACHE = model
            _FISH_DECODE_FN = decode_one_token

        if _FISH_DECODER_CACHE is None and os.path.exists(codec_file):
            try:
                from fish_speech.models.text2semantic.inference import load_codec_model

                _FISH_DECODER_CACHE = load_codec_model(
                    codec_checkpoint_path=codec_file,
                    device=device,
                    precision=precision,
                )
            except Exception as e_hydra:
                logger.info(f"Falling back to Hydra-free direct DAC loader ({e_hydra})...")
                _FISH_DECODER_CACHE = _load_direct_codec(
                    codec_checkpoint_path=codec_file,
                    device=device,
                    precision=precision,
                )

        return _FISH_MODEL_CACHE, _FISH_DECODER_CACHE, _FISH_DECODE_FN


@dataclass(repr=False)
class FishTTS(BaseTTS):
    """Fish Audio S2-Pro TTS (MKtranslate-inspired 3-tier engine):
    1. Fish Audio Cloud API (if FISH_API_KEY / fishaudio_key is set)
    2. Local Fish Speech HTTP Server (if fishtts_url is running)
    3. Native In-Process Local FP16 Fish Audio S2-Pro (fish_speech + DAC codec)
    """

    def __post_init__(self):
        super().__post_init__()
        self.roledict = get_f5tts_role()
        raw_url = (params.get("fishtts_url", "") or "").strip().rstrip("/")
        if raw_url:
            self.api_url = (
                raw_url
                if raw_url.lower().startswith(("http://", "https://"))
                else f"http://{raw_url}"
            )
        else:
            self.api_url = os.environ.get("FISH_API_URL", "").strip()
        self.api_key = (
            os.environ.get("FISH_API_KEY", "").strip()
            or (params.get("fishaudio_key", "") or "").strip()
        )
        self.local_dir = str(Path(ROOT_DIR) / "models" / "models--fishaudio--s2-pro")
        self.use_local = _fish_local_available()

        if not self.use_local and not self.api_key and len(self.api_url) < 10:
            raise StopTask(
                "Fish Audio S2-Pro requires either local `fish_speech` (installed by colab_setup.sh), "
                "a running FishTTS HTTP server URL, or a Fish Audio API key."
            )
        if self.use_local:
            self.dub_nums = 1

    def _try_cloud_api(self, text: str, ref_wav: str, ref_text: str, out_wav: str) -> bool:
        if not self.api_key:
            return False
        payload = {
            "text": text,
            "format": "wav",
            "temperature": 0.7,
            "top_p": 0.7,
        }
        if ref_wav and os.path.isfile(ref_wav):
            with open(ref_wav, "rb") as f:
                payload["references"] = [
                    {
                        "audio": base64.b64encode(f.read()).decode("utf-8"),
                        "text": ref_text or "",
                    }
                ]
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "model": params.get("fishaudio_tts_model") or "s2-pro",
            "Content-Type": "application/json",
        }
        resp = requests.post(
            "https://api.fish.audio/v1/tts", json=payload, headers=headers, timeout=180
        )
        if resp.status_code == 200 and len(resp.content) > 500:
            with open(out_wav, "wb") as f:
                f.write(resp.content)
            return True
        return False

    def _try_http_server(self, text: str, ref_wav: str, ref_text: str, out_wav: str) -> bool:
        if not self.api_url or len(self.api_url) < 10:
            return False
        data = {
            "text": text,
            "format": "wav",
            "references": [
                {
                    "audio": self._audio_to_base64(ref_wav) if ref_wav else "",
                    "text": ref_text or "",
                }
            ],
        }
        response = requests.post(self.api_url, json=data, timeout=120)
        if response.status_code == 200 and len(response.content) > 500:
            with open(out_wav, "wb") as f:
                f.write(response.content)
            return True
        return False

    def _run_local_fp16(self, text: str, ref_wav: str, ref_text: str, out_wav: str) -> bool:
        import torch

        device = "cuda" if (self.is_cuda and torch.cuda.is_available()) else "cpu"
        seed = int(os.environ.get("FISH_SEED", "42"))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        clean_text = (text or "").strip()
        if not any(c.isalnum() for c in clean_text):
            sf.write(out_wav, np.zeros(int(44100 * 0.4), dtype=np.float32), 44100)
            return True
        if clean_text[-1] not in (".", "!", "?", ":", ";", "…", "。", "！", "？"):
            clean_text += "."

        model, decoder, decode_one_token = _load_fish_local_models(self.local_dir, device)
        if model is None or decoder is None:
            return False

        from fish_speech.models.text2semantic.inference import (
            decode_to_audio,
            encode_audio,
            generate_long,
        )

        with _FISH_LOCK:
            prompt_tokens = None
            if ref_wav and os.path.isfile(ref_wav):
                prompt_tokens = _FISH_PROMPT_CACHE.get(ref_wav)
                if prompt_tokens is None:
                    prompt_tokens = encode_audio(ref_wav, decoder, device)
                    _FISH_PROMPT_CACHE[ref_wav] = prompt_tokens

            with torch.inference_mode():
                generator = generate_long(
                    model=model,
                    device=device,
                    decode_one_token=decode_one_token,
                    text=clean_text,
                    prompt_text=ref_text or "Reference voice sample.",
                    prompt_tokens=(
                        [prompt_tokens]
                        if isinstance(prompt_tokens, torch.Tensor)
                        else (prompt_tokens or [])
                    ),
                    num_samples=1,
                    max_new_tokens=1024,
                    top_p=0.7,
                    top_k=30,
                    temperature=0.7,
                    compile=False,
                )
                audio_chunks = []
                for resp in generator:
                    if (
                        getattr(resp, "action", None) == "sample"
                        and getattr(resp, "codes", None) is not None
                        and resp.codes.size(1) > 0
                    ):
                        chunk = decode_to_audio(resp.codes.to(device), decoder)
                        audio_chunks.append(chunk.detach().cpu().float().numpy())
                        del chunk
                        del resp.codes
                del generator

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not audio_chunks:
            return False

        wav_out = np.concatenate(audio_chunks, axis=-1)
        max_val = float(np.abs(wav_out).max()) if wav_out.size > 0 else 0.0
        if max_val > 0.001:
            wav_out = (wav_out / max_val) * 0.96
        sf.write(out_wav, wav_out, 44100)
        return True

    def _run(self, data_item: Union[Dict, List, None], idx: int = -1) -> Union[str, None]:
        if vail_file(data_item["filename"]):
            return
        ref_wav, ref_text = self.get_ref_wav(data_item)
        raw_out = data_item["filename"] + "-fish.wav"
        text = data_item.get("text", "")

        # Priority 1: Fish Audio Cloud API (if API key configured)
        if self.api_key:
            try:
                if self._try_cloud_api(text, ref_wav, ref_text, raw_out):
                    self.convert_to_wav(raw_out, data_item["filename"])
                    return
            except Exception as e_cloud:
                logger.warning(f"[FishAudio] Cloud API failed ({e_cloud}), falling back...")

        # Priority 2: Local Fish Speech HTTP server (if configured & reachable)
        if self.api_url:
            try:
                if self._try_http_server(text, ref_wav, ref_text, raw_out):
                    self.convert_to_wav(raw_out, data_item["filename"])
                    return
            except requests.exceptions.ConnectionError:
                if not self.use_local:
                    raise StopTask(
                        f"[FishTTS] {tr('This channel needs deployed and started before available')}\n"
                        f"Tip: clone `fish_speech` locally (automatic on Colab) for zero-server S2-Pro FP16."
                    )
            except Exception as e_http:
                if not self.use_local:
                    raise
                logger.warning(f"[FishAudio] HTTP server failed ({e_http}), falling back to local FP16...")

        # Priority 3: Native In-Process Local FP16 Fish Audio S2-Pro
        if self.use_local:
            ok = self._run_local_fp16(text, ref_wav, ref_text, raw_out)
            if ok and os.path.exists(raw_out):
                self.convert_to_wav(raw_out, data_item["filename"])
                return

        raise StopTask(f"Fish Audio S2-Pro synthesis failed for segment: {text[:40]}")
