import importlib.util
import logging
import threading
from dataclasses import dataclass
from typing import Dict, List, Union

import numpy as np
import requests
import soundfile as sf
from tenacity import (
    after_log,
    before_log,
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_fixed,
)

from videotrans.configure.config import logger, params, settings, tr
from videotrans.configure.excepts import NO_RETRY_EXCEPT, StopTask
from videotrans.tts._base import BaseTTS
from videotrans.util.help_misc import vail_file

_KOKORO_PIPELINES_CACHE: Dict[str, object] = {}
_KOKORO_LOCK = threading.Lock()


def _kokoro_local_available() -> bool:
    return importlib.util.find_spec("kokoro") is not None


def _resolve_kokoro_lang_code(voice: str, language: str = "") -> str:
    """Map Kokoro voice prefix or target language to Kokoro KPipeline lang_code."""
    v = (voice or "").strip().lower()
    if v.startswith(("af_", "am_")):
        return "a"
    if v.startswith(("bf_", "bm_")):
        return "b"
    if v.startswith(("ff_", "fm_")):
        return "f"
    if v.startswith(("ef_", "em_")):
        return "e"
    if v.startswith(("if_", "im_")):
        return "i"
    if v.startswith(("pf_", "pm_")):
        return "p"
    if v.startswith(("jf_", "jm_")):
        return "j"
    if v.startswith(("zf_", "zm_")):
        return "z"
    if v.startswith(("hf_", "hm_")):
        return "h"

    lang2 = (language or "").strip().lower().split("-")[0]
    return {
        "en": "a",
        "fr": "f",
        "es": "e",
        "it": "i",
        "pt": "p",
        "ja": "j",
        "zh": "z",
        "hi": "h",
    }.get(lang2, "a")


def _get_kokoro_pipeline(lang_code: str):
    with _KOKORO_LOCK:
        if lang_code not in _KOKORO_PIPELINES_CACHE:
            from kokoro import KPipeline

            _KOKORO_PIPELINES_CACHE[lang_code] = KPipeline(lang_code=lang_code)
        return _KOKORO_PIPELINES_CACHE[lang_code]


@dataclass(repr=False)
class KokoroTTS(BaseTTS):
    def __post_init__(self):
        super().__post_init__()
        self.speed = self.get_speed()
        raw_api = (params.get("kokoro_api", "") or "").strip().rstrip("/")
        # Prefer native local KPipeline when `kokoro` is installed unless user set a remote server
        is_default_local_api = (not raw_api) or ("127.0.0.1" in raw_api) or ("localhost" in raw_api)
        self.use_local = _kokoro_local_available() and is_default_local_api

        if not self.use_local:
            api_url = (
                raw_api
                if raw_api.lower().startswith(("http://", "https://"))
                else f"http://{raw_api}"
            )
            if len(api_url) < 10:
                raise StopTask(
                    "Kokoro-TTS requires either `pip install kokoro` (local) or a valid Kokoro API URL."
                )
            if not api_url.endswith("/v1/audio/speech"):
                api_url += "/v1/audio/speech"
            self.api_url = api_url
        else:
            self.api_url = ""
            # Serialize GPU/CPU KPipeline calls safely within local mode
            self.dub_nums = 1

    def _run_local(self, data_item: Dict) -> None:
        voice = (data_item.get("role") or "af_sarah").strip()
        if voice == "No":
            return
        lang_code = _resolve_kokoro_lang_code(voice, self.language)
        pipeline = _get_kokoro_pipeline(lang_code)

        audio_parts = []
        for _gs, _ps, audio in pipeline(data_item["text"], voice=voice, speed=self.speed):
            if audio is not None and len(audio) > 0:
                arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
                audio_parts.append(arr.astype(np.float32))

        if not audio_parts:
            raise RuntimeError(f"Kokoro local pipeline returned empty audio for voice={voice}")

        full_audio = np.concatenate(audio_parts, axis=0)
        tmp_wav = data_item["filename"] + "-24k.wav"
        sf.write(tmp_wav, full_audio, 24000, format="WAV")
        self.convert_to_wav(tmp_wav, data_item["filename"])

    @retry(
        retry=retry_if_not_exception_type(NO_RETRY_EXCEPT),
        stop=(stop_after_attempt(settings.get("retry_nums"))),
        wait=wait_fixed(2),
        before=before_log(logger, logging.INFO),
        after=after_log(logger, logging.INFO),
    )
    def _run(self, data_item: Union[Dict, List, None], idx: int = -1) -> Union[str, None]:
        if vail_file(data_item["filename"]):
            return
        if self.use_local:
            self._run_local(data_item)
            return

        data = {
            "input": data_item["text"],
            "voice": data_item["role"],
            "speed": self.speed,
        }
        try:
            res = requests.post(self.api_url, json=data, timeout=3600)
            res.raise_for_status()
        except requests.exceptions.ConnectionError as e:
            if "Failed to establish a new connection" in str(e):
                raise StopTask(
                    f"[Kokoro-TTS] {tr('This channel needs deployed and started before available')}\n"
                    f"{self.api_url=}\n"
                    f"Tip: install `kokoro` locally (`pip install kokoro`) for zero-server local inference."
                ) from e
            raise
        with open(data_item["filename"] + ".mp3", "wb") as f:
            f.write(res.content)
        self.convert_to_wav(data_item["filename"] + ".mp3", data_item["filename"])
