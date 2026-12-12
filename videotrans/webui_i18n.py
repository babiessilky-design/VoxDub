"""Localization helpers dedicated to the Gradio WebUI.

Desktop/Qt translations live in videotrans/language. Keeping the WebUI catalog
separate prevents a partial WebUI locale from being advertised as a desktop
locale.
"""

import json
import os
from functools import cache
from pathlib import Path



def normalize_locale(value):
    """Normalize common locale aliases used by the WebUI."""
    if not value:
        return "en_US"
    cleaned = str(value).strip()
    return {
        "fr": "fr_FR",
        "fr-FR": "fr_FR",
        "fr_fr": "fr_FR",
        "zh": "zh_CN",
        "zh-CN": "zh_CN",
        "zh_cn": "zh_CN",
        "en": "en_US",
        "en-US": "en_US",
        "en_us": "en_US",
    }.get(cleaned, cleaned)


# 合并 webui 翻译字典和sp翻译字典
@cache
def _load_catalog(locale):
    from videotrans.configure.config import ROOT_DIR
    """Load WebUI translations merged with desktop fallback strings for locale."""
    locale = normalize_locale(locale)
    path = Path(f"{ROOT_DIR}/videotrans/webui_languages/{locale}.json")
    webui_langobj = {}
    path_sp = Path(f"{ROOT_DIR}/videotrans/language/{locale}.json")
    sp_langobj = {}
    if path.is_file():
        try:
            webui_langobj = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    if path_sp.is_file():
        try:
            sp_langobj = json.loads(path_sp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return sp_langobj | webui_langobj


def _detect_initial_locale():
    return normalize_locale(
        os.environ.get("VOXDUB_LANG")
        or os.environ.get("PYVIDEOTRANS_LANG")
        or "en_US"
    )


WEBUI_LOCALE = _detect_initial_locale()
_CATALOG = _load_catalog(WEBUI_LOCALE)


def set_locale(locale):
    """Switch active WebUI locale before building UI components."""
    global WEBUI_LOCALE, _CATALOG
    WEBUI_LOCALE = normalize_locale(locale)
    os.environ["VOXDUB_LANG"] = WEBUI_LOCALE
    os.environ["PYVIDEOTRANS_LANG"] = WEBUI_LOCALE
    _CATALOG = _load_catalog(WEBUI_LOCALE)
    return WEBUI_LOCALE


def tr(key, *args):
    """Translate a WebUI key, falling back to the key itself."""
    value = _CATALOG.get(key, key)
    if args:
        try:
            return value.format(*args)
        except (IndexError, KeyError, ValueError):
            return value
    return value
