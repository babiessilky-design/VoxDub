"""
VoxDub Studio WebUI — Gradio-based AI Video Dubbing & Voice Cloning Studio
Built on pyVideoTrans (GPL-v3) and optimized for Google Colab & Local GPU.

Usage:
    uv run webui.py
    uv run webui.py --colab --lang fr
    uv run webui.py --share --output-dir /content/drive/MyDrive/VoxDub_Outputs
"""

import os
import re
import sys
import json
import time
import shutil
import inspect
import asyncio
import traceback
import subprocess
from pathlib import Path
from typing import List


def _preparse_early_cli_args():
    """Read --lang and --output-dir before i18n/config modules initialize."""
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg == "--lang" and i + 1 < len(argv):
            os.environ["VOXDUB_LANG"] = argv[i + 1]
            os.environ["PYVIDEOTRANS_LANG"] = argv[i + 1]
        elif arg.startswith("--lang="):
            val = arg.split("=", 1)[1]
            os.environ["VOXDUB_LANG"] = val
            os.environ["PYVIDEOTRANS_LANG"] = val
        elif arg == "--output-dir" and i + 1 < len(argv):
            os.environ["VOXDUB_OUTPUT_DIR"] = argv[i + 1]
        elif arg.startswith("--output-dir="):
            os.environ["VOXDUB_OUTPUT_DIR"] = arg.split("=", 1)[1]


_preparse_early_cli_args()


def _is_colab_env() -> bool:
    return bool(
        os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU")
        or os.environ.get("VOXDUB_COLAB") == "1"
    )


from videotrans.configure._default_params import channel_default_params
from videotrans.ui.advset_keys import notices, ComboBox_List, ComboBox_Data

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# ---------------------------------------------------------------------------
# WebUI localization
# ---------------------------------------------------------------------------
# WebUI translations are intentionally isolated from the desktop/Qt catalogs.
from videotrans.webui_i18n import tr  # noqa: E402

# ---------------------------------------------------------------------------
# 初始化 videotrans 环境
# ---------------------------------------------------------------------------
from videotrans.configure import config  # noqa: E402

config.init_run()

from videotrans.configure.config import ROOT_DIR, TEMP_DIR, app_cfg, params, settings
from videotrans.configure.constants import FASTER_MODELS_DICT,  DEFAULT_STYLE
from videotrans import recognition, translator, tts
from videotrans.util import tools
from videotrans.util.gpus import check_hardware_availability, exists_hard
from videotrans.util.help_role import role_menu

OUTPUT_ROOT = Path(
    os.environ.get("VOXDUB_OUTPUT_DIR") or (Path(ROOT_DIR) / "output")
).expanduser()
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# params / settings 持久化路径
# ---------------------------------------------------------------------------
PARAMS_JSON = Path(ROOT_DIR) / "videotrans" / "params.json"
SETTINGS_JSON = Path(ROOT_DIR) / "videotrans" / "cfg.json"


def _load_params() -> dict:
    """从 params.json 加载"""
    try:
        if PARAMS_JSON.exists():
            return json.loads(PARAMS_JSON.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_params(data: dict):
    """保存到 params.json"""
    PARAMS_JSON.parent.mkdir(parents=True, exist_ok=True)
    PARAMS_JSON.write_text(
        json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    # 同步更新内存中的 params
    params.getset_params(data)


def _load_settings() -> dict:
    try:
        if SETTINGS_JSON.exists():
            return json.loads(SETTINGS_JSON.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_settings(data: dict):
    SETTINGS_JSON.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_JSON.write_text(
        json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    settings.parse_init(data)


# 加载当前配置
_user_params = _load_params()
_user_settings = _load_settings()

# ---------------------------------------------------------------------------
# 渠道名称列表
# ---------------------------------------------------------------------------
RECOGN_NAMES: List[str] = recognition.RECOGN_NAME_LIST
TRANSLATE_NAMES: List[str] = translator.TRANSLASTE_NAME_LIST
TTS_NAMES: List[str] = tts.TTS_NAME_LIST
LANGNAME_DICT: dict = translator.LANGNAME_DICT

# ---------------------------------------------------------------------------
# 可选渠道索引
# ---------------------------------------------------------------------------
SELECTABLE_RECOGN = {0, 1, 2, 3, 4}
DEFAULT_RECOGN = 0
SELECTABLE_TRANSLATE = {0, 1, 2}
DEFAULT_TRANSLATE = 0
SELECTABLE_TTS = {0, 1, 3, 4, 5, 6, 7, 31}
DEFAULT_TTS = 0

FASTER_MODEL_NAMES = list(FASTER_MODELS_DICT.keys())
DEFAULT_MODEL = (
    "large-v3-turbo"
    if "large-v3-turbo" in FASTER_MODEL_NAMES
    else FASTER_MODEL_NAMES[0]
)

from videotrans.webui_i18n import WEBUI_LOCALE as _ACTIVE_WEBUI_LOCALE

LANG_DISPLAY_NAMES = list(LANGNAME_DICT.values())
LANG_CHOICES = [(name, code) for code, name in LANGNAME_DICT.items()]
DEFAULT_SOURCE_LANG = next(iter(LANGNAME_DICT))


def _default_target_lang() -> str:
    loc = (_ACTIVE_WEBUI_LOCALE or "en_US").lower()
    if loc.startswith("fr") and "fr" in LANGNAME_DICT:
        return "fr"
    if loc.startswith("zh") and "zh-cn" in LANGNAME_DICT:
        return "zh-cn"
    if "en" in LANGNAME_DICT:
        return "en"
    return "-"


DEFAULT_TARGET_LANG = _default_target_lang()


def _effective_role_lang(target_display: str) -> str:
    code = _lang_code_from_display(target_display)
    if not code or code == "-":
        return DEFAULT_TARGET_LANG if DEFAULT_TARGET_LANG != "-" else "en"
    return code


def _default_speaker_for_roles(roles: List[str], lang_code: str, tts_idx: int) -> str:
    if not roles:
        return "No"
    l2 = (lang_code or "").lower().split("-")[0]
    if tts_idx == tts.EDGE_TTS:
        if l2 == "fr":
            for pref in ("Henri(Male/FR)", "Denise(Female/FR)", "RemyMultilingual(Male/FR)"):
                if pref in roles:
                    return pref
        elif l2 == "en":
            for pref in ("AndrewMultilingual(Male/US)", "AvaMultilingual(Female/US)", "Guy(Male/US)", "Jenny(Female/US)"):
                if pref in roles:
                    return pref
    elif tts_idx in _CROSS_LINGUAL_TTS_IDS:
        if l2 == "fr":
            for pref in ("ref_homme_fr.wav", "ref_femme_fr.wav", "clone"):
                if pref in roles:
                    return pref
        elif l2 == "en":
            for pref in ("cosy.wav", "en_female_1.wav", "clone"):
                if pref in roles:
                    return pref
    for r in roles:
        if r != "No":
            return r
    return roles[0]

SUBTITLE_TYPES = {
    tr("No subtitles"): 0,
    tr("Embed hard subtitles"): 1,
    tr("Embed soft subtitles"): 2,
    tr("Embed hard subtitles (bilingual)"): 3,
    tr("Embed soft subtitles (bilingual)"): 4,
}
DEFAULT_SUBTITLE_TYPE = tr("Embed hard subtitles")
PUNC_OPTIONS = {tr("Default punctuation"): 0, tr("Restore punctuation"): 1, tr("Remove punctuation"): 2}
LOOP_BGM_OPTIONS = {tr("Truncate background audio"): 0, tr("Loop background audio"): 1}

# ---------------------------------------------------------------------------
# ASS 字幕样式
# ---------------------------------------------------------------------------
ASS_JSON_FILE = f"{ROOT_DIR}/videotrans/ass.json"


def _parse_ass_color(c):
    if not c.startswith("&H") or not c.endswith("&"):
        return "#ffffff"
    h = c[2:-1].upper()
    if len(h) == 6:
        return f"#{int(h[4:6], 16):02x}{int(h[2:4], 16):02x}{int(h[0:2], 16):02x}"
    elif len(h) == 8:
        return f"#{int(h[6:8], 16):02x}{int(h[4:6], 16):02x}{int(h[2:4], 16):02x}"
    return "#ffffff"


def _to_ass_color(h):
    h = h.lstrip("#")
    if len(h) == 6:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"&H00{b:02X}{g:02X}{r:02X}&"
    return "&H00FFFFFF&"


def _load_ass_style():
    try:
        if Path(ASS_JSON_FILE).exists():
            return json.loads(Path(ASS_JSON_FILE).read_text(encoding="utf-8"))
    except Exception:
        pass
    return DEFAULT_STYLE.copy()


def _save_ass_style(s):
    Path(ASS_JSON_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(ASS_JSON_FILE).write_text(
        json.dumps(s, indent=4, ensure_ascii=False), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
def _lang_code_from_display(d):
    for code, name in LANGNAME_DICT.items():
        if name == d:
            return code
    return d


def _tts_index_from_display(d):
    for i, name in enumerate(TTS_NAMES):
        if name == d:
            return i
    return 0


def _recogn_index_from_display(d):
    for i, name in enumerate(RECOGN_NAMES):
        if name == d:
            return i
    return 0


def _translate_index_from_display(d):
    for i, name in enumerate(TRANSLATE_NAMES):
        if name == d:
            return i
    return 0


def _format_rate(v):
    return f"+{v}%" if v >= 0 else f"{v}%"


def _format_pitch(v):
    return f"+{v}Hz" if v >= 0 else f"{v}Hz"


def _safe_get(key, default=""):
    """从 _user_params 读取值，支持 str/int/float/bool"""
    v = _user_params.get(key, default)
    if v is None:
        return default
    return v

"""
# ---------------------------------------------------------------------------
# 渠道设置面板定义
# 1. translator/recognition/tts 3个包中 _constants.py 中  ID_NAME_DICT 遍历，获取均有 win 属性的项，用win值 到  
#   videotrans.configure._default_params.py  channel_default_params(win.name) 换取该项所需默认值dict, 
# 2. 返回的 dict中 字符串、数字、布尔值(checkbox)、select(_model)结尾的值
# eg.
# channel_default_params("deepseek")
 return 
 {
            "deepseek_key": "",  # SK 密钥
            "deepseek_thinking": False,  # 默认不启用思考
            "deepseek_model": DEEPSEEK_MODELS.split(',')[0],
            "deepseek_max_token": 16384,  # 最大输出64k
        }
# ---------------------------------------------------------------------------
"""
CHANNEL_SETTINGS={}
_HAD_WIN=[]
from videotrans.translator import ID_NAME_DICT as trans_idname
from videotrans.recognition import ID_NAME_DICT as stt_idname
from videotrans.tts import ID_NAME_DICT as tts_idname


def _add_channel(it,title):

    pas=channel_default_params(it.win)
    if not pas:return
    _HAD_WIN.append(it.win)
    tmp={
        "category":title,
        "fields":[]
    }
    for k,v in pas.items():
        k_split=k.split('_',1)
        k_type="text"
        choices=[]
        if v in [True,False]:
            k_type="checkbox"
        elif k_split[-1].endswith('model'):
            k_type='select'
            choices=settings.get(k,'').split(',')
        elif k=='gptsovits_role':
            k_type="textarea"
        elif isinstance(v,int|float):
            k_type="number"

        tmp['fields'].append(
            {
                "key": k,
                "label":k_split[-1],
                "type": k_type,
                "default": v,
                "placeholder": k,
                "choices":choices
            }
        )
    CHANNEL_SETTINGS[it.name]=tmp

for it in trans_idname.values():
    if not it.win or it.win in _HAD_WIN:continue
    _add_channel(it,tr("Subtitle Translation Channels"))

# print(f'{CHANNEL_SETTINGS=}')
for it in stt_idname.values():
    if not it.win or it.win in _HAD_WIN:continue
    _add_channel(it,tr("ASR Channels"))

for it in tts_idname.values():
    if not it.win or it.win in _HAD_WIN:continue
    _add_channel(it,tr("TTS Channel"))

# ---------------------------------------------------------------------------
# ASS 样式编辑器（纯 Gradio）
# ---------------------------------------------------------------------------
def build_ass_editor():
    import gradio as gr

    style = _load_ass_style()

    with gr.Accordion(tr("Hard Subtitle Style Editor"), open=False):
        gr.Markdown(
            tr("Click 'Save Style' after modifying, style will apply to all tasks with embedded hard subtitles."))
        with gr.Tabs():
            with gr.Tab(tr("Primary Subtitle")):
                with gr.Row():
                    ass_fontname = gr.Textbox(
                        label=tr("Font Name"), value=style.get("Fontname", "Arial")
                    )
                    ass_fontsize = gr.Slider(
                        label=tr("Font Size"),
                        minimum=1,
                        maximum=200,
                        value=style.get("Fontsize", 16),
                        step=1,
                    )
                with gr.Row():
                    ass_primary_color = gr.ColorPicker(
                        label=tr("Primary Color"),
                        value=_parse_ass_color(
                            style.get("PrimaryColour", "&H00FFFFFF&")
                        ),
                    )
                    ass_outline_color = gr.ColorPicker(
                        label=tr("Outline Color"),
                        value=_parse_ass_color(
                            style.get("OutlineColour", "&H00000000&")
                        ),
                    )
                    ass_back_color = gr.ColorPicker(
                        label=tr("Background Color"),
                        value=_parse_ass_color(style.get("BackColour", "&H00000000&")),
                    )
                with gr.Row():
                    ass_bold = gr.Checkbox(
                        label=tr("Bold"), value=bool(style.get("Bold", 0))
                    )
                    ass_italic = gr.Checkbox(
                        label=tr("Italic"), value=bool(style.get("Italic", 0))
                    )
                    ass_underline = gr.Checkbox(
                        label=tr("Underline"), value=bool(style.get("Underline", 0))
                    )
                    ass_strikeout = gr.Checkbox(
                        label=tr("Strikeout"), value=bool(style.get("StrikeOut", 0))
                    )
            with gr.Tab(tr("Bottom Subtitle (Bilingual)")):
                with gr.Row():
                    ass_bottom_fontname = gr.Textbox(
                        label=tr("Font Name"),
                        value=style.get("Bottom_Fontname", "Arial"),
                    )
                    ass_bottom_fontsize = gr.Slider(
                        label=tr("Font Size"),
                        minimum=1,
                        maximum=200,
                        value=style.get("Bottom_Fontsize", 16),
                        step=1,
                    )
                with gr.Row():
                    ass_bottom_primary_color = gr.ColorPicker(
                        label=tr("Primary Color"),
                        value=_parse_ass_color(
                            style.get("Bottom_PrimaryColour", "&H00FFFFFF&")
                        ),
                    )
                    ass_bottom_outline_color = gr.ColorPicker(
                        label=tr("Outline Color"),
                        value=_parse_ass_color(
                            style.get("Bottom_OutlineColour", "&H00000000&")
                        ),
                    )
                    ass_bottom_back_color = gr.ColorPicker(
                        label=tr("Background Color"),
                        value=_parse_ass_color(
                            style.get("Bottom_BackColour", "&H00000000&")
                        ),
                    )
                with gr.Row():
                    ass_bottom_bold = gr.Checkbox(
                        label=tr("Bold"), value=bool(style.get("Bottom_Bold", 0))
                    )
                    ass_bottom_italic = gr.Checkbox(
                        label=tr("Italic"), value=bool(style.get("Bottom_Italic", 0))
                    )
            with gr.Tab(tr("Global Style")):
                with gr.Row():
                    ass_border_style = gr.Dropdown(
                        label=tr("Border Style"),
                        choices=[tr("Outline"), tr("Opaque Background")],
                        value=tr("Outline")
                        if style.get("BorderStyle", 1) == 1
                        else tr("Opaque Background"),
                    )
                    ass_outline = gr.Slider(
                        label=tr("Outline Width"),
                        minimum=0.0,
                        maximum=10.0,
                        value=style.get("Outline", 0.5),
                        step=0.1,
                    )
                    ass_shadow = gr.Slider(
                        label=tr("Shadow"),
                        minimum=0.0,
                        maximum=10.0,
                        value=style.get("Shadow", 0.5),
                        step=0.1,
                    )
                with gr.Row():
                    ass_scale_x = gr.Slider(
                        label=tr("Scale X %"),
                        minimum=1,
                        maximum=1000,
                        value=style.get("ScaleX", 100),
                        step=1,
                    )
                    ass_scale_y = gr.Slider(
                        label=tr("Scale Y %"),
                        minimum=1,
                        maximum=1000,
                        value=style.get("ScaleY", 100),
                        step=1,
                    )
                    ass_spacing = gr.Slider(
                        label=tr("Letter Spacing"),
                        minimum=-100,
                        maximum=100,
                        value=style.get("Spacing", 0),
                        step=1,
                    )
                    ass_angle = gr.Slider(
                        label=tr("Rotation Angle"),
                        minimum=-360,
                        maximum=360,
                        value=style.get("Angle", 0),
                        step=1,
                    )
                with gr.Row():
                    ass_margin_l = gr.Slider(
                        label=tr("Left Margin"),
                        minimum=0,
                        maximum=1000,
                        value=style.get("MarginL", 10),
                        step=1,
                    )
                    ass_margin_r = gr.Slider(
                        label=tr("Right Margin"),
                        minimum=0,
                        maximum=1000,
                        value=style.get("MarginR", 10),
                        step=1,
                    )
                    ass_margin_v = gr.Slider(
                        label=tr("Vertical Margin"),
                        minimum=0,
                        maximum=1000,
                        value=style.get("MarginV", 10),
                        step=1,
                    )
                ass_alignment = gr.Dropdown(
                    label=tr("Alignment"),
                    choices=[
                        tr("Bottom Left"),
                        tr("Bottom Center"),
                        tr("Bottom Right"),
                        tr("Middle Left"),
                        tr("Center"),
                        tr("Middle Right"),
                        tr("Top Left"),
                        tr("Top Center"),
                        tr("Top Right"),
                    ],
                    value={
                        1: tr("Bottom Left"),
                        2: tr("Bottom Center"),
                        3: tr("Bottom Right"),
                        4: tr("Middle Left"),
                        5: tr("Center"),
                        6: tr("Middle Right"),
                        7: tr("Top Left"),
                        8: tr("Top Center"),
                        9: tr("Top Right"),
                    }.get(style.get("Alignment", 2), tr("Bottom Center")),
                )
        with gr.Row():
            ass_save_btn = gr.Button(tr("Save Style"), variant="primary")
            ass_reset_btn = gr.Button(tr("Restore Default"))
            ass_status = gr.Textbox(label=tr("Status"), interactive=False, visible=True)

        def save_ass_style(
                fontname,
                fontsize,
                primary_color,
                outline_color,
                back_color,
                bold,
                italic,
                underline,
                strikeout,
                bottom_fontname,
                bottom_fontsize,
                bottom_primary_color,
                bottom_outline_color,
                bottom_back_color,
                bottom_bold,
                bottom_italic,
                border_style,
                outline,
                shadow,
                scale_x,
                scale_y,
                spacing,
                angle,
                margin_l,
                margin_r,
                margin_v,
                alignment,
        ):
            am = {
                tr("Bottom Left"): 1,
                tr("Bottom Center"): 2,
                tr("Bottom Right"): 3,
                tr("Middle Left"): 4,
                tr("Center"): 5,
                tr("Middle Right"): 6,
                tr("Top Left"): 7,
                tr("Top Center"): 8,
                tr("Top Right"): 9,
            }
            _save_ass_style(
                {
                    "Name": "Default",
                    "Fontname": fontname,
                    "Bottom_Fontname": bottom_fontname,
                    "Fontsize": int(fontsize),
                    "Bottom_Fontsize": int(bottom_fontsize),
                    "PrimaryColour": _to_ass_color(primary_color),
                    "Bottom_PrimaryColour": _to_ass_color(bottom_primary_color),
                    "SecondaryColour": "&H00FFFFFF&",
                    "OutlineColour": _to_ass_color(outline_color),
                    "BackColour": _to_ass_color(back_color),
                    "Bold": 1 if bold else 0,
                    "Italic": 1 if italic else 0,
                    "Bottom_SecondaryColour": "&H00FFFFFF&",
                    "Bottom_OutlineColour": _to_ass_color(bottom_outline_color),
                    "Bottom_BackColour": _to_ass_color(bottom_back_color),
                    "Bottom_Bold": 1 if bottom_bold else 0,
                    "Bottom_Italic": 1 if bottom_italic else 0,
                    "Underline": 1 if underline else 0,
                    "StrikeOut": 1 if strikeout else 0,
                    "ScaleX": int(scale_x),
                    "ScaleY": int(scale_y),
                    "Spacing": int(spacing),
                    "Angle": int(angle),
                    "BorderStyle": 1 if border_style == tr("Outline") else 3,
                    "Outline": float(outline),
                    "Shadow": float(shadow),
                    "Alignment": am.get(alignment, 2),
                    "MarginL": int(margin_l),
                    "MarginR": int(margin_r),
                    "MarginV": int(margin_v),
                    "Encoding": 1,
                }
            )
            return tr("Style saved")

        def reset_ass_style():
            _save_ass_style(DEFAULT_STYLE.copy())
            s = DEFAULT_STYLE
            return (
                s["Fontname"],
                s["Fontsize"],
                _parse_ass_color(s["PrimaryColour"]),
                _parse_ass_color(s["OutlineColour"]),
                _parse_ass_color(s["BackColour"]),
                bool(s["Bold"]),
                bool(s["Italic"]),
                bool(s["Underline"]),
                bool(s["StrikeOut"]),
                s["Bottom_Fontname"],
                s["Bottom_Fontsize"],
                _parse_ass_color(s["Bottom_PrimaryColour"]),
                _parse_ass_color(s["Bottom_OutlineColour"]),
                _parse_ass_color(s["Bottom_BackColour"]),
                bool(s["Bottom_Bold"]),
                bool(s["Bottom_Italic"]),
                tr("Outline") if s["BorderStyle"] == 1 else tr("Opaque Background"),
                s["Outline"],
                s["Shadow"],
                s["ScaleX"],
                s["ScaleY"],
                s["Spacing"],
                s["Angle"],
                s["MarginL"],
                s["MarginR"],
                s["MarginV"],
                {
                    1: tr("Bottom Left"),
                    2: tr("Bottom Center"),
                    3: tr("Bottom Right"),
                    4: tr("Middle Left"),
                    5: tr("Center"),
                    6: tr("Middle Right"),
                    7: tr("Top Left"),
                    8: tr("Top Center"),
                    9: tr("Top Right"),
                }.get(s["Alignment"], tr("Bottom Center")),
                tr("Restored default style"),
            )

        ass_save_btn.click(
            fn=save_ass_style,
            inputs=[
                ass_fontname,
                ass_fontsize,
                ass_primary_color,
                ass_outline_color,
                ass_back_color,
                ass_bold,
                ass_italic,
                ass_underline,
                ass_strikeout,
                ass_bottom_fontname,
                ass_bottom_fontsize,
                ass_bottom_primary_color,
                ass_bottom_outline_color,
                ass_bottom_back_color,
                ass_bottom_bold,
                ass_bottom_italic,
                ass_border_style,
                ass_outline,
                ass_shadow,
                ass_scale_x,
                ass_scale_y,
                ass_spacing,
                ass_angle,
                ass_margin_l,
                ass_margin_r,
                ass_margin_v,
                ass_alignment,
            ],
            outputs=[ass_status],
        )

        ass_reset_btn.click(
            fn=reset_ass_style,
            inputs=[],
            outputs=[
                ass_fontname,
                ass_fontsize,
                ass_primary_color,
                ass_outline_color,
                ass_back_color,
                ass_bold,
                ass_italic,
                ass_underline,
                ass_strikeout,
                ass_bottom_fontname,
                ass_bottom_fontsize,
                ass_bottom_primary_color,
                ass_bottom_outline_color,
                ass_bottom_back_color,
                ass_bottom_bold,
                ass_bottom_italic,
                ass_border_style,
                ass_outline,
                ass_shadow,
                ass_scale_x,
                ass_scale_y,
                ass_spacing,
                ass_angle,
                ass_margin_l,
                ass_margin_r,
                ass_margin_v,
                ass_alignment,
                ass_status,
            ],
        )


# ---------------------------------------------------------------------------
# 渠道设置面板构建
# ---------------------------------------------------------------------------
def build_channel_settings():
    """构建所有渠道设置面板"""
    import gradio as gr

    # 按 category 分组
    categories = {}
    for name, cfg in CHANNEL_SETTINGS.items():
        cat = cfg["category"]
        if cat not in categories:
            categories[cat] = []
        categories[cat].append((name, cfg))

    gr.Markdown(tr("### Channel Settings"))
    gr.Markdown(
        tr(
            "Configure API URLs and keys for channels. **Saved settings are shared with desktop version (sp.exe)** in `videotrans/params.json`."
        )
    )

    with gr.Tabs():
        for cat_name, channels in categories.items():
            with gr.Tab(cat_name):
                for ch_name, ch_cfg in channels:
                    with gr.Accordion(ch_name, open=False):
                        fields = []
                        for f in ch_cfg["fields"]:
                            raw_val = _safe_get(f["key"], f.get("default", ""))
                            val = str(raw_val)

                            if f['type']=='number':
                                try:
                                    num_val = float(raw_val) if "." in val else int(float(val))
                                except (TypeError, ValueError):
                                    num_val = 0
                                tb=gr.Number(
                                    label=f["label"],
                                    value=num_val,
                                    placeholder=f.get("placeholder", ""),
                                    interactive=True,
                                )
                            elif f['type']=='checkbox':
                                bool_val = (
                                    raw_val
                                    if isinstance(raw_val, bool)
                                    else val.strip().lower() in ("true", "1", "yes")
                                )
                                tb=gr.Checkbox(
                                    label=f["label"],
                                    value=bool_val,
                                    interactive=True,
                                )
                            elif f['type']=='select':
                                choices = [c for c in f.get('choices', []) if c]
                                sel_val = val if val in choices else (choices[0] if choices else val)
                                tb=gr.Dropdown(
                                    choices=choices or ([val] if val else []),
                                    label=f["label"],
                                    value=sel_val,
                                    interactive=True,
                                    allow_custom_value=True,
                                )
                            elif f['type']=='textarea':
                                tb=gr.TextArea(
                                    label=f["label"],
                                    value=val,
                                    placeholder=f.get("placeholder", ""),
                                    interactive=True,
                                )
                            else:
                                tb = gr.Textbox(
                                    label=f["label"],
                                    value=val,
                                    placeholder=f.get("placeholder", ""),
                                    interactive=True,
                                )
                            fields.append((f["key"], tb))

                        save_btn = gr.Button(tr("Save"), size="sm")
                        status = gr.Textbox(
                            label="", interactive=False, visible=True, show_label=False
                        )

                        # 使用闭包捕获当前值
                        def make_save_handler(field_keys, field_widgets):
                            def handler(*values):
                                data = {}
                                for k, v in zip(field_keys, values):
                                    data[k] = v
                                _save_params(data)
                                return tr("Saved")

                            return handler

                        save_btn.click(
                            fn=make_save_handler(
                                [f[0] for f in fields], [f[1] for f in fields]
                            ),
                            inputs=[f[1] for f in fields],
                            outputs=[status],
                        )

        # === 参考音频 Tab ===
        with gr.Tab(tr("Set Reference Audio")):
            gr.Markdown(tr("### Voice Clone Reference Audio Settings"))
            gr.Markdown(
                tr(
                    "Configure reference audio for voice cloning. One per line: `filename.wav#spoken text`\n- Audio files must be placed in `{}/f5-tts/`\n- File format must be wav\n- Use `#` to separate filename and text",
                    ROOT_DIR,
                )
            )

            with gr.Accordion(tr("Upload Reference Audio (Colab-friendly)"), open=True):
                with gr.Row():
                    ref_upload_audio = gr.Audio(
                        label=tr("Reference Audio File (.wav / .mp3 / .m4a)"),
                        type="filepath",
                    )
                    ref_upload_text = gr.Textbox(
                        label=tr("Spoken Transcript of Reference Audio"),
                        placeholder=tr("Type the exact words spoken in the reference clip..."),
                        lines=3,
                    )
                ref_upload_btn = gr.Button(tr("Add Reference Voice"), variant="secondary")

            ref_audio_text = gr.Textbox(
                label=tr("Reference Audio List"),
                value=str(_safe_get("f5tts_role", "")),
                placeholder=tr(
                    "myaudio1.wav#You say all is void, yet why keep your eyes closed\nmyaudio2.wav#Hello, this is a test audio"
                ),
                lines=8,
                interactive=True,
            )

            ref_audio_save = gr.Button(tr("Save Reference Audio"), variant="primary")
            ref_audio_status = gr.Markdown("", visible=False)

            def add_uploaded_ref_audio(audio_path, spoken_text, current_list):
                if not audio_path or not (spoken_text or "").strip():
                    return (
                        current_list,
                        gr.Markdown(
                            f"⚠️ {tr('Please upload an audio file and enter its spoken text')}",
                            visible=True,
                        ),
                    )
                f5tts_dir = Path(ROOT_DIR) / "f5-tts"
                f5tts_dir.mkdir(parents=True, exist_ok=True)
                src = Path(audio_path)
                safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", src.stem).strip("_") or "voice"
                dest_name = f"{safe_stem}_{int(time.time()) % 10000}.wav"
                dest_path = f5tts_dir / dest_name
                try:
                    ffmpeg_bin = shutil.which("ffmpeg")
                    if ffmpeg_bin:
                        subprocess.run(
                            [
                                ffmpeg_bin,
                                "-y",
                                "-i",
                                str(src),
                                "-ac",
                                "1",
                                "-ar",
                                "24000",
                                str(dest_path),
                            ],
                            check=True,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    else:
                        shutil.copy2(src, dest_path)
                except Exception as exc:
                    return (
                        current_list,
                        gr.Markdown(f"❌ {exc}", visible=True),
                    )

                new_entry = f"{dest_name}#{spoken_text.strip().replace(chr(10), ' ')}"
                existing = (current_list or "").strip()
                updated_list = f"{existing}\n{new_entry}" if existing else new_entry
                _save_params({"f5tts_role": updated_list})
                return (
                    updated_list,
                    gr.Markdown(f"✅ {tr('Reference voice added: {}', dest_name)}", visible=True),
                )

            ref_upload_btn.click(
                fn=add_uploaded_ref_audio,
                inputs=[ref_upload_audio, ref_upload_text, ref_audio_text],
                outputs=[ref_audio_text, ref_audio_status],
            )

            def save_ref_audio(text):
                text = text.strip()
                if not text:
                    return gr.Markdown(tr("Please enter reference audio info"), visible=True)

                lines = text.split("\n")
                errors = []
                for i, line in enumerate(lines):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split("#")
                    if len(parts) != 2:
                        errors.append(
                            tr("Line {} format error: must separate filename and text with #", i + 1)
                        )
                        continue

                    filename = parts[0].strip()
                    f5tts_dir = Path(ROOT_DIR) / "f5-tts"

                    # 检查文件是否存在（支持带/不带 .wav 后缀）
                    if (
                            not (f5tts_dir / filename).exists()
                            and not (f5tts_dir / f"{filename}.wav").exists()
                    ):
                        errors.append(
                            tr(
                                "Line {}: file `{}` does not exist in f5-tts/",
                                i + 1,
                                filename,
                            )
                        )
                        continue

                    # 自动补全 .wav 后缀
                    if (
                            not filename.endswith(".wav")
                            and (f5tts_dir / f"{filename}.wav").exists()
                    ):
                        lines[i] = f"{filename}.wav#{parts[1].strip()}"

                if errors:
                    return gr.Markdown(
                        tr("Save failed:\n") + "\n".join(errors), visible=True
                    )

                role_text = "\n".join(line for line in lines if line.strip())
                _save_params({"f5tts_role": role_text})
                return gr.Markdown(tr("Reference audio saved"), visible=True)

            ref_audio_save.click(
                fn=save_ref_audio,
                inputs=[ref_audio_text],
                outputs=[ref_audio_status],
            )


# ---------------------------------------------------------------------------
# 高级选项设置面板
# ---------------------------------------------------------------------------

# 全局 widget 注册表
_all_widgets = {}


def _w(key, label, tip="", area=False):
    """创建一个设置项：标题在上，组件在下"""
    import gradio as gr

    val = str(_user_settings.get(key, ""))
    with gr.Column():
        label_text = f"**{label}**" + (f"\n<sub>{tip}</sub>" if tip else "")
        gr.Markdown(label_text)
        if key in ComboBox_List:
            options = ComboBox_Data.get(key, [val])
            w = gr.Dropdown(
                choices=options,
                value=val if val in options else options[0],
                label="",
                interactive=True,
                show_label=False,
            )
        elif val.lower() in ("true", "false"):
            w = gr.Checkbox(
                value=val.lower() == "true",
                label="",
                show_label=False,
                interactive=True,
            )
        else:
            w = gr.Textbox(
                value=val,
                label=None,
                show_label=False,
                lines=3 if area else 1,
                interactive=True,
            )
    _all_widgets[key] = w


def _save_section(section_key, keys):
    """为指定分区创建保存按钮和状态显示"""
    import gradio as gr

    with gr.Row():
        save_btn = gr.Button(
            tr("Save {}", tr(f'{section_key}_head')),
            variant="primary",
            size="sm",
        )
        status = gr.Markdown("", visible=False)

    def _make_handler(k_list):
        def handler(*values):
            data = {}
            for k, v in zip(k_list, values):
                data[k] = str(v)
            _save_settings(data)
            return gr.Markdown(tr("Saved"), visible=True)

        return handler

    save_btn.click(
        fn=_make_handler(keys), inputs=[_all_widgets[k] for k in keys], outputs=[status]
    )


# ---------------------------------------------------------------------------
# 高级选项设置面板（紧凑网格布局）
# ---------------------------------------------------------------------------

def build_advanced_settings():
    import gradio as gr

    gr.Markdown(
        tr(
            "Configure global advanced parameters. **Saved settings are shared with desktop version (sp.exe)** in `videotrans/cfg.json`.\nNote: Some parameters require restarting software to take effect."
        )
    )

    for k, v in notices.items():

        # ---- 通用设置 ----
        with gr.Accordion(tr(f'{k}_head'), open=True):
            for k2 in v:
                with gr.Row():
                    if k2.startswith('initial_prompt_'):
                        _text = tr("Initial prompt for the Whisper model for speech", tr(k2.split('_')[2]))
                        _w(k2, _text, _text)

                    else:
                        _w(k2, tr(f'{k2}_title'), tr(f'{k2}_notice'))
        _save_section(
            k, v
        )


# ---------------------------------------------------------------------------
# UI 构建 (VoxDub Studio)
# ---------------------------------------------------------------------------
VOXDUB_CSS = """
:root {
    --voxdub-accent: #6366f1;
    --voxdub-accent-2: #8b5cf6;
}
body, .gradio-container {
    font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, "Noto Sans", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif !important;
}
.voxdub-hero {
    background: linear-gradient(135deg, rgba(99,102,241,0.16), rgba(139,92,246,0.12) 55%, rgba(14,165,233,0.12));
    border: 1px solid rgba(139,92,246,0.28);
    border-radius: 16px;
    padding: 18px 22px;
    margin-bottom: 12px;
    text-align: center;
}
.voxdub-hero h1 {
    margin: 0 0 6px 0 !important;
    font-size: 1.9rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #818cf8, #c084fc, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.voxdub-hero p {
    margin: 0 0 10px 0;
    opacity: 0.9;
    font-size: 0.96rem;
}
.voxdub-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: center;
    align-items: center;
    margin-top: 6px;
}
.voxdub-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.35);
}
.voxdub-badge.gpu {
    background: rgba(16,185,129,0.15);
    border-color: rgba(16,185,129,0.4);
}
.voxdub-badge.cpu {
    background: rgba(245,158,11,0.15);
    border-color: rgba(245,158,11,0.4);
}
.voxdub-presets button {
    border-radius: 10px !important;
    font-weight: 600 !important;
}
"""


def _build_device_choices():
    """Return Gradio dropdown choices [(label, value), ...] for compute devices."""
    devices = getattr(config, "ACCESS_DEVICES", None) or {"Auto": "auto", "CPU": "cpu"}
    if isinstance(devices, dict):
        choices = [(label, val) for label, val in devices.items()]
    else:
        choices = [(str(d), str(d)) for d in devices]
    return choices or [("Auto", "auto"), ("CPU", "cpu")]


def _hardware_badge_html() -> str:
    devices = getattr(config, "ACCESS_DEVICES", {}) or {}
    gpu_labels = [
        lbl for lbl, val in (devices.items() if isinstance(devices, dict) else [])
        if str(val).startswith(("cuda", "mps", "vulkan"))
    ]
    if gpu_labels:
        hw_badge = f'<span class="voxdub-badge gpu">🟢 GPU: {gpu_labels[0]}</span>'
    else:
        hw_badge = '<span class="voxdub-badge cpu">🟡 CPU Mode</span>'
    colab_badge = (
        f'<span class="voxdub-badge">☁️ {tr("Colab Runtime Detected")}</span>'
        if _is_colab_env()
        else ""
    )
    out_badge = f'<span class="voxdub-badge">📁 {tr("Output Directory")}: {OUTPUT_ROOT}</span>'
    return f"""
<div class="voxdub-hero">
  <h1>🎙️ VoxDub Studio</h1>
  <p>AI Video Dubbing, Subtitle Translation &amp; Zero-Shot Voice Cloning — powered by pyVideoTrans (GPL-v3)</p>
  <div class="voxdub-badges">
    {hw_badge}
    {colab_badge}
    {out_badge}
    <a class="voxdub-badge" href="https://github.com/babiessilky-design/VoxDub" target="_blank" style="text-decoration:none;">⭐ GitHub</a>
  </div>
</div>
"""


def _download_video_from_url(url: str):
    """Download a video via yt-dlp into TEMP_DIR/url_downloads/ for Colab/WebUI dubbing."""
    url = (url or "").strip()
    if not url or not re.match(r"^https?://", url, re.IGNORECASE):
        return None, f"⚠️ {tr('Please enter a valid video URL')}"

    yt_dlp_bin = shutil.which("yt-dlp")
    cmd_base = [yt_dlp_bin] if yt_dlp_bin else [sys.executable, "-m", "yt_dlp"]
    dl_dir = Path(TEMP_DIR) / "url_downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time())
    out_tmpl = str(dl_dir / f"video_{stamp}.%(ext)s")

    cmd = cmd_base + [
        "--no-playlist",
        "-f",
        "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        out_tmpl,
        url,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            if "No module named yt_dlp" in err:
                return None, f"⚠️ {tr('yt-dlp is not installed. Run: pip install yt-dlp')}"
            return None, f"❌ {tr('URL download failed: {}', err[-400:])}"

        candidates = sorted(
            dl_dir.glob(f"video_{stamp}.*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        video_files = [
            p for p in candidates if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov")
        ]
        if not video_files:
            return None, f"❌ {tr('URL download failed: {}', 'No output video file produced')}"
        chosen = video_files[0]
        return str(chosen), f"✅ {tr('Video downloaded: {}', chosen.name)}"
    except FileNotFoundError:
        return None, f"⚠️ {tr('yt-dlp is not installed. Run: pip install yt-dlp')}"
    except Exception as exc:
        return None, f"❌ {tr('URL download failed: {}', str(exc))}"


_BUILTIN_VOICES = frozenset({
    "ref_homme_fr.wav",
    "ref_femme_fr.wav",
    "cosy.wav",
    "en_female_1.wav",
    "en_female_2.wav",
    "f5-tts_nverguo.wav",
    "zh_female_nverguo.wav",
    "zh_female_cosy.wav",
    "zh_male_bj.wav",
    "zh_female_cn.wav",
    "zh_female_tw.wav",
})


def _infer_voice_lang(filename: str) -> str:
    low = filename.lower()
    if low.startswith("fr_") or "_fr" in low:
        return "FR"
    if low.startswith("en_") or "_en" in low or low == "cosy.wav":
        return "EN"
    if low.startswith("zh_") or "_zh" in low or "nverguo" in low:
        return "ZH"
    if low.startswith("es_") or "_es" in low:
        return "ES"
    if low.startswith("ja_") or "_ja" in low:
        return "JA"
    return "Custom"


def _scan_voice_library():
    """Return (table_rows, voice_names, path_map) across f5-tts/ and voice_library/."""
    from videotrans.util.help_role import get_f5tts_role

    role_map = get_f5tts_role()
    rows = []
    names = []
    path_map = {}

    for folder in ("f5-tts", "voice_library"):
        vdir = Path(ROOT_DIR) / folder
        if not vdir.is_dir():
            continue
        for wav in sorted(vdir.glob("*.wav")):
            fname = wav.name
            if fname in path_map:
                continue
            path_map[fname] = str(wav.resolve())
            names.append(fname)
            transcript = ""
            if isinstance(role_map.get(fname), dict):
                transcript = (role_map[fname].get("ref_text") or "").strip()
            if not transcript:
                txt = wav.with_suffix(".txt")
                if txt.is_file():
                    try:
                        transcript = txt.read_text(encoding="utf-8", errors="ignore").strip()
                    except OSError:
                        transcript = ""
            size_kb = round(wav.stat().st_size / 1024.0, 1)
            badge = "Built-in" if fname in _BUILTIN_VOICES else "Custom"
            rows.append([fname, _infer_voice_lang(fname), size_kb, transcript[:120], f"{folder}/ ({badge})"])
    return rows, names, path_map


def _sync_voice_to_params(wav_name: str, transcript: str):
    existing_lines = [
        ln.strip()
        for ln in str(_safe_get("f5tts_role", "")).splitlines()
        if ln.strip() and not ln.strip().startswith(f"{wav_name}#")
    ]
    clean_text = (transcript or "").strip().replace("\n", " ")
    if clean_text:
        existing_lines.insert(0, f"{wav_name}#{clean_text}")
    updated = "\n".join(existing_lines)
    _save_params({"f5tts_role": updated})
    _user_params["f5tts_role"] = updated
    return updated


def _save_voice_to_library(audio_path, custom_name: str, transcript: str):
    """Convert uploaded/recorded audio to 24kHz mono WAV inside f5-tts/ + .txt sidecar."""
    if not audio_path:
        return None, f"⚠️ {tr('Please upload or record an audio sample first')}"
    f5tts_dir = Path(ROOT_DIR) / "f5-tts"
    f5tts_dir.mkdir(parents=True, exist_ok=True)
    src = Path(audio_path)
    raw_name = (custom_name or "").strip() or src.stem
    if raw_name.lower().endswith(".wav"):
        raw_name = raw_name[:-4]
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_name).strip("_") or f"voice_{int(time.time()) % 10000}"
    dest_name = f"{safe_stem}.wav"
    dest_path = f5tts_dir / dest_name
    try:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(src), "-ac", "1", "-ar", "24000", str(dest_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            shutil.copy2(src, dest_path)
    except Exception as exc:
        return None, f"❌ {exc}"

    clean_text = (transcript or "").strip().replace("\n", " ")
    if clean_text:
        dest_path.with_suffix(".txt").write_text(clean_text, encoding="utf-8")
    _sync_voice_to_params(dest_name, clean_text)
    return dest_name, f"✅ {tr('Reference voice added: {}', dest_name)}"


def _delete_voice_from_library(wav_name: str):
    if not wav_name:
        return f"⚠️ {tr('Select Voice to Preview / Manage')}"
    if wav_name in _BUILTIN_VOICES:
        return f"⚠️ {tr('Built-in voices cannot be deleted')}"
    removed = False
    for folder in ("f5-tts", "voice_library"):
        p = Path(ROOT_DIR) / folder / wav_name
        if p.is_file():
            p.unlink(missing_ok=True)
            p.with_suffix(".txt").unlink(missing_ok=True)
            removed = True
    if removed:
        existing_lines = [
            ln.strip()
            for ln in str(_safe_get("f5tts_role", "")).splitlines()
            if ln.strip() and not ln.strip().startswith(f"{wav_name}#")
        ]
        updated = "\n".join(existing_lines)
        _save_params({"f5tts_role": updated})
        _user_params["f5tts_role"] = updated
        return f"✅ {tr('Voice deleted: {}', wav_name)}"
    return f"⚠️ {wav_name}"


_CROSS_LINGUAL_TTS_IDS = frozenset({
    tts.OMNIVOICE_TTS,
    tts.FISHTTS,
    tts.CHATTERBOX_TTS,
    tts.F5_TTS,
    tts.MOSS_TTS,
    tts.QWEN3LOCAL_TTS,
    tts.COSYVOICE_TTS,
    tts.INDEX_TTS,
})

_PREVIEW_SENTENCES = {
    "fr": "Bonjour ! Voici un aperçu de cette voix pour le doublage automatique avec VoxDub Studio.",
    "en": "Hello! This is a voice preview for automatic AI dubbing with VoxDub Studio.",
    "es": "¡Hola! Esta es una vista previa de esta voz para el doblaje automático con VoxDub Studio.",
    "de": "Hallo! Dies ist eine Stimmvorschau für die automatische Synchronisation mit VoxDub Studio.",
    "it": "Ciao! Questa è un'anteprima vocale per il doppiaggio automatico con VoxDub Studio.",
    "pt": "Olá! Esta é uma prévia de voz para dublagem automática com o VoxDub Studio.",
    "zh": "你好！这是 VoxDub Studio 自动视频配音的音色试听示例。",
    "ja": "こんにちは！これは VoxDub Studio の自動吹き替え用の音声プレビューです。",
    "ko": "안녕하세요! VoxDub Studio 자동 더빙용 음성 미리듣기입니다.",
    "ar": "مرحبا! هذه معاينة صوتية للدبلجة التلقائية باستخدام VoxDub Studio.",
    "ru": "Привет! Это образец голоса для автоматического дубляжа в VoxDub Studio.",
    "hi": "नमस्ते! यह VoxDub Studio के साथ स्वचालित डबिंग के लिए आवाज़ का पूर्वावलोकन है।",
}


def _cross_lingual_hint_md(tts_idx: int):
    import gradio as gr
    if tts_idx in _CROSS_LINGUAL_TTS_IDS:
        return gr.Markdown(tr("Cross-lingual voice cloning hint"), visible=True)
    return gr.Markdown("", visible=False)


def _instant_role_preview(role_name: str):
    """Instantly return local WAV path when a library voice is selected."""
    from videotrans.util.help_role import resolve_voice_library_wav
    return resolve_voice_library_wav(role_name)


def _synthesize_or_load_voice_preview(tts_display: str, role_name: str, target_display: str):
    """Play reference WAV immediately for clone voices, or synthesize a quick sample for Edge-TTS / Kokoro / gTTS."""
    from videotrans.util.help_role import resolve_voice_library_wav

    if not role_name or role_name in ("No", "clone", "default"):
        return None, f"⚠️ {tr('Select a specific voice to preview')}"

    # 1. Library reference WAV -> instant playback
    ref_wav = resolve_voice_library_wav(role_name)
    if ref_wav and Path(ref_wav).is_file():
        return ref_wav, f"🎧 {tr('Playing reference voice: {}', role_name)}"

    tts_idx = _tts_index_from_display(tts_display)
    lang_code = _lang_code_from_display(target_display)
    lang2 = (lang_code or "en").lower().split("-")[0]
    if lang2 == "-":
        lang2 = "en"
    sample_text = _PREVIEW_SENTENCES.get(lang2, _PREVIEW_SENTENCES["en"])
    prev_dir = Path(TEMP_DIR) / "voice_previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{tts_idx}_{role_name}_{lang2}")

    # 2. Edge-TTS live preview
    if tts_idx == tts.EDGE_TTS:
        out_mp3 = prev_dir / f"{safe_tag}.mp3"
        try:
            import edge_tts
            from videotrans.util.help_role import get_edge_rolelist

            real_voice = get_edge_rolelist(role_name=role_name, locale=lang2) or role_name
            if isinstance(real_voice, dict):
                real_voice = role_name

            async def _gen():
                comm = edge_tts.Communicate(sample_text, real_voice)
                await comm.save(str(out_mp3))

            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop and loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    ex.submit(lambda: asyncio.run(_gen())).result(timeout=30)
            else:
                asyncio.run(_gen())
            if out_mp3.is_file() and out_mp3.stat().st_size > 200:
                return str(out_mp3), f"🔊 {tr('Voice preview ready: {}', role_name)}"
        except Exception as exc:
            return None, f"❌ {tr('Preview failed: {}', str(exc))}"

    # 3. Kokoro Studio local live preview
    if tts_idx == tts.KOKORO_TTS:
        out_wav = prev_dir / f"{safe_tag}.wav"
        try:
            import numpy as np
            import soundfile as sf
            from videotrans.tts._kokoro import (
                _get_kokoro_pipeline,
                _kokoro_local_available,
                _resolve_kokoro_lang_code,
            )

            if not _kokoro_local_available():
                return None, f"⚠️ {tr('Kokoro local package not installed')}"
            k_lang = _resolve_kokoro_lang_code(role_name, lang2)
            pipeline = _get_kokoro_pipeline(k_lang)
            parts = []
            for _gs, _ps, audio in pipeline(sample_text, voice=role_name, speed=1.0):
                if audio is not None and len(audio) > 0:
                    arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
                    parts.append(arr.astype(np.float32))
            if parts:
                sf.write(str(out_wav), np.concatenate(parts, axis=0), 24000, format="WAV")
                return str(out_wav), f"🔊 {tr('Voice preview ready: {}', role_name)}"
        except Exception as exc:
            return None, f"❌ {tr('Preview failed: {}', str(exc))}"

    # 4. gTTS live preview
    if tts_idx == tts.G_TTS:
        out_mp3 = prev_dir / f"{safe_tag}.mp3"
        try:
            from gtts import gTTS

            gTTS(text=sample_text, lang=lang2).save(str(out_mp3))
            if out_mp3.is_file():
                return str(out_mp3), f"🔊 {tr('Voice preview ready: {}', role_name)}"
        except Exception as exc:
            return None, f"❌ {tr('Preview failed: {}', str(exc))}"

    return None, f"ℹ️ {tr('Direct preview is available for Library voices, Edge-TTS, Kokoro Studio and gTTS')}"


def build_ui(theme=None, css=None):
    import gradio as gr

    # Refresh device list in ComboBox_Data after check_hardware_availability()
    if isinstance(getattr(config, "ACCESS_DEVICES", None), dict) and config.ACCESS_DEVICES:
        ComboBox_Data["device_name"] = list(config.ACCESS_DEVICES.values())

    blocks_kwargs = {"title": "VoxDub Studio — AI Video Dubbing"}
    blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
    if theme is not None and "theme" in blocks_sig:
        blocks_kwargs["theme"] = theme
    if css is not None and "css" in blocks_sig:
        blocks_kwargs["css"] = css

    with gr.Blocks(**blocks_kwargs) as app:
        gr.HTML(_hardware_badge_html())

        with gr.Tabs():
            # === Tab 1: 视频翻译 ===
            with gr.Tab(tr("Video Translation"), id="translate"):
                _init_recogn_idx = (
                    int(_user_params.get("recogn_type", DEFAULT_RECOGN))
                    if str(_user_params.get("recogn_type", "")).isdigit()
                    else DEFAULT_RECOGN
                )
                _init_trans_idx = (
                    int(_user_params.get("translate_type", DEFAULT_TRANSLATE))
                    if str(_user_params.get("translate_type", "")).isdigit()
                    else DEFAULT_TRANSLATE
                )
                _init_tts_idx_state = (
                    int(_user_params.get("tts_type", DEFAULT_TTS))
                    if str(_user_params.get("tts_type", "")).isdigit()
                    else DEFAULT_TTS
                )
                prev_recogn = gr.State(value=RECOGN_NAMES[_init_recogn_idx])
                prev_translate = gr.State(value=TRANSLATE_NAMES[_init_trans_idx])
                prev_tts = gr.State(value=TTS_NAMES[_init_tts_idx_state])

                with gr.Row(elem_classes=["voxdub-presets"]):
                    preset_fast_btn = gr.Button(
                        tr("Preset: Fast Free Dubbing"), size="sm", variant="secondary"
                    )
                    preset_omnivoice_btn = gr.Button(
                        tr("Preset: OmniVoice Clone"), size="sm", variant="secondary"
                    )
                    preset_chatterbox_btn = gr.Button(
                        tr("Preset: ChatterBox Clone"), size="sm", variant="secondary"
                    )
                    preset_fish_btn = gr.Button(
                        tr("Preset: Fish Audio S2-Pro"), size="sm", variant="secondary"
                    )
                    preset_kokoro_btn = gr.Button(
                        tr("Preset: Kokoro Studio"), size="sm", variant="secondary"
                    )
                    preset_f5_btn = gr.Button(
                        tr("Preset: F5-TTS Clone"), size="sm", variant="secondary"
                    )
                    preset_cinema_btn = gr.Button(
                        tr("Preset: Cinema (Keep BGM)"), size="sm", variant="secondary"
                    )
                preset_status = gr.Markdown("", visible=False)

                with gr.Row():
                    with gr.Column(scale=3):
                        input_file = gr.Video(
                            label=tr("Select Video File"), interactive=True
                        )

                        with gr.Accordion(
                            tr("Import from Video URL (YouTube, TikTok, etc.)"),
                            open=False,
                        ):
                            with gr.Row():
                                url_input = gr.Textbox(
                                    placeholder=tr("Paste a video URL here..."),
                                    show_label=False,
                                    scale=4,
                                )
                                url_download_btn = gr.Button(
                                    tr("Download URL"),
                                    variant="secondary",
                                    scale=1,
                                )
                            url_status = gr.Markdown("")

                        url_download_btn.click(
                            fn=_download_video_from_url,
                            inputs=[url_input],
                            outputs=[input_file, url_status],
                        )

                        recogn_choice = gr.Dropdown(
                            choices=RECOGN_NAMES,
                            value=RECOGN_NAMES[_init_recogn_idx],
                            label=tr("ASR Channel"),
                            interactive=True,
                        )
                        model_choice = gr.Dropdown(
                            choices=FASTER_MODEL_NAMES,
                            value=_user_params.get("model_name", DEFAULT_MODEL),
                            label=tr("Model"),
                            interactive=True,
                        )

                        translate_choice = gr.Dropdown(
                            choices=TRANSLATE_NAMES,
                            value=TRANSLATE_NAMES[
                                int(
                                    _user_params.get(
                                        "translate_type", DEFAULT_TRANSLATE
                                    )
                                )
                                if str(_user_params.get("translate_type", "")).isdigit()
                                else DEFAULT_TRANSLATE
                            ],
                            label=tr("Translation Channel"),
                            interactive=True,
                        )
                        source_lang = gr.Dropdown(
                            choices=LANG_CHOICES,
                            value=_lang_code_from_display(
                                _user_params.get("source_language", DEFAULT_SOURCE_LANG)
                            ),
                            label=tr("Source Language"),
                            interactive=True,
                        )
                        _saved_target = _user_params.get("target_language", "")
                        _init_target_val = (
                            _lang_code_from_display(_saved_target)
                            if _saved_target and _saved_target != "-"
                            else DEFAULT_TARGET_LANG
                        )
                        target_lang = gr.Dropdown(
                            choices=[("-", "-")] + LANG_CHOICES,
                            value=_init_target_val,
                            label=tr("Target Language"),
                            interactive=True,
                        )

                        tts_choice = gr.Dropdown(
                            choices=TTS_NAMES,
                            value=TTS_NAMES[
                                int(_user_params.get("tts_type", DEFAULT_TTS))
                                if str(_user_params.get("tts_type", "")).isdigit()
                                else DEFAULT_TTS
                            ],
                            label=tr("TTS Channel"),
                            interactive=True,
                        )
                        # 根据已加载的TTS渠道和目标语言预填充角色列表
                        _init_tts_idx = (
                            int(_user_params.get("tts_type", DEFAULT_TTS))
                            if str(_user_params.get("tts_type", "")).isdigit()
                            else DEFAULT_TTS
                        )
                        _init_langcode = _effective_role_lang(_init_target_val)
                        try:
                            _init_roles = role_menu(
                                _init_tts_idx, langcode=_init_langcode
                            )
                            if not _init_roles:
                                _init_roles = ["No"]
                        except Exception:
                            _init_roles = ["No"]
                        _saved_role = _user_params.get("voice_role", "No")
                        _init_role_val = (
                            _saved_role
                            if _saved_role in _init_roles and _saved_role != "No"
                            else _default_speaker_for_roles(_init_roles, _init_langcode, _init_tts_idx)
                        )
                        with gr.Row():
                            voice_role = gr.Dropdown(
                                choices=_init_roles,
                                value=_init_role_val,
                                label=tr("Voice Role"),
                                interactive=True,
                                scale=4,
                            )
                            voice_preview_btn = gr.Button(
                                tr("Preview Voice"),
                                variant="secondary",
                                size="sm",
                                scale=1,
                            )
                        voice_preview_audio = gr.Audio(
                            value=_instant_role_preview(_init_role_val),
                            label=tr("Voice Audio Preview"),
                            interactive=False,
                        )
                        voice_preview_status = gr.Markdown("", visible=False)
                        cross_lingual_hint = _cross_lingual_hint_md(_init_tts_idx)

                        with gr.Row():
                            voice_autorate = gr.Checkbox(
                                label=tr("Audio Speedup"), value=True
                            )
                            video_autorate = gr.Checkbox(
                                label=tr("Video Slowdown"), value=False
                            )
                            strict_speech_sync = gr.Checkbox(
                                label=tr("Strict Speech-End Sync"),
                                value=str(_user_settings.get("strict_speech_sync", "true")).lower() not in ("false", "0"),
                            )
                        with gr.Row():
                            voice_rate = gr.Slider(
                                minimum=-50,
                                maximum=50,
                                value=int(
                                    str(_user_params.get("voice_rate", "0")).replace(
                                        "%", ""
                                    )
                                ),
                                step=1,
                                label=tr("Voice Speed (%)"),
                            )
                            volume_rate = gr.Slider(
                                minimum=-95,
                                maximum=100,
                                value=int(
                                    str(_user_params.get("volume", "0")).replace(
                                        "%", ""
                                    )
                                ),
                                step=1,
                                label=tr("Volume (%)"),
                            )
                            pitch_rate = gr.Slider(
                                minimum=-100,
                                maximum=100,
                                value=int(
                                    str(_user_params.get("pitch", "0")).replace(
                                        "Hz", ""
                                    )
                                ),
                                step=1,
                                label=tr("Pitch (Hz)"),
                            )
                        subtitle_type = gr.Dropdown(
                            choices=list(SUBTITLE_TYPES.keys()),
                            value=list(SUBTITLE_TYPES.keys())[
                                int(_user_params.get("subtitle_type", 1))
                                if str(_user_params.get("subtitle_type", "")).isdigit()
                                   and int(_user_params.get("subtitle_type", 1))
                                   < len(SUBTITLE_TYPES)
                                else 1
                            ],
                            label=tr("Subtitle Embedding Type"),
                            interactive=True,
                        )
                        build_ass_editor()

                        with gr.Accordion(tr("More Settings"), open=False):
                            with gr.Row():
                                remove_noise = gr.Checkbox(
                                    label=tr("Noise Reduction"), value=False
                                )
                                fix_punc = gr.Dropdown(
                                    choices=list(PUNC_OPTIONS.keys()),
                                    value=tr("Default punctuation"),
                                    label=tr("Punctuation Processing"),
                                    interactive=True,
                                )
                            with gr.Row():
                                is_separate = gr.Checkbox(
                                    label=tr("Separate Vocals and BGM"), value=False
                                )
                                embed_bgm = gr.Checkbox(
                                    label=tr("Re-embed Background Audio"), value=True
                                )
                            with gr.Row():
                                loop_bgm = gr.Dropdown(
                                    choices=list(LOOP_BGM_OPTIONS.keys()),
                                    value=tr("Truncate background audio"),
                                    label=tr("Background Audio Processing"),
                                    interactive=True,
                                )
                                backaudio_volume = gr.Slider(
                                    minimum=0.0,
                                    maximum=2.0,
                                    value=float(
                                        _user_params.get(
                                            "backaudio_volume",
                                            settings.get("backaudio_volume", 0.8),
                                        )
                                    ),
                                    step=0.1,
                                    label=tr("Background Audio Volume"),
                                )
                            with gr.Row():
                                enable_diariz = gr.Checkbox(
                                    label=tr("Enable Speaker Diarization"),
                                    value=bool(_user_params.get("enable_diariz", False)),
                                )
                                speaker_engine = gr.Dropdown(
                                    choices=["built", "pyannote", "nemotron-3-diarization", "ali_CAM"],
                                    value=str(_user_settings.get("speaker_type", "built")),
                                    label=tr("Diarization Engine"),
                                    interactive=True,
                                )
                                nums_diariz = gr.Slider(
                                    minimum=-1,
                                    maximum=10,
                                    value=int(_user_params.get("nums_diariz", -1)),
                                    step=1,
                                    label=tr("Number of Speakers (-1 = Auto)"),
                                )

                        _device_choices = _build_device_choices()
                        _saved_device = str(_user_settings.get("device_name", "auto"))
                        _device_values = [v for _, v in _device_choices]
                        _cuda_devices = [v for v in _device_values if str(v).startswith("cuda")]
                        if _cuda_devices and (_is_colab_env() or _saved_device in ("auto", "cpu", "")):
                            _default_device = _cuda_devices[0]
                        elif _saved_device in _device_values:
                            _default_device = _saved_device
                        elif _cuda_devices:
                            _default_device = _cuda_devices[0]
                        else:
                            _default_device = _device_values[0]
                        _has_gpu = bool(_cuda_devices) or bool(exists_hard())
                        with gr.Row():
                            cuda_accel = gr.Checkbox(
                                label=tr("Enable accelerator"),
                                value=True if _has_gpu else False,
                            )
                            device_choice = gr.Dropdown(
                                choices=_device_choices,
                                value=_default_device,
                                label=tr("Compute Device"),
                                interactive=True,
                            )
                        channel_warning = gr.Markdown("", visible=False)

                        start_btn = gr.Button(
                            tr("Start"), variant="primary", size="lg"
                        )

                    with gr.Column(scale=2):
                        log_output = gr.Textbox(
                            label=tr("Execution Log"), lines=20, interactive=False
                        )
                        video_preview = gr.Video(
                            label=tr("Video Preview"), interactive=False
                        )
                        result_files = gr.File(
                            label=tr("Output Files (Click to Download)"), interactive=False
                        )

                # 渠道验证并更新模型列表
                def validate_recogn(choice, prev):
                    idx = _recogn_index_from_display(choice)

                    _rs = recognition.is_input_api(recogn_type=idx, return_str=True)
                    if _rs is not True:
                        msg = tr("Channel '{}' is currently unavailable and has been rolled back").format(choice)
                        gr.Warning(msg)
                        return prev, prev, gr.Markdown(f"⚠️ {msg}", visible=True), gr.update()

                    # 根据渠道更新模型下拉框
                    models = []
                    disabled = False
                    if idx in recognition.ALLOW_CHANGE_MODEL:
                        models = recognition.get_model_by_type(idx)
                    else:
                        models = FASTER_MODEL_NAMES
                        disabled = True

                    if models:
                        default_val = models[0] if models else ""
                        return (
                            choice,
                            choice,
                            gr.Markdown("", visible=False),
                            gr.update(
                                choices=models,
                                value=default_val,
                                interactive=not disabled,
                            ),
                        )
                    return choice, choice, gr.Markdown("", visible=False), gr.update(interactive=False)

                def validate_translate(choice, prev):
                    idx = _translate_index_from_display(choice)
                    _rs = translator.is_allow_translate(
                        translate_type=idx, return_str=True
                    )
                    if _rs is not True:
                        msg = tr("Channel '{}' is currently unavailable and has been rolled back").format(choice)
                        gr.Warning(msg)
                        return prev, prev, gr.Markdown(f"⚠️ {msg}", visible=True)
                    return choice, choice, gr.Markdown("", visible=False)

                def tts_change_handler(choice, prev, target_display):
                    idx = _tts_index_from_display(choice)
                    warning_md = gr.Markdown("", visible=False)
                    _rs = tts.is_input_api(tts_type=idx, return_str=True)
                    if _rs is not True:
                        msg = tr("Channel '{}' is currently unavailable and has been rolled back").format(choice)
                        gr.Warning(msg)
                        choice = prev
                        warning_md = gr.Markdown(f"⚠️ {msg}", visible=True)
                    tts_idx = _tts_index_from_display(choice)
                    lang_code = _effective_role_lang(target_display)
                    try:
                        roles = role_menu(tts_idx, langcode=lang_code)
                        if not roles:
                            roles = ["No"]
                    except Exception:
                        roles = ["No"]
                    first_role = _default_speaker_for_roles(roles, lang_code, tts_idx)
                    return (
                        choice,
                        choice,
                        gr.update(choices=roles, value=first_role),
                        warning_md,
                        _instant_role_preview(first_role),
                        _cross_lingual_hint_md(tts_idx),
                    )

                recogn_choice.change(
                    fn=validate_recogn,
                    inputs=[recogn_choice, prev_recogn],
                    outputs=[recogn_choice, prev_recogn, channel_warning, model_choice],
                )
                translate_choice.change(
                    fn=validate_translate,
                    inputs=[translate_choice, prev_translate],
                    outputs=[translate_choice, prev_translate, channel_warning],
                )
                tts_choice.change(
                    fn=tts_change_handler,
                    inputs=[tts_choice, prev_tts, target_lang],
                    outputs=[
                        tts_choice,
                        prev_tts,
                        voice_role,
                        channel_warning,
                        voice_preview_audio,
                        cross_lingual_hint,
                    ],
                )
                voice_role.change(
                    fn=_instant_role_preview,
                    inputs=[voice_role],
                    outputs=[voice_preview_audio],
                )
                voice_preview_btn.click(
                    fn=lambda t_disp, r_name, tgt: (
                        lambda aud, msg: (aud, gr.Markdown(msg, visible=bool(msg)))
                    )(*_synthesize_or_load_voice_preview(t_disp, r_name, tgt)),
                    inputs=[tts_choice, voice_role, target_lang],
                    outputs=[voice_preview_audio, voice_preview_status],
                )

                # Quick Dubbing & TTS Engine Presets (MKtranslate-inspired)
                def _tts_name_by_id(tts_id: int) -> str:
                    prov = tts.ID_NAME_DICT.get(tts_id)
                    return prov.name if prov else TTS_NAMES[0]

                def _pick_best_role(roles, lang_code: str, is_clone_engine: bool) -> str:
                    if not roles:
                        return "No"
                    l2 = (lang_code or "").lower().split("-")[0]
                    if is_clone_engine:
                        if l2 == "fr":
                            for pref in ("ref_homme_fr.wav", "ref_femme_fr.wav", "clone"):
                                if pref in roles:
                                    return pref
                        elif l2 == "en":
                            for pref in ("en_female_1.wav", "en_female_2.wav", "clone"):
                                if pref in roles:
                                    return pref
                        elif l2 == "zh":
                            for pref in ("zh_female_cosy.wav", "zh_male_bj.wav", "clone"):
                                if pref in roles:
                                    return pref
                        if "clone" in roles:
                            return "clone"
                    for r in roles:
                        if r != "No":
                            return r
                    return roles[0]

                def _apply_preset(preset_key, target_display):
                    fast_recogn = RECOGN_NAMES[0]
                    fast_trans = TRANSLATE_NAMES[0]
                    lang_code = _effective_role_lang(target_display)
                    is_clone_engine = False

                    if preset_key == "fast":
                        chosen_tts = _tts_name_by_id(tts.EDGE_TTS)
                        sep, bgm, v_auto, sub_t = False, True, True, tr("Embed hard subtitles")
                        label = tr("Preset: Fast Free Dubbing")
                    elif preset_key == "omnivoice":
                        chosen_tts = _tts_name_by_id(tts.OMNIVOICE_TTS)
                        sep, bgm, v_auto, sub_t = True, True, True, tr("Embed hard subtitles")
                        label = tr("Preset: OmniVoice Clone")
                        is_clone_engine = True
                    elif preset_key == "chatterbox":
                        chosen_tts = _tts_name_by_id(tts.CHATTERBOX_TTS)
                        sep, bgm, v_auto, sub_t = True, True, True, tr("Embed hard subtitles")
                        label = tr("Preset: ChatterBox Clone")
                        is_clone_engine = True
                    elif preset_key == "fish":
                        chosen_tts = _tts_name_by_id(tts.FISHTTS)
                        sep, bgm, v_auto, sub_t = True, True, True, tr("Embed hard subtitles")
                        label = tr("Preset: Fish Audio S2-Pro")
                        is_clone_engine = True
                    elif preset_key == "kokoro":
                        chosen_tts = _tts_name_by_id(tts.KOKORO_TTS)
                        sep, bgm, v_auto, sub_t = True, True, True, tr("Embed hard subtitles")
                        label = tr("Preset: Kokoro Studio")
                    elif preset_key == "f5":
                        chosen_tts = _tts_name_by_id(tts.F5_TTS)
                        sep, bgm, v_auto, sub_t = True, True, True, tr("Embed hard subtitles")
                        label = tr("Preset: F5-TTS Clone")
                        is_clone_engine = True
                    else:
                        chosen_tts = _tts_name_by_id(tts.EDGE_TTS)
                        sep, bgm, v_auto, sub_t = True, True, True, tr("Embed hard subtitles")
                        label = tr("Preset: Cinema (Keep BGM)")

                    tts_idx = _tts_index_from_display(chosen_tts)
                    try:
                        roles = role_menu(tts_idx, langcode=lang_code) or ["No"]
                    except Exception:
                        roles = ["No"]
                    role_val = _default_speaker_for_roles(roles, lang_code, tts_idx)
                    return (
                        fast_recogn,
                        DEFAULT_MODEL,
                        fast_trans,
                        chosen_tts,
                        chosen_tts,
                        gr.update(choices=roles, value=role_val),
                        _instant_role_preview(role_val),
                        _cross_lingual_hint_md(tts_idx),
                        v_auto,
                        sep,
                        bgm,
                        sub_t,
                        gr.Markdown(f"✅ {tr('Preset applied: {}', label)}", visible=True),
                    )

                _preset_outputs = [
                    recogn_choice,
                    model_choice,
                    translate_choice,
                    tts_choice,
                    prev_tts,
                    voice_role,
                    voice_preview_audio,
                    cross_lingual_hint,
                    voice_autorate,
                    is_separate,
                    embed_bgm,
                    subtitle_type,
                    preset_status,
                ]
                preset_fast_btn.click(
                    fn=lambda t: _apply_preset("fast", t),
                    inputs=[target_lang],
                    outputs=_preset_outputs,
                )
                preset_omnivoice_btn.click(
                    fn=lambda t: _apply_preset("omnivoice", t),
                    inputs=[target_lang],
                    outputs=_preset_outputs,
                )
                preset_chatterbox_btn.click(
                    fn=lambda t: _apply_preset("chatterbox", t),
                    inputs=[target_lang],
                    outputs=_preset_outputs,
                )
                preset_fish_btn.click(
                    fn=lambda t: _apply_preset("fish", t),
                    inputs=[target_lang],
                    outputs=_preset_outputs,
                )
                preset_kokoro_btn.click(
                    fn=lambda t: _apply_preset("kokoro", t),
                    inputs=[target_lang],
                    outputs=_preset_outputs,
                )
                preset_f5_btn.click(
                    fn=lambda t: _apply_preset("f5", t),
                    inputs=[target_lang],
                    outputs=_preset_outputs,
                )
                preset_cinema_btn.click(
                    fn=lambda t: _apply_preset("cinema", t),
                    inputs=[target_lang],
                    outputs=_preset_outputs,
                )

                def update_voice_roles(tts_display, target_display):
                    tts_idx = _tts_index_from_display(tts_display)
                    lang_code = _effective_role_lang(target_display)
                    try:
                        roles = role_menu(tts_idx, langcode=lang_code)
                        if not roles:
                            roles = ["No"]
                    except Exception:
                        roles = ["No"]
                    picked = _default_speaker_for_roles(roles, lang_code, tts_idx)
                    return gr.update(choices=roles, value=picked), _instant_role_preview(picked)

                target_lang.change(
                    fn=update_voice_roles,
                    inputs=[tts_choice, target_lang],
                    outputs=[voice_role, voice_preview_audio],
                )

                # 执行翻译
                _BTN_RUNNING = gr.update(value=tr("Processing..."), interactive=False)
                _BTN_IDLE = gr.update(value=tr("Start"), interactive=True)

                def run_translation(
                        file_path,
                        recogn_display,
                        model_name,
                        translate_display,
                        source_display,
                        target_display,
                        tts_display,
                        voice_role_name,
                        voice_autorate_val,
                        video_autorate_val,
                        voice_rate_val,
                        volume_rate_val,
                        pitch_rate_val,
                        subtitle_type_name,
                        remove_noise_val,
                        fix_punc_name,
                        is_separate_val,
                        embed_bgm_val,
                        loop_bgm_name,
                        backaudio_volume_val,
                        enable_diariz_val,
                        speaker_engine_val,
                        nums_diariz_val,
                        cuda_val,
                        device_val,
                        strict_sync_val,
                ):
                    print(f"{file_path=}")
                    if not file_path:
                        yield tr("Please select a video or audio file first"), None, [], _BTN_IDLE
                        return
                    _user_settings["strict_speech_sync"] = bool(strict_sync_val)
                    _save_settings(_user_settings)
                    if speaker_engine_val:
                        _user_settings["speaker_type"] = str(speaker_engine_val)
                        _save_settings(_user_settings)
                    if device_val:
                        _user_settings["device_name"] = device_val
                        _save_settings(_user_settings)
                        if device_val == "cpu":
                            cuda_val = False
                        elif str(device_val).startswith(("vulkan", "cuda")):
                            cuda_val = True
                    app_cfg.current_status = "ing"
                    # 清空上次的日志、预览和输出，显示执行中状态
                    yield "", None, [], _BTN_RUNNING

                    log_lines = []

                    def log(msg):
                        log_lines.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
                        return "\n".join(log_lines)

                    recogn_idx = _recogn_index_from_display(recogn_display)
                    translate_idx = _translate_index_from_display(translate_display)
                    tts_idx = _tts_index_from_display(tts_display)
                    source_code = _lang_code_from_display(source_display)
                    target_code = _lang_code_from_display(target_display)
                    subtitle_val = SUBTITLE_TYPES.get(subtitle_type_name, 1)
                    fix_punc_val = PUNC_OPTIONS.get(fix_punc_name, 0)
                    loop_bgm_val = LOOP_BGM_OPTIONS.get(loop_bgm_name, 0)

                    try:
                        app_cfg.exit_soft = False
                        app_cfg.exec_mode = "cli"


                        _file_obj = tools.format_video(
                            Path(file_path).absolute().as_posix()
                        )
                        _nospacebasename = (
                            _file_obj["basename"].replace(" ", "-").replace(".", "-")
                        )
                        _cache_folder = f"{TEMP_DIR}/{_file_obj['uuid']}"
                        app_cfg.rm_uuid(_file_obj["uuid"])
                        _target_dir = str((OUTPUT_ROOT / _nospacebasename).resolve())
                        _file_obj["target_dir"] = _target_dir
                        Path(_cache_folder).mkdir(parents=True, exist_ok=True)
                        target_path = Path(_target_dir)
                        if target_path.exists():
                            for f in sorted(target_path.rglob("*")):
                                if f.is_file():
                                    if f.suffix.lower() in [".mp4", ".mkv"]:
                                        f.unlink(missing_ok=True)
                        Path(_target_dir).mkdir(parents=True, exist_ok=True)

                        from dataclasses import asdict

                        common_params = {
                            "name": file_path,
                            "cache_folder": _cache_folder,
                        }
                        common_params.update(asdict(_file_obj))
                        yield (
                            log(tr("Source File: {}", Path(file_path).name)),
                            None,
                            [],
                            _BTN_RUNNING,
                        )

                        vtv_params = {
                            "source_language_code": source_code,
                            "target_language_code": target_code,
                            "recogn_type": recogn_idx,
                            "model_name": model_name,
                            "is_cuda": cuda_val,
                            "remove_noise": remove_noise_val,
                            "enable_diariz": bool(enable_diariz_val),
                            "nums_diariz": int(nums_diariz_val),
                            "detect_language": source_code,
                            "rephrase": 0,
                            "fix_punc": fix_punc_val,
                            "tts_type": tts_idx,
                            "tts_model_name": params.get("audiocpp_model", "omnivoice") if tts_idx == tts.AUDIOCPP_TTS else None,
                            "voice_role": voice_role_name,
                            "voice_rate": _format_rate(int(voice_rate_val)),
                            "volume": _format_rate(int(volume_rate_val)),
                            "pitch": _format_pitch(int(pitch_rate_val)),
                            "voice_autorate": voice_autorate_val,
                            "video_autorate": video_autorate_val,
                            "align_sub_audio": True,
                            "translate_type": translate_idx,
                            "is_separate": is_separate_val,
                            "recogn2pass": False,
                            "subtitle_type": subtitle_val,
                            "clear_cache": True,
                            "embed_bgm": embed_bgm_val,
                            "loop_backaudio": loop_bgm_val,
                            "backaudio_volume": backaudio_volume_val,
                            "background_music": "",
                        }
                        params_dict = {**common_params, **vtv_params}

                        yield (
                            log(
                                tr(
                                    "ASR: {}  Translation: {}  TTS: {}",
                                    RECOGN_NAMES[recogn_idx],
                                    TRANSLATE_NAMES[translate_idx],
                                    TTS_NAMES[tts_idx],
                                )
                            ),
                            None,
                            [],
                            _BTN_RUNNING,
                        )
                        yield (
                            log(
                                tr(
                                    "Language: {} -> {}  Role: {}",
                                    source_code,
                                    target_code,
                                    voice_role_name,
                                )
                            ),
                            None,
                            [],
                            _BTN_RUNNING,
                        )
                        yield log(""), None, [], _BTN_RUNNING

                        yield log(tr("Starting video translation...")), None, [], _BTN_RUNNING
                        from videotrans.task.trans_create import TransCreate
                        from videotrans.task.taskcfg import TaskCfgVTT

                        trk = TransCreate(cfg=TaskCfgVTT(**params_dict))

                        stages = [
                            (tr("Stage 1/8: Preprocessing..."), "prepare", tr("Preprocessing completed")),
                            (tr("Stage 2/8: Speech recognition..."), "recogn", tr("Speech recognition completed")),
                            (
                                tr("Stage 3/8: Speaker diarization..."),
                                "diariz",
                                tr("Speaker diarization completed"),
                            ),
                            (tr("Stage 4/8: Subtitle translation..."), "trans", tr("Subtitle translation completed")),
                            (
                                tr("Stage 5/8: Dubbing generation..."),
                                "dubbing",
                                tr("Dubbing generation completed"),
                            ),
                            (tr("Stage 6/8: Audio-video alignment..."), "align", tr("Audio-video alignment completed")),
                            (
                                tr("Stage 7/8: Second-pass recognition..."),
                                "recogn2pass",
                                tr("Second-pass recognition completed"),
                            ),
                            (
                                tr("Stage 8/8: Final assembly..."),
                                "assembling",
                                tr("Final assembly completed"),
                            ),
                        ]
                        import queue as _queue
                        import threading as _threading

                        def _run_stage_streaming(stage_label, method_name):
                            msg_q = _queue.Queue()
                            err_box = [None]
                            done_ev = _threading.Event()
                            prev_hook = getattr(app_cfg, "webui_log_hook", None)

                            def _hook(m):
                                clean = (m or "").strip()
                                if clean:
                                    msg_q.put(clean)

                            def _worker():
                                try:
                                    getattr(trk, method_name)()
                                except Exception as exc:
                                    err_box[0] = exc
                                finally:
                                    done_ev.set()

                            app_cfg.webui_log_hook = _hook
                            t0 = time.time()
                            last_hb = t0
                            th = _threading.Thread(target=_worker, daemon=True)
                            th.start()
                            try:
                                while not done_ev.is_set() or not msg_q.empty():
                                    drained = False
                                    while True:
                                        try:
                                            m = msg_q.get_nowait()
                                            # Collapse repetitive "Transcoding video Xs" / "Merging Xs" lines
                                            if (
                                                log_lines
                                                and (
                                                    m.startswith(("Transcoding video", "Merging  "))
                                                    and any(
                                                        p in log_lines[-1]
                                                        for p in ("Transcoding video", "Merging  ")
                                                    )
                                                )
                                            ):
                                                log_lines[-1] = f"[{time.strftime('%H:%M:%S')}]   ↳ {m}"
                                            else:
                                                log_lines.append(f"[{time.strftime('%H:%M:%S')}]   ↳ {m}")
                                            if len(log_lines) > 250:
                                                del log_lines[:50]
                                            drained = True
                                        except _queue.Empty:
                                            break
                                    now = time.time()
                                    if drained:
                                        last_hb = now
                                        yield "\n".join(log_lines)
                                    elif now - last_hb >= 5.0 and not done_ev.is_set():
                                        last_hb = now
                                        yield "\n".join(log_lines) + f"\n[⏳ {stage_label} — {int(now - t0)}s elapsed...]"
                                    if not done_ev.is_set():
                                        time.sleep(0.5)
                            finally:
                                app_cfg.webui_log_hook = prev_hook
                            if err_box[0] is not None:
                                raise err_box[0]

                        for stage_name, method, done_msg in stages:
                            yield log(stage_name), None, [], _BTN_RUNNING
                            for live_text in _run_stage_streaming(stage_name, method):
                                yield live_text, None, [], _BTN_RUNNING
                            if method != "assembling":
                                yield log(f"✓ {done_msg}"), None, [], _BTN_RUNNING

                        trk.task_done()
                        yield log(tr("Video synthesis completed")), None, [], _BTN_RUNNING
                        yield log(tr("All tasks completed!")), None, [], _BTN_RUNNING

                        output_files, video_preview_path = [], None

                        if target_path.exists():
                            for f in sorted(target_path.rglob("*")):
                                if f.is_file():
                                    if (
                                            f.suffix.lower() == ".mp4"
                                            and video_preview_path is None
                                    ):
                                        video_preview_path = str(f)
                                    output_files.append(str(f))
                        if not output_files and video_preview_path is None:
                            for f in sorted(Path(_cache_folder).rglob("*")):
                                if f.is_file():
                                    if (
                                            f.suffix.lower() == ".mp4"
                                            and video_preview_path is None
                                    ):
                                        video_preview_path = str(f)
                                    elif f.suffix.lower() in (
                                            ".mkv",
                                            ".wav",
                                            ".srt",
                                            ".txt",
                                            ".mp3",
                                    ):
                                        output_files.append(str(f))
                        # 添加当天日志文件到输出列表
                        import datetime

                        log_file = (
                                Path(ROOT_DIR)
                                / "logs"
                                / f"{datetime.datetime.now().strftime('%Y%m%d')}.log"
                        )
                        if log_file.exists():
                            output_files.append(str(log_file))

                        yield (
                            log(tr("Output Directory: {}", _target_dir)),
                            video_preview_path,
                            output_files,
                            _BTN_IDLE,
                        )

                    except Exception as e:
                        tb = traceback.format_exc()
                        yield (
                            log(tr("Execution error: {}\n\n{}", str(e), tb)),
                            None,
                            [],
                            _BTN_IDLE,
                        )

                start_btn.click(
                    fn=run_translation,
                    inputs=[
                        input_file,
                        recogn_choice,
                        model_choice,
                        translate_choice,
                        source_lang,
                        target_lang,
                        tts_choice,
                        voice_role,
                        voice_autorate,
                        video_autorate,
                        voice_rate,
                        volume_rate,
                        pitch_rate,
                        subtitle_type,
                        remove_noise,
                        fix_punc,
                        is_separate,
                        embed_bgm,
                        loop_bgm,
                        backaudio_volume,
                        enable_diariz,
                        speaker_engine,
                        nums_diariz,
                        cuda_accel,
                        device_choice,
                        strict_speech_sync,
                    ],
                    outputs=[log_output, video_preview, result_files, start_btn],
                )

            # === Tab 2: 📝 Speech to Text (Audio / Video / Mic / URL -> SRT / TXT / VTT / ASS) ===
            with gr.Tab(tr("Speech to Text"), id="stt"):
                gr.Markdown(tr("STT Overview"))
                _tb_sig = inspect.signature(gr.Textbox.__init__).parameters
                _copy_kw = {"show_copy_button": True} if "show_copy_button" in _tb_sig else {}

                stt_prev_recogn = gr.State(value=RECOGN_NAMES[DEFAULT_RECOGN])
                with gr.Row():
                    with gr.Column(scale=3):
                        stt_file_input = gr.File(
                            label=tr("Upload Audio or Video File"),
                            type="filepath",
                            file_types=[
                                ".mp4", ".mkv", ".avi", ".mov", ".webm",
                                ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac",
                            ],
                        )
                        stt_mic_input = gr.Audio(
                            label=tr("Or Record / Drop Audio Clip"),
                            type="filepath",
                            sources=["microphone", "upload"],
                        )
                        with gr.Accordion(
                            tr("Import from Video URL (YouTube, TikTok, etc.)"),
                            open=False,
                        ):
                            with gr.Row():
                                stt_url_input = gr.Textbox(
                                    placeholder=tr("Paste a video URL here..."),
                                    show_label=False,
                                    scale=4,
                                )
                                stt_url_btn = gr.Button(
                                    tr("Download URL"), variant="secondary", scale=1
                                )
                            stt_url_status = gr.Markdown("")

                        stt_url_btn.click(
                            fn=_download_video_from_url,
                            inputs=[stt_url_input],
                            outputs=[stt_file_input, stt_url_status],
                        )

                        with gr.Row():
                            stt_recogn_choice = gr.Dropdown(
                                choices=RECOGN_NAMES,
                                value=RECOGN_NAMES[DEFAULT_RECOGN],
                                label=tr("ASR Channel"),
                                interactive=True,
                            )
                            stt_model_choice = gr.Dropdown(
                                choices=FASTER_MODEL_NAMES,
                                value=DEFAULT_MODEL,
                                label=tr("Model"),
                                interactive=True,
                            )

                        with gr.Row():
                            stt_lang = gr.Dropdown(
                                choices=[("Auto", "auto")] + LANG_CHOICES,
                                value="auto",
                                label=tr("Audio Language"),
                                interactive=True,
                            )
                            stt_out_format = gr.Dropdown(
                                choices=["srt", "txt", "vtt", "ass"],
                                value="srt",
                                label=tr("Output Subtitle Format"),
                                interactive=True,
                            )

                        with gr.Row():
                            stt_remove_noise = gr.Checkbox(
                                label=tr("Noise Reduction"), value=False
                            )
                            stt_fix_punc = gr.Dropdown(
                                choices=list(PUNC_OPTIONS.keys()),
                                value=tr("Default punctuation"),
                                label=tr("Punctuation Processing"),
                                interactive=True,
                            )

                        with gr.Accordion(tr("Multi-Speaker Diarization"), open=False):
                            with gr.Row():
                                stt_enable_diariz = gr.Checkbox(
                                    label=tr("Enable Speaker Diarization"), value=False
                                )
                                stt_spk_insert = gr.Checkbox(
                                    label=tr("Insert Speaker Labels"), value=True
                                )
                            with gr.Row():
                                stt_speaker_engine = gr.Dropdown(
                                    choices=["built", "pyannote", "nemotron-3-diarization", "ali_CAM"],
                                    value=str(_user_settings.get("speaker_type", "built")),
                                    label=tr("Diarization Engine"),
                                    interactive=True,
                                )
                                stt_nums_diariz = gr.Slider(
                                    minimum=0,
                                    maximum=10,
                                    value=0,
                                    step=1,
                                    label=tr("Speakers (0 = Auto)"),
                                )

                        with gr.Row():
                            stt_cuda_accel = gr.Checkbox(
                                label=tr("Enable accelerator"),
                                value=True if _has_gpu else False,
                            )
                            stt_device_choice = gr.Dropdown(
                                choices=_device_choices,
                                value=_default_device,
                                label=tr("Compute Device"),
                                interactive=True,
                            )
                        stt_channel_warning = gr.Markdown("", visible=False)
                        stt_start_btn = gr.Button(
                            tr("Start Transcription"), variant="primary", size="lg"
                        )

                    with gr.Column(scale=2):
                        stt_log_output = gr.Textbox(
                            label=tr("Execution Log"), lines=8, interactive=False
                        )
                        stt_plain_text = gr.Textbox(
                            label=tr("Plain Text Transcript"),
                            lines=10,
                            interactive=True,
                            **_copy_kw,
                        )
                        stt_sub_text = gr.Textbox(
                            label=tr("Subtitles Output (SRT / VTT / ASS)"),
                            lines=10,
                            interactive=True,
                            **_copy_kw,
                        )
                        stt_result_files = gr.File(
                            label=tr("Output Files (Click to Download)"),
                            interactive=False,
                        )

                def _stt_validate_recogn(choice, prev):
                    idx = _recogn_index_from_display(choice)
                    _rs = recognition.is_input_api(recogn_type=idx, return_str=True)
                    if _rs is not True:
                        msg = tr("Channel '{}' is currently unavailable and has been rolled back").format(choice)
                        gr.Warning(msg)
                        return prev, prev, gr.Markdown(f"⚠️ {msg}", visible=True), gr.update()
                    if idx in recognition.ALLOW_CHANGE_MODEL:
                        models = recognition.get_model_by_type(idx)
                        disabled = False
                    else:
                        models = FASTER_MODEL_NAMES
                        disabled = True
                    if models:
                        return (
                            choice,
                            choice,
                            gr.Markdown("", visible=False),
                            gr.update(choices=models, value=models[0], interactive=not disabled),
                        )
                    return choice, choice, gr.Markdown("", visible=False), gr.update(interactive=False)

                stt_recogn_choice.change(
                    fn=_stt_validate_recogn,
                    inputs=[stt_recogn_choice, stt_prev_recogn],
                    outputs=[stt_recogn_choice, stt_prev_recogn, stt_channel_warning, stt_model_choice],
                )

                _STT_BTN_RUNNING = gr.update(value=tr("Transcribing..."), interactive=False)
                _STT_BTN_IDLE = gr.update(value=tr("Start Transcription"), interactive=True)

                def run_stt_transcription(
                    file_path,
                    mic_path,
                    recogn_display,
                    model_name,
                    lang_display,
                    out_format,
                    remove_noise_val,
                    fix_punc_name,
                    enable_diariz_val,
                    spk_insert_val,
                    speaker_engine_val,
                    nums_diariz_val,
                    cuda_val,
                    device_val,
                ):
                    media_path = file_path or mic_path
                    if not media_path:
                        yield (
                            tr("Please provide an audio/video file, mic recording, or URL first"),
                            "",
                            "",
                            [],
                            _STT_BTN_IDLE,
                        )
                        return

                    if speaker_engine_val:
                        _user_settings["speaker_type"] = str(speaker_engine_val)
                        _save_settings(_user_settings)
                    if device_val:
                        _user_settings["device_name"] = device_val
                        _save_settings(_user_settings)
                        if device_val == "cpu":
                            cuda_val = False
                        elif str(device_val).startswith(("vulkan", "cuda")):
                            cuda_val = True

                    app_cfg.current_status = "ing"
                    yield "", "", "", [], _STT_BTN_RUNNING

                    log_lines = []

                    def log(msg):
                        log_lines.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
                        return "\n".join(log_lines)

                    try:
                        from dataclasses import asdict
                        from videotrans.task.speech2text import SpeechToText
                        from videotrans.task.taskcfg import TaskCfgSTT

                        app_cfg.exit_soft = False
                        app_cfg.exec_mode = "cli"

                        recogn_idx = _recogn_index_from_display(recogn_display)
                        detect_lang = _lang_code_from_display(lang_display) or "auto"
                        fix_punc_val = PUNC_OPTIONS.get(fix_punc_name, 0)
                        out_fmt = (out_format or "srt").strip().lower()
                        # SpeechToText maps nums_diariz=0 -> auto, >0 -> max_speakers = nums_diariz + 1
                        diariz_count = 0 if int(nums_diariz_val) < 2 else (int(nums_diariz_val) - 1)

                        _file_obj = tools.format_video(Path(media_path).absolute().as_posix())
                        _safe_stem = _file_obj["noextname"].replace(" ", "-").replace(".", "-")
                        _target_dir = str((OUTPUT_ROOT / f"stt_{_safe_stem}").resolve())
                        _cache_folder = f"{TEMP_DIR}/{_file_obj['uuid']}"
                        app_cfg.rm_uuid(_file_obj["uuid"])
                        _file_obj["target_dir"] = _target_dir
                        Path(_cache_folder).mkdir(parents=True, exist_ok=True)
                        Path(_target_dir).mkdir(parents=True, exist_ok=True)

                        stt_params = {
                            **asdict(_file_obj),
                            "name": str(Path(media_path).absolute()),
                            "cache_folder": _cache_folder,
                            "target_dir": _target_dir,
                            "is_cuda": bool(cuda_val),
                            "detect_language": detect_lang,
                            "source_language_code": detect_lang,
                            "recogn_type": recogn_idx,
                            "model_name": model_name,
                            "remove_noise": bool(remove_noise_val),
                            "enable_diariz": bool(enable_diariz_val),
                            "nums_diariz": diariz_count,
                            "rephrase": False,
                            "fix_punc": fix_punc_val,
                        }

                        yield (
                            log(f"{tr('Source File: {}', Path(media_path).name)} | GPU={bool(cuda_val)} ({device_val}) | Model={model_name}"),
                            "",
                            "",
                            [],
                            _STT_BTN_RUNNING,
                        )
                        trk = SpeechToText(
                            cfg=TaskCfgSTT(**stt_params),
                            out_format=out_fmt,
                            spk_insert=bool(spk_insert_val),
                        )

                        yield log(tr("STT Stage 1/3: Preparing 16kHz audio...")), "", "", [], _STT_BTN_RUNNING
                        trk.prepare()

                        yield log(tr("STT Stage 2/3: Running speech recognition...")), "", "", [], _STT_BTN_RUNNING
                        trk.recogn()

                        yield log(tr("STT Stage 3/3: Speaker diarization & export...")), "", "", [], _STT_BTN_RUNNING
                        trk.diariz()
                        trk.task_done()

                        plain_lines = [
                            (it.get("text") or "").strip()
                            for it in (trk.source_srt_list or [])
                            if (it.get("text") or "").strip()
                        ]
                        plain_text = "\n".join(plain_lines)

                        out_sub_path = Path(trk.cfg.target_sub)
                        sub_text = (
                            out_sub_path.read_text(encoding="utf-8", errors="ignore")
                            if out_sub_path.is_file()
                            else plain_text
                        )

                        # Always also export a clean .txt transcript alongside srt/vtt/ass
                        out_files = []
                        if out_sub_path.is_file():
                            out_files.append(str(out_sub_path))
                        txt_extra = Path(_target_dir) / f"{_file_obj['noextname']}.txt"
                        if plain_text and str(txt_extra) not in out_files:
                            txt_extra.write_text(plain_text, encoding="utf-8")
                            out_files.append(str(txt_extra))

                        yield (
                            log(f"✓ {tr('Transcription completed!')}\n{tr('Output Directory: {}', _target_dir)}"),
                            plain_text,
                            sub_text,
                            out_files,
                            _STT_BTN_IDLE,
                        )
                    except Exception as e:
                        tb = traceback.format_exc()
                        yield (
                            log(tr("Execution error: {}\n\n{}", str(e), tb)),
                            "",
                            "",
                            [],
                            _STT_BTN_IDLE,
                        )

                stt_start_btn.click(
                    fn=run_stt_transcription,
                    inputs=[
                        stt_file_input,
                        stt_mic_input,
                        stt_recogn_choice,
                        stt_model_choice,
                        stt_lang,
                        stt_out_format,
                        stt_remove_noise,
                        stt_fix_punc,
                        stt_enable_diariz,
                        stt_spk_insert,
                        stt_speaker_engine,
                        stt_nums_diariz,
                        stt_cuda_accel,
                        stt_device_choice,
                    ],
                    outputs=[
                        stt_log_output,
                        stt_plain_text,
                        stt_sub_text,
                        stt_result_files,
                        stt_start_btn,
                    ],
                )

            # === Tab 3: 🎙️ Voice Library (MKtranslate-inspired) ===
            with gr.Tab(tr("Voice Library"), id="voice_library"):
                gr.Markdown(tr("Voice Library Overview"))
                _init_vrows, _init_vnames, _init_vpaths = _scan_voice_library()
                _init_vpick = _init_vnames[0] if _init_vnames else None
                _init_vpreview = _init_vpaths.get(_init_vpick) if _init_vpick else None

                vlib_table = gr.Dataframe(
                    headers=["Voice File", "Lang", "Size (KB)", "Transcript", "Source"],
                    value=_init_vrows,
                    interactive=False,
                    wrap=True,
                )

                with gr.Row():
                    vlib_selector = gr.Dropdown(
                        choices=_init_vnames,
                        value=_init_vpick,
                        label=tr("Select Voice to Preview / Manage"),
                        interactive=True,
                        scale=2,
                    )
                    vlib_audio_preview = gr.Audio(
                        value=_init_vpreview,
                        label=tr("Voice Audio Preview"),
                        interactive=False,
                        scale=3,
                    )

                with gr.Row():
                    vlib_use_btn = gr.Button(tr("Use Voice in Dubbing Tab"), variant="primary", size="sm")
                    vlib_refresh_btn = gr.Button(tr("Refresh Voice Library"), variant="secondary", size="sm")
                    vlib_delete_btn = gr.Button(tr("Delete Selected Voice"), variant="stop", size="sm")
                vlib_status = gr.Markdown("", visible=False)

                with gr.Accordion(tr("Add New Voice to Library"), open=True):
                    with gr.Row():
                        vlib_upload = gr.Audio(
                            label=tr("Audio Sample (.wav / .mp3 / .m4a or Mic)"),
                            type="filepath",
                            sources=["upload", "microphone"],
                        )
                        with gr.Column():
                            vlib_name_in = gr.Textbox(
                                label=tr("Custom Voice Name (optional)"),
                                placeholder="narrator_fr",
                            )
                            vlib_text_in = gr.Textbox(
                                label=tr("Spoken Transcript (optional for OmniVoice / ChatterBox)"),
                                placeholder=tr("Type the exact words spoken in the reference clip..."),
                                lines=3,
                            )
                    vlib_save_btn = gr.Button(tr("Save Voice to Library"), variant="primary")

                def _vlib_preview_change(selected_name):
                    _, _, pmap = _scan_voice_library()
                    return pmap.get(selected_name)

                def _vlib_refresh(keep_name=None):
                    rows, names, pmap = _scan_voice_library()
                    pick = keep_name if keep_name in names else (names[0] if names else None)
                    return (
                        rows,
                        gr.update(choices=names, value=pick),
                        pmap.get(pick) if pick else None,
                    )

                def _vlib_add(audio_path, custom_name, transcript):
                    saved_name, msg = _save_voice_to_library(audio_path, custom_name, transcript)
                    rows, sel_upd, prev = _vlib_refresh(keep_name=saved_name)
                    return rows, sel_upd, prev, gr.Markdown(msg, visible=True)

                def _vlib_del(selected_name):
                    msg = _delete_voice_from_library(selected_name)
                    rows, sel_upd, prev = _vlib_refresh()
                    return rows, sel_upd, prev, gr.Markdown(msg, visible=True)

                def _vlib_use_in_dubbing(selected_name, cur_tts_display, cur_target_display):
                    if not selected_name:
                        return (
                            cur_tts_display,
                            cur_tts_display,
                            gr.update(),
                            None,
                            gr.update(),
                            gr.Markdown("", visible=False),
                        )
                    cur_idx = _tts_index_from_display(cur_tts_display)
                    chosen_tts = cur_tts_display
                    if cur_idx not in _CROSS_LINGUAL_TTS_IDS:
                        chosen_tts = _tts_name_by_id(tts.OMNIVOICE_TTS)
                    new_idx = _tts_index_from_display(chosen_tts)
                    lang_code = _lang_code_from_display(cur_target_display)
                    roles = role_menu(new_idx, langcode=lang_code) or ["No"]
                    if selected_name not in roles:
                        roles = roles + [selected_name]
                    return (
                        chosen_tts,
                        chosen_tts,
                        gr.update(choices=roles, value=selected_name),
                        _instant_role_preview(selected_name),
                        _cross_lingual_hint_md(new_idx),
                        gr.Markdown(f"✅ {tr('Voice selected for dubbing: {}', selected_name)} ({chosen_tts})", visible=True),
                    )

                vlib_selector.change(
                    fn=_vlib_preview_change,
                    inputs=[vlib_selector],
                    outputs=[vlib_audio_preview],
                )
                vlib_refresh_btn.click(
                    fn=lambda: _vlib_refresh(),
                    inputs=[],
                    outputs=[vlib_table, vlib_selector, vlib_audio_preview],
                )
                vlib_save_btn.click(
                    fn=_vlib_add,
                    inputs=[vlib_upload, vlib_name_in, vlib_text_in],
                    outputs=[vlib_table, vlib_selector, vlib_audio_preview, vlib_status],
                )
                vlib_delete_btn.click(
                    fn=_vlib_del,
                    inputs=[vlib_selector],
                    outputs=[vlib_table, vlib_selector, vlib_audio_preview, vlib_status],
                )
                vlib_use_btn.click(
                    fn=_vlib_use_in_dubbing,
                    inputs=[vlib_selector, tts_choice, target_lang],
                    outputs=[
                        tts_choice,
                        prev_tts,
                        voice_role,
                        voice_preview_audio,
                        cross_lingual_hint,
                        vlib_status,
                    ],
                )

            # === Tab 3: 渠道设置 ===
            with gr.Tab(tr("Channel Settings"), id="settings"):
                build_channel_settings()

            # === Tab 4: 高级选项 ===
            with gr.Tab(tr("Advanced Options"), id="advanced"):
                build_advanced_settings()

    return app


if __name__ == "__main__":
    try:
        import argparse
        import gradio as gr

        parser = argparse.ArgumentParser(description="VoxDub Studio WebUI")
        parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address")
        parser.add_argument("--port", type=int, default=7860, help="Port number")
        parser.add_argument(
            "--share", action="store_true", help="Create a public Gradio share link"
        )
        parser.add_argument(
            "--no-share", action="store_true", help="Disable public Gradio share link (use with Cloudflare tunnel)"
        )
        parser.add_argument(
            "--colab", action="store_true", help="Enable Google Colab mode (auto share, headless, Drive output)"
        )
        parser.add_argument(
            "--no-browser", action="store_true", help="Do not auto-open a local browser window"
        )
        parser.add_argument(
            "--lang", type=str, default="", help="UI language: en, fr, or zh"
        )
        parser.add_argument(
            "--output-dir", type=str, default="", help="Custom output directory (e.g. Google Drive path)"
        )
        parser.add_argument(
            "--auth", type=str, default="", help="Optional login credentials in user:password format"
        )
        args = parser.parse_args()

        if args.colab:
            os.environ["VOXDUB_COLAB"] = "1"
        if args.output_dir:
            OUTPUT_ROOT = Path(args.output_dir).expanduser()
            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

        in_colab = args.colab or _is_colab_env()
        share_enabled = (args.share or in_colab) and not args.no_share
        open_browser = not (args.no_browser or in_colab or not os.environ.get("DISPLAY") and sys.platform != "win32" and sys.platform != "darwin")

        auth_tuple = None
        if args.auth and ":" in args.auth:
            u, p = args.auth.split(":", 1)
            auth_tuple = (u.strip(), p.strip())

        print("Checking hardware availability...", flush=True)
        check_hardware_availability()

        theme_obj = gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="violet",
            neutral_hue="slate",
        )
        launch_sig = inspect.signature(gr.Blocks.launch).parameters
        launch_has_theme = "theme" in launch_sig

        app = build_ui(
            theme=None if launch_has_theme else theme_obj,
            css=None if launch_has_theme else VOXDUB_CSS,
        )

        allowed_paths = list({
            str(Path(ROOT_DIR).resolve()),
            str(Path(TEMP_DIR).resolve()),
            str(OUTPUT_ROOT.resolve()),
        })
        launch_kwargs = {
            "server_name": args.host,
            "server_port": args.port,
            "share": share_enabled,
            "inbrowser": open_browser,
            "allowed_paths": allowed_paths,
        }
        if auth_tuple:
            launch_kwargs["auth"] = auth_tuple
        if launch_has_theme:
            launch_kwargs["theme"] = theme_obj
            launch_kwargs["css"] = VOXDUB_CSS

        if in_colab:
            print(
                f"Launching VoxDub Studio (Colab mode, port={args.port}, share={share_enabled}, output={OUTPUT_ROOT})",
                flush=True,
            )
            print("Waiting for public tunnel URL (do NOT open 0.0.0.0)...", flush=True)
        else:
            print(
                f"Launching VoxDub Studio on http://{args.host}:{args.port} (share={share_enabled}, output={OUTPUT_ROOT})",
                flush=True,
            )
        app.launch(**launch_kwargs)
    except Exception as e:
        traceback.print_exc()
        print(tr("\nLaunch failed: {}", e))
    finally:
        from videotrans.task.clean_life import safe_quit
        safe_quit()