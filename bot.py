import os

# On CPU-only runners (e.g. GitHub Actions hosted runners, typically 2-4
# vCPUs), onnxruntime/OpenBLAS/MKL/torch each default to spawning as many
# threads as there are visible cores. When several of these libraries are
# active at once, this causes severe thread oversubscription/contention that
# can make a single call appear to hang indefinitely, even though nothing is
# actually deadlocked. Capping thread counts up front (the Comic-Translate
# subprocess inherits this environment) avoids that failure mode. Override
# via env if a given deployment has more cores to spare.
for _thread_env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TORCH_NUM_THREADS",
):
    os.environ.setdefault(_thread_env_var, os.environ.get("BOT_CPU_THREADS", "2"))

import re
import sys
import json
import secrets
import shutil
import zipfile
import asyncio
import subprocess
from pathlib import Path

# Tall manhwa/webtoon strips routinely exceed
# PIL's default DecompressionBombWarning/Error threshold (~89 megapixels).
# This is expected for this bot's use case, not an actual decompression-bomb
# attack, so raise the ceiling instead of letting PIL warn/crash on
# legitimate large pages. Setting it here (before any PIL.Image import)
# ensures every `from PIL import Image` elsewhere in this file inherits it,
# since PIL.Image.MAX_IMAGE_PIXELS is a module-level attribute.
from PIL import Image as _PILImage
_PILImage.MAX_IMAGE_PIXELS = None  # disable the pixel-count safety limit entirely

from pyrogram import Client, filters
from pyrogram.types import InlineKeyboardMarkup, InlineKeyboardButton, Message, CallbackQuery

# ================= Configuration & Secrets =================
API_ID = int(os.environ.get("API_ID", 0))
API_HASH = os.environ.get("API_HASH", "")
BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
AUTH_USERS_STR = os.environ.get("AUTHORIZED_USERS", "")

if not API_ID or not API_HASH or not BOT_TOKEN:
    print("❌ Error: API_ID, API_HASH, or BOT_TOKEN missing from repository secrets!")
    sys.exit(1)

AUTHORIZED_USERS = [int(u.strip()) for u in AUTH_USERS_STR.split(",") if u.strip().isdigit()]

app = Client("YomiTranslatorBot", bot_token=BOT_TOKEN, api_id=API_ID, api_hash=API_HASH)

# ================= Persistent Storage Paths =================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "bot_data"
FONTS_DIR = DATA_DIR / "fonts"
PROMPTS_DIR = DATA_DIR / "prompts"
USERS_FILE = DATA_DIR / "user_settings.json"

for d in [DATA_DIR, FONTS_DIR, PROMPTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ================= Language Catalogs =================
SOURCE_LANGS = [
    ("Auto Detect", "auto"), ("Japanese", "ja"), ("Korean", "ko"),
    ("English", "en"), ("Chinese", "zh"),
]

TARGET_LANGS = [
    ("English", "English"), ("Hindi (Roman)", "Roman Hindi"), ("Urdu (Roman)", "Roman Urdu"),
    ("Urdu", "Urdu"), ("Hindi", "Hindi"), ("French", "French"), ("Spanish", "Spanish"),
]

# Manual mode = no API at all: bot sends the OCR text as a JSON file, the user translates it in any
# chat model and sends the translated JSON back (see "Manual (JSON) mode" section further down).
MANUAL_PROVIDER = "Manual (JSON)"
# API providers Comic-Translate can talk to (must match CT_PROVIDERS below) + the manual mode
PROVIDERS = [MANUAL_PROVIDER, "Google", "OpenAI", "Anthropic", "SpaceXAI", "DeepSeek", "Z.ai", "Moonshot AI",
             "QwenCloud", "OpenCode", "OpenRouter", "OpenAI-Compatible"]

def is_manual(cfg):
    return cfg.get("provider") == MANUAL_PROVIDER

# Manual Mode Settings (menu shows only while the provider is "Manual (JSON)")
#   per_chapter = every uploaded file (chapter) gets its own JSON, you send each translated JSON back
#   all_in_one  = ALL uploaded chapters go into ONE JSON, you translate it once and send ONE JSON back
MANUAL_BATCH_MODES = [
    ("📄 Single Chapter File (1 JSON per file)", "per_chapter"),
    ("📚 Batch: All Chapters in 1 JSON", "all_in_one"),
]
MANUAL_BATCH_DEFAULT = "per_chapter"
# These Comic-Translate settings only talk to an LLM API, so they do nothing in Manual mode (hidden there)
API_ONLY_FIELDS = {"ct_send_image", "ct_context_pages", "ct_temperature", "ct_retries"}

def manual_batch_mode(cfg):
    v = cfg.get("manual_batch_mode")
    return v if v in dict((c, l) for l, c in MANUAL_BATCH_MODES) else MANUAL_BATCH_DEFAULT
# Old provider names saved in user_settings.json -> new names (auto-migrated in get_user_config)
PROVIDER_RENAMES = {"Gemini": "Google", "xAI": "SpaceXAI"}
OUTPUT_FORMATS = [
    ("ZIP Package", "zip"), ("CBZ Archive", "cbz"),
    ("PDF Document", "pdf"), ("Raw Images", "img"),
]

UPLOAD_MODES = [
    ("🖼 Raw Images", "raw"), ("📦 ZIP / CBZ", "archive"), ("📄 PDF", "pdf"),
]

CONTENT_TYPES = [
    ("🍥 Manhwa (long strip)", "manhwa"), ("📖 Manga (page-by-page)", "manga"),
    ("💬 Comic (Western)", "comic"), ("📝 Novel (text only)", "novel"),
]

DEFAULT_SYSTEM_PROMPT_NAME = "Default Localization Engine"
DEFAULT_SYSTEM_PROMPT_TEXT = (
    "You are a professional multi-language manga and comic localization engine.\n"
    "Adapt the source script lines into high-fidelity, smooth, natural spoken {target_lang} dialogue.\n\n"
    "Operational Constraints:\n"
    "1. Contextual Structural Alignment: Localize structural layout flows organically rather than a rigid word-for-word interpretation.\n"
    "2. Preservation Matrix: Retain relational honorifics, names, and titles native to the source if they add contextual narrative immersion.\n"
    "3. Balanced Pacing: Limit overly aggressive, archaic, or excessively modern slang unless explicitly demanded by scene gravity.\n"
    "4. Volumetric Bounds: Match output textual block size to original bubble sizing to avoid clipping/layout overlap.\n\n"
    "Produce strictly the final targeted localization stream mapping blocks directly."
)
DEFAULT_USER_PROMPT_NAME = "Standard Workflow"
DEFAULT_USER_PROMPT_TEXT = "Standard clean workflow processing baseline."

# ================= Persistent JSON State =================
_state_lock = asyncio.Lock()

def _load_all_settings():
    if USERS_FILE.exists():
        try:
            return json.loads(USERS_FILE.read_text())
        except Exception:
            return {}
    return {}

def _save_all_settings(data):
    USERS_FILE.write_text(json.dumps(data, indent=2))

user_settings = _load_all_settings()
pending_files = {}
active_jobs = {}
awaiting_reply = {}
manual_jobs = {}      # user_id -> manual-mode job waiting for the user's translated JSON(s)

def default_config():
    return {
        "source_lang": "auto",
        "source_lang_label": "Auto Detect",
        "target_lang": "Roman Hindi",
        "target_lang_label": "Hindi (Roman)",
        "font_name": None,           
        "provider": "OpenAI-Compatible",
        "api_url": "https://api.highwayapi.ai/openai",
        "api_key": "",
        "model_name": "gemini-3.1-flash-lite",
        "output_format": "zip",
        "content_type": "manhwa",
        "content_type_label": "🍥 Manhwa (long strip)",

        # Manual (JSON) mode settings
        "manual_batch_mode": MANUAL_BATCH_DEFAULT,

        # Prompts
        "system_prompt_name": DEFAULT_SYSTEM_PROMPT_NAME,
        "system_prompt_text": DEFAULT_SYSTEM_PROMPT_TEXT,
        "user_prompt_name": DEFAULT_USER_PROMPT_NAME,
        "user_prompt_text": DEFAULT_USER_PROMPT_TEXT,

        # ---- Comic-Translate (CPU) settings ----
        "ct_inpainter": None, "ct_osb_blur": None, "ct_hd_strategy": None, "ct_resize_limit": None,
        "ct_context_pages": None, "ct_send_image": None, "ct_temperature": None, "ct_retries": None,
        "ct_split_strips": None, "ct_chunk_ratio": None, "ct_upper_case": None,
        "ct_max_font_size": None, "ct_min_font_size": None, "ct_line_spacing": None,
        "ct_font_color": None, "ct_outline_width": None, "ct_use_bubble_area": None,
    }

def get_user_config(user_id):
    uid = str(user_id)
    if uid not in user_settings:
        user_settings[uid] = default_config()
        _save_all_settings(user_settings)
    else:
        defaults = default_config()
        cfg = user_settings[uid]
        changed = False
        if cfg.get("provider") in PROVIDER_RENAMES:
            cfg["provider"] = PROVIDER_RENAMES[cfg["provider"]]
            changed = True
        if cfg.get("provider") not in PROVIDERS:
            cfg["provider"] = defaults["provider"]
            changed = True
        missing = {k: v for k, v in defaults.items() if k not in cfg}
        if missing:
            cfg.update(missing)
            changed = True
        # drop leftover keys from the removed MangaTranslator engine
        stale = [k for k in cfg if k not in defaults]
        for k in stale:
            cfg.pop(k, None)
            changed = True
        if changed:
            _save_all_settings(user_settings)
    return user_settings[uid]

async def save_user_config(user_id):
    async with _state_lock:
        _save_all_settings(user_settings)

# ================= Prompt Library Helpers =================
def _prompt_lib_file(kind):
    return PROMPTS_DIR / f"{kind}_prompts.json"

def load_prompt_library(kind):
    f = _prompt_lib_file(kind)
    if f.exists():
        try: return json.loads(f.read_text())
        except Exception: pass
    default_name = DEFAULT_SYSTEM_PROMPT_NAME if kind == "system" else DEFAULT_USER_PROMPT_NAME
    default_text = DEFAULT_SYSTEM_PROMPT_TEXT if kind == "system" else DEFAULT_USER_PROMPT_TEXT
    lib = {default_name: default_text}
    f.write_text(json.dumps(lib, indent=2))
    return lib

def save_prompt_library(kind, lib):
    _prompt_lib_file(kind).write_text(json.dumps(lib, indent=2))
    git_commit_data(f"Update {kind} prompt library")

def add_prompt(kind, name, text):
    lib = load_prompt_library(kind)
    lib[name] = text
    save_prompt_library(kind, lib)

def delete_prompt(kind, name):
    lib = load_prompt_library(kind)
    if name in lib and len(lib) > 1:
        lib.pop(name)
        save_prompt_library(kind, lib)
        return True
    return False

# ================= Font Library Helpers =================
def list_fonts():
    return sorted([f.name for f in FONTS_DIR.glob("*") if f.suffix.lower() in (".ttf", ".otf")])

def delete_font(name):
    f = FONTS_DIR / name
    if f.exists():
        f.unlink()
        git_commit_data(f"Remove font {name}")
        return True
    return False

def git_commit_data(message):
    try:
        subprocess.run(["git", "add", str(DATA_DIR)], cwd=str(BASE_DIR), check=False, capture_output=True)
        result = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(BASE_DIR), capture_output=True)
        if result.returncode == 0: return
        subprocess.run(["git", "-c", "user.email=bot@yomisubs.local", "-c", "user.name=YomiSubsBot", "commit", "-m", message], cwd=str(BASE_DIR), check=False, capture_output=True)
        subprocess.run(["git", "push"], cwd=str(BASE_DIR), check=False, capture_output=True)
    except Exception as e:
        print(f"⚠️ Git persistence skipped: {e}")

PROMPT_NAME_MAX_LEN = 32  

# ================= Safe Telegram UI Helpers =================
async def safe_edit(message, text, reply_markup=None):
    try:
        await message.edit_text(text, reply_markup=reply_markup)
    except Exception as e:
        err = str(e).lower()
        if "not modified" in err:
            return  
        try:
            await message.edit_text(text + " ", reply_markup=reply_markup)
        except Exception as e2:
            print(f"⚠️ safe_edit failed: {e2}")

async def safe_answer(query, text=None, show_alert=False):
    try:
        if text: await query.answer(text, show_alert=show_alert)
        else: await query.answer()
    except Exception as e:
        print(f"⚠️ safe_answer failed: {e}")

# ================= Auth Gate Filter =================
async def auth_check(_, __, message):
    return message.from_user.id in AUTHORIZED_USERS
auth_filter = filters.create(auth_check)

async def auth_check_cb(_, __, query):
    return query.from_user.id in AUTHORIZED_USERS
auth_filter_cb = filters.create(auth_check_cb)

# ================= Keyboard Builders =================
def kb_main_menu(cfg=None):
    rows = [
        [InlineKeyboardButton("📚 Content Type", callback_data="menu_content_type")],
        [InlineKeyboardButton("🌐 Language Settings", callback_data="menu_lang")],
        [InlineKeyboardButton("🔡 Font Track", callback_data="menu_font")],
        [InlineKeyboardButton("🅲 Comic-Translate Settings", callback_data="xf_group_ct")],
        [InlineKeyboardButton("⚙️ Provider & API", callback_data="menu_api")],
    ]
    if cfg is not None and is_manual(cfg):      # new menu appears only when the provider is Manual
        rows.append([InlineKeyboardButton("✍️ Manual Mode Settings", callback_data="menu_manual")])
    rows += [
        [InlineKeyboardButton("📝 Prompt Library", callback_data="menu_prompt")],
        [InlineKeyboardButton("📦 Output Format", callback_data="menu_output")],
        [InlineKeyboardButton("💾 Backup (Import/Export JSON)", callback_data="menu_backup")],
    ]
    return InlineKeyboardMarkup(rows)

def kb_content_type_select(cfg):
    rows = []
    for label, code in CONTENT_TYPES:
        mark = "✅ " if cfg.get("content_type") == code else ""
        rows.append([InlineKeyboardButton(f"{mark}{label}", callback_data=f"ctypeset_{code}")])
    rows.append([InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")])
    return InlineKeyboardMarkup(rows)

def kb_lang_root(cfg):
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(f"Source: {cfg['source_lang_label']}", callback_data="lang_src_open")],
        [InlineKeyboardButton(f"Target: {cfg['target_lang_label']}", callback_data="lang_tgt_open")],
        [InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")],
    ])

def kb_source_select(cfg):
    rows = []
    for label, code in SOURCE_LANGS:
        mark = "✅ " if cfg["source_lang"] == code else ""
        rows.append([InlineKeyboardButton(f"{mark}{label}", callback_data=f"srcset_{code}")])
    rows.append([InlineKeyboardButton("🔙 Back", callback_data="menu_lang")])
    return InlineKeyboardMarkup(rows)

def kb_target_select(cfg):
    rows = []
    for label, value in TARGET_LANGS:
        mark = "✅ " if cfg["target_lang"] == value else ""
        rows.append([InlineKeyboardButton(f"{mark}{label}", callback_data=f"tgtset_{value}")])
    custom_mark = "✅ " if cfg["target_lang_label"] == "Custom" else ""
    rows.append([InlineKeyboardButton(f"{custom_mark}Custom", callback_data="tgtset_custom")])
    rows.append([InlineKeyboardButton("🔙 Back", callback_data="menu_lang")])
    return InlineKeyboardMarkup(rows)

def kb_font_menu(cfg):
    rows = []
    for name in list_fonts():
        mark = "✅ " if cfg.get("font_name") == name else ""
        rows.append([
            InlineKeyboardButton(f"{mark}{name}", callback_data=f"fontsel_{name}"),
            InlineKeyboardButton("🗑", callback_data=f"fontdel_{name}"),
        ])
    rows.append([InlineKeyboardButton("➕ Add Font", callback_data="font_add")])
    rows.append([InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")])
    return InlineKeyboardMarkup(rows)

# ================= Extended Settings Registry (Comic-Translate) =================
# Every field feeds ct_cli.py through build_comic_command(). Menus are generated from this table.
FIELD_REGISTRY = {
    'ct_inpainter': {'group': 'ct', 'label': '🧹 Cleaner (Inpainter)', 'vtype': 'val', 'argtype': 'str', 'default': 'LaMa', 'choices': ['LaMa', 'AOT', 'MI-GAN'], 'hint': None},
    'ct_osb_blur': {'group': 'ct', 'label': '🌫 OSB Transparent Blur', 'vtype': 'val', 'argtype': 'str', 'default': 'off', 'choices': ['off', 'light', 'medium', 'strong'], 'hint': None},
    'ct_hd_strategy': {'group': 'ct', 'label': '🖼 HD Strategy', 'vtype': 'val', 'argtype': 'str', 'default': 'Resize', 'choices': ['Resize', 'Crop', 'Original'], 'hint': None},
    'ct_resize_limit': {'group': 'ct', 'label': '📐 Resize Limit (px)', 'vtype': 'val', 'argtype': 'int', 'default': 1024, 'choices': None, 'hint': '512-4096 (lower = faster on CPU)'},
    'ct_split_strips': {'group': 'ct', 'label': '✂️ Split Tall Strips', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'ct_chunk_ratio': {'group': 'ct', 'label': '📏 Strip Chunk Height (x width)', 'vtype': 'val', 'argtype': 'float', 'default': 2.0, 'choices': None, 'hint': '1.2-3.0'},
    'ct_send_image': {'group': 'ct', 'label': '👁 Send Page Image To LLM', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'ct_context_pages': {'group': 'ct', 'label': '🧠 Context Pages', 'vtype': 'val', 'argtype': 'int', 'default': 2, 'choices': None, 'hint': '0-6'},
    'ct_temperature': {'group': 'ct', 'label': '🌡 Temperature', 'vtype': 'val', 'argtype': 'float', 'default': 0.4, 'choices': None, 'hint': '0.0-1.5'},
    'ct_retries': {'group': 'ct', 'label': '🔁 Retries Per Page', 'vtype': 'val', 'argtype': 'int', 'default': 3, 'choices': None, 'hint': '1-6'},
    'ct_max_font_size': {'group': 'ct', 'label': '🔠 Max Font Size (px)', 'vtype': 'val', 'argtype': 'int', 'default': 40, 'choices': None, 'hint': '12-120'},
    'ct_min_font_size': {'group': 'ct', 'label': '🔡 Min Font Size (px)', 'vtype': 'val', 'argtype': 'int', 'default': 11, 'choices': None, 'hint': '6-40'},
    'ct_line_spacing': {'group': 'ct', 'label': '↕️ Line Spacing', 'vtype': 'val', 'argtype': 'float', 'default': 1.15, 'choices': None, 'hint': '0.8-2.0'},
    'ct_upper_case': {'group': 'ct', 'label': '🔤 UPPERCASE Text', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'ct_font_color': {'group': 'ct', 'label': '🎨 Font Color', 'vtype': 'val', 'argtype': 'str', 'default': '#000000', 'choices': None, 'hint': 'hex like #000000'},
    'ct_outline_width': {'group': 'ct', 'label': '⭕ Outline Width', 'vtype': 'val', 'argtype': 'int', 'default': 2, 'choices': None, 'hint': '0-8'},
    'ct_use_bubble_area': {'group': 'ct', 'label': '🫧 Use Bubble Area For Text', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
}

FIELD_GROUPS = {
    'ct': ['ct_inpainter', 'ct_osb_blur', 'ct_hd_strategy', 'ct_resize_limit', 'ct_split_strips', 'ct_chunk_ratio', 'ct_send_image', 'ct_context_pages', 'ct_temperature', 'ct_retries', 'ct_max_font_size', 'ct_min_font_size', 'ct_line_spacing', 'ct_upper_case', 'ct_font_color', 'ct_outline_width', 'ct_use_bubble_area'],
}

FIELD_GROUP_TITLES = {
    "ct": "🅲 Comic-Translate (CPU) Settings",
}

# ================= Value Validation =================
# Any choice-restricted cfg value that isn't a legal choice (e.g. from a hand-edited or stale
# imported JSON file) gets reset to None (= default) instead of reaching ct_cli.py.
VALID_CHOICES = {k: set(m["choices"]) for k, m in FIELD_REGISTRY.items() if m["choices"]}

def sanitize_cfg_values(cfg):
    """Reset any cfg field to None (default) if it holds an illegal choice.
    Returns [(field, bad_value), ...] that were cleared."""
    cleared = []
    for field, allowed in VALID_CHOICES.items():
        val = cfg.get(field)
        if val is not None and val not in allowed:
            cleared.append((field, val))
            cfg[field] = None
    return cleared

# ================= Generic Extended-Settings UI (data-driven from FIELD_REGISTRY) =================
def _fmt_field_value(key):
    meta = FIELD_REGISTRY[key]
    def _get(cfg):
        v = cfg.get(key)
        if v is None:
            d = meta["default"]
            return f"Original/Default ({d})" if d is not None else "Original/Default"
        return str(v)
    return _get

def group_keys(cfg, group):
    """Fields shown for a group. In Manual mode the API-only ones (image to LLM, context, temperature, retries) are hidden."""
    keys = FIELD_GROUPS[group]
    if is_manual(cfg):
        keys = [k for k in keys if k not in API_ONLY_FIELDS]
    return keys

def group_note(cfg):
    if is_manual(cfg):
        return "\n_(API-only options - image to LLM, context pages, temperature, retries - are hidden in Manual mode.)_"
    return ""

def kb_field_group_menu(cfg, group):
    keys = group_keys(cfg, group)
    rows = []
    for key in keys:
        meta = FIELD_REGISTRY[key]
        val = cfg.get(key)
        if meta["vtype"] in ("bool_true", "bool_invert", "bool_toggle"):
            if val is None:
                shown = "Original/Default"
            else:
                shown = "✅ On" if val else "❌ Off"
        elif meta["choices"]:
            shown = val if val is not None else f"Original/Default ({meta['default']})"
        else:
            shown = val if val is not None else f"Original/Default ({meta['default']})" if meta["default"] is not None else "Original/Default"
        rows.append([InlineKeyboardButton(f"{meta['label']}: {shown}", callback_data=f"xf_open_{group}_{key}")])
    rows.append([InlineKeyboardButton("♻️ Reset Group to Original/Default", callback_data=f"xf_reset_{group}")])
    rows.append([InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")])
    return InlineKeyboardMarkup(rows)

def kb_field_bool_select(cfg, key):
    meta = FIELD_REGISTRY[key]
    val = cfg.get(key)
    def mark(v): return "✅ " if val == v else ""
    rows = [
        [InlineKeyboardButton(f"{mark(True)}On", callback_data=f"xfboolset_{key}_on")],
        [InlineKeyboardButton(f"{mark(False)}Off", callback_data=f"xfboolset_{key}_off")],
        [InlineKeyboardButton(f"{'✅ ' if val is None else ''}Original/Default", callback_data=f"xfboolset_{key}_default")],
        [InlineKeyboardButton("🔙 Back", callback_data=f"xf_group_{meta['group']}")],
    ]
    return InlineKeyboardMarkup(rows)

def kb_field_choice_select(cfg, key):
    meta = FIELD_REGISTRY[key]
    current = cfg.get(key)
    rows = []
    for opt in meta["choices"]:
        mark = "✅ " if current == opt else ""
        rows.append([InlineKeyboardButton(f"{mark}{opt}", callback_data=f"xfchoiceset_{key}::{opt}")])
    default_disp = meta["default"] if meta["default"] is not None else "engine default"
    rows.append([InlineKeyboardButton(f"{'✅ ' if current is None else ''}Original/Default ({default_disp})", callback_data=f"xfchoiceset_{key}::__default__")])
    rows.append([InlineKeyboardButton("🔙 Back", callback_data=f"xf_group_{meta['group']}")])
    return InlineKeyboardMarkup(rows)

async def open_field_editor(query, cfg, group, key):
    meta = FIELD_REGISTRY[key]
    if meta["vtype"] in ("bool_true", "bool_invert", "bool_toggle"):
        await safe_edit(query.message, f"{meta['label']}:", reply_markup=kb_field_bool_select(cfg, key))
        return True
    if meta["choices"]:
        await safe_edit(query.message, f"{meta['label']}:", reply_markup=kb_field_choice_select(cfg, key))
        return True
    return False  # numeric/text field -> caller sets awaiting_reply and prompts

def api_menu_text(cfg):
    if is_manual(cfg):
        return ("⚙️ **Provider & API Configuration**\n\n"
                "✍️ **Manual (JSON) mode** - no API, URL, key or model needed.\n"
                "The bot OCRs your pages and sends you a JSON file. Translate it in any chat model, "
                "send the translated JSON back, and the bot cleans + renders the pages.\n\n"
                "Batch mode and other manual options: **✍️ Manual Mode Settings**.")
    return "⚙️ **Provider & API Configuration**"

def kb_api_menu(cfg):
    if is_manual(cfg):
        return InlineKeyboardMarkup([
            [InlineKeyboardButton(f"Provider: {cfg['provider']}", callback_data="api_provider_open")],
            [InlineKeyboardButton("✍️ Manual Mode Settings", callback_data="menu_manual")],
            [InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")],
        ])
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(f"Provider: {cfg['provider']}", callback_data="api_provider_open")],
        [InlineKeyboardButton(f"Base URL: {cfg['api_url'] or 'not set'}", callback_data="api_field_api_url")],
        [InlineKeyboardButton("API Key: " + ("••••••" if cfg['api_key'] else "not set"), callback_data="api_field_api_key")],
        [InlineKeyboardButton(f"Model ID: {cfg['model_name'] or 'not set'}", callback_data="api_field_model_name")],
        [InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")],
    ])

def manual_menu_text(cfg):
    cur = next((l for l, c in MANUAL_BATCH_MODES if c == manual_batch_mode(cfg)), "")
    return ("✍️ **Manual Mode Settings**\n\n"
            "**Batch mode** - how the JSON is handled when you upload 2+ chapter files:\n\n"
            "📄 **Single Chapter File** - every uploaded file gets its own JSON. You translate each one and send each back.\n\n"
            "📚 **All Chapters in 1 JSON** - all uploaded chapters go into ONE JSON. You translate it once and send ONE JSON back; "
            "the bot then renders every chapter and sends them one by one.\n\n"
            f"Current: `{cur}`")

def kb_manual_menu(cfg):
    rows = []
    for label, code in MANUAL_BATCH_MODES:
        mark = "✅ " if manual_batch_mode(cfg) == code else ""
        rows.append([InlineKeyboardButton(f"{mark}{label}", callback_data=f"mbatchset_{code}")])
    rows.append([InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")])
    return InlineKeyboardMarkup(rows)

def kb_provider_select(cfg):
    rows = []
    for p in PROVIDERS:
        mark = "✅ " if cfg["provider"] == p else ""
        rows.append([InlineKeyboardButton(f"{mark}{p}", callback_data=f"provset_{p}")])
    rows.append([InlineKeyboardButton("🔙 Back", callback_data="menu_api")])
    return InlineKeyboardMarkup(rows)

def kb_prompt_root():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("🖥 System Prompt", callback_data="prompt_open_system")],
        [InlineKeyboardButton("👤 User Prompt", callback_data="prompt_open_user")],
        [InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")],
    ])

def kb_prompt_list(kind, cfg):
    lib = load_prompt_library(kind)
    selected_name = cfg["system_prompt_name"] if kind == "system" else cfg["user_prompt_name"]
    rows = []
    for name in lib.keys():
        mark = "✅ " if name == selected_name else ""
        row = [InlineKeyboardButton(f"{mark}{name}", callback_data=f"promptsel_{kind}_{name}")]
        if len(lib) > 1:
            row.append(InlineKeyboardButton("🗑", callback_data=f"promptdel_{kind}_{name}"))
        rows.append(row)
    rows.append([InlineKeyboardButton("➕ Add New", callback_data=f"prompt_add_{kind}")])
    rows.append([InlineKeyboardButton("✏️ Edit Selected", callback_data=f"prompt_edit_{kind}")])
    rows.append([InlineKeyboardButton("🔙 Back", callback_data="menu_prompt")])
    return InlineKeyboardMarkup(rows)

def kb_output_menu(cfg):
    rows = []
    for label, code in OUTPUT_FORMATS:
        mark = "✅ " if cfg["output_format"] == code else ""
        rows.append([InlineKeyboardButton(f"{mark}{label}", callback_data=f"outset_{code}")])
    rows.append([InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")])
    return InlineKeyboardMarkup(rows)

def kb_backup_menu():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("📤 Export Settings (JSON)", callback_data="backup_export")],
        [InlineKeyboardButton("📥 Import Settings (JSON)", callback_data="backup_import")],
        [InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")],
    ])

def kb_upload_mode():
    rows = [[InlineKeyboardButton(label, callback_data=f"uploadmode_{code}")] for label, code in UPLOAD_MODES]
    return InlineKeyboardMarkup(rows)

def kb_cancel_only():
    return InlineKeyboardMarkup([[InlineKeyboardButton("🛑 Cancel", callback_data="job_cancel")]])

def kb_resume_options():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("▶️ Continue", callback_data="job_continue")],
        [InlineKeyboardButton("📤 Send Translated Files", callback_data="job_send_partial")],
    ])

# ================= Base Commands =================
@app.on_message(filters.command("start") & auth_filter)
async def start_cmd(client, message: Message):
    await message.reply_text(
        "⚡ **Yomi Subs Core Engine Online** ⚡\n\n"
        "Welcome back, Senpai!\n"
        "👉 Send `/translate` to begin a new job.\n"
        "⚙️ Send `/settings` to configure language, font, Comic-Translate, API, and prompts."
    )

@app.on_message(filters.command("settings") & auth_filter)
async def settings_cmd(client, message: Message):
    cfg = get_user_config(message.from_user.id)
    await message.reply_text("🛠 **Settings**\nChoose a category to configure:", reply_markup=kb_main_menu(cfg))

@app.on_message(filters.command("translate") & auth_filter)
async def translate_cmd(client, message: Message):
    user_id = message.from_user.id
    if user_id in active_jobs:
        await message.reply_text("⚠️ A job is already running. Cancel or complete it first.")
        return
    if user_id in manual_jobs:
        await message.reply_text(
            "⚠️ A **manual job** is still waiting for your translated JSON file(s).\n"
            "Send the translated `.json` here to finish it, or `/cancel` to throw it away.")
        return
    pending_files[user_id] = {"mode": None, "files": [], "collecting": False}
    await message.reply_text(
        "📋 **What are you going to upload?**\nSelect the input type below:",
        reply_markup=kb_upload_mode()
    )

@app.on_message(filters.command("end") & auth_filter)
async def end_cmd(client, message: Message):
    user_id = message.from_user.id
    queue = pending_files.get(user_id)
    if not queue or not queue.get("collecting"):
        await message.reply_text("⚠️ No active upload session. Start with `/translate`.")
        return
    queue["collecting"] = False
    if not queue["files"]:
        await message.reply_text("❌ No files received. Try `/translate` again.")
        pending_files.pop(user_id, None)
        return
    kb = InlineKeyboardMarkup([[InlineKeyboardButton("🚀 Start Translation", callback_data="start_pipeline")]])
    await message.reply_text(
        f"✅ **{len(queue['files'])} file(s) queued.**\nReady to start translation?",
        reply_markup=kb
    )

@app.on_message(filters.command("cancel") & auth_filter)
async def cancel_cmd(client, message: Message):
    user_id = message.from_user.id
    if user_id in active_jobs:
        active_jobs[user_id]["cancel"] = True
        await message.reply_text("🛑 Cancellation requested. Job is stopping...")
    else:
        pending_files.pop(user_id, None)
        awaiting_reply.pop(user_id, None)
        mj = manual_jobs.pop(user_id, None)
        if mj:
            shutil.rmtree(mj["job_root"], ignore_errors=True)
        await message.reply_text("✅ Session cleared." + (" Manual job discarded." if mj else ""))

# ================= Safe Background Task Runner =================
def run_job(coro, status_msg, user_id):
    async def _runner():
        try:
            await coro
        except Exception as e:
            import traceback
            traceback.print_exc()
            try:
                await safe_edit(status_msg, f"❌ **Job crashed unexpectedly:**\n`{type(e).__name__}: {e}`\n\nSend `/cancel` and try `/translate` again.")
            except Exception:
                pass
            active_jobs.pop(user_id, None)
    return asyncio.create_task(_runner())

# ================= Callback Query Router =================
@app.on_callback_query(auth_filter_cb)
async def handle_callbacks(client, query: CallbackQuery):
    data = query.data
    user_id = query.from_user.id
    cfg = get_user_config(user_id)

    await safe_answer(query)

    if data == "main_menu":
        await safe_edit(query.message, "🛠 **Settings**\nChoose a category to configure:", reply_markup=kb_main_menu(cfg))
        return

    if data == "menu_content_type":
        await safe_edit(
            query.message,
            f"📚 **Content Type**\nCurrent: `{cfg.get('content_type_label', 'Manhwa')}`\n\n"
            f"🍥 **Manhwa**: long vertical-scroll strips (the engine splits tall pages itself).\n"
            f"📖 **Manga**: normal single manga pages, right-to-left panels.\n"
            f"💬 **Comic**: Western-style single-page comics.\n"
            f"📝 **Novel**: text-only prose, no bubbles/panels - skips the "
            f"image detection/rendering pipeline entirely.",
            reply_markup=kb_content_type_select(cfg)
        )
        return

    if data.startswith("ctypeset_"):
        code = data.split("_", 1)[1]
        label = next((l for l, c in CONTENT_TYPES if c == code), code)
        cfg["content_type"] = code
        cfg["content_type_label"] = label
        await save_user_config(user_id)
        await safe_answer(query, f"Content type set to {label}")
        await safe_edit(
            query.message,
            f"📚 **Content Type**\nCurrent: `{cfg['content_type_label']}`",
            reply_markup=kb_content_type_select(cfg)
        )
        return

    if data == "menu_lang":
        await safe_edit(query.message, 
            f"🌐 **Language Settings**\nSource: `{cfg['source_lang_label']}`\nTarget: `{cfg['target_lang_label']}`\n\nTap a field to change it:",
            reply_markup=kb_lang_root(cfg)
        )
        return

    if data == "lang_src_open":
        await safe_edit(query.message, "🌐 **Select Source Language:**", reply_markup=kb_source_select(cfg))
        return

    if data == "lang_tgt_open":
        await safe_edit(query.message, "🌐 **Select Target Language:**", reply_markup=kb_target_select(cfg))
        return

    if data.startswith("srcset_"):
        code = data.split("_", 1)[1]
        label = next((l for l, c in SOURCE_LANGS if c == code), code)
        cfg["source_lang"] = code
        cfg["source_lang_label"] = label
        await save_user_config(user_id)
        await safe_answer(query, f"Source set to {label}")
        await safe_edit(query.message, 
            f"🌐 **Language Settings**\nSource: `{cfg['source_lang_label']}`\nTarget: `{cfg['target_lang_label']}`\n\nTap a field to change it:",
            reply_markup=kb_lang_root(cfg)
        )
        return

    if data.startswith("tgtset_"):
        value = data.split("_", 1)[1]
        if value == "custom":
            awaiting_reply[user_id] = {"type": "custom_lang"}
            await safe_edit(query.message, "✍️ **Reply to this message with your target language name.**")
            return
        label = next((l for l, v in TARGET_LANGS if v == value), value)
        cfg["target_lang"] = value
        cfg["target_lang_label"] = label
        await save_user_config(user_id)
        await safe_answer(query, f"Target set to {label}")
        await safe_edit(query.message, 
            f"🌐 **Language Settings**\nSource: `{cfg['source_lang_label']}`\nTarget: `{cfg['target_lang_label']}`\n\nTap a field to change it:",
            reply_markup=kb_lang_root(cfg)
        )
        return

    if data == "menu_font":
        fonts = list_fonts()
        body = "🔡 **Font Track**\n"
        body += f"Selected: `{cfg.get('font_name') or 'none'}`\n\n"
        body += "Library:\n" + ("\n".join(f"• {f}" for f in fonts) if fonts else "_empty_")
        await safe_edit(query.message, body, reply_markup=kb_font_menu(cfg))
        return

    if data == "font_add":
        awaiting_reply[user_id] = {"type": "font_upload"}
        await safe_edit(query.message, "📤 **Upload your font now** (.ttf or .otf).\nSend it as a document reply, or just send the file directly in chat.")
        return

    if data.startswith("fontsel_"):
        name = data.split("_", 1)[1]
        cfg["font_name"] = name
        await save_user_config(user_id)
        await safe_answer(query, f"Font set to {name}")
        await safe_edit(query.message, 
            f"🔡 **Font Track**\nSelected: `{cfg['font_name']}`\n\nLibrary:\n" +
            "\n".join(f"• {f}" for f in list_fonts()),
            reply_markup=kb_font_menu(cfg)
        )
        return

    if data.startswith("fontdel_"):
        name = data.split("_", 1)[1]
        delete_font(name)
        if cfg.get("font_name") == name:
            cfg["font_name"] = None
            await save_user_config(user_id)
        await safe_answer(query, f"Deleted {name}")
        fonts = list_fonts()
        body = "🔡 **Font Track**\n" + f"Selected: `{cfg.get('font_name') or 'none'}`\n\nLibrary:\n" + \
               ("\n".join(f"• {f}" for f in fonts) if fonts else "_empty_")
        await safe_edit(query.message, body, reply_markup=kb_font_menu(cfg))
        return

    if data == "menu_api":
        await safe_edit(query.message, api_menu_text(cfg), reply_markup=kb_api_menu(cfg))
        return

    if data == "api_provider_open":
        await safe_edit(query.message, "⚙️ **Select Provider:**", reply_markup=kb_provider_select(cfg))
        return

    if data.startswith("provset_"):
        provider = data.split("_", 1)[1]
        cfg["provider"] = provider
        await save_user_config(user_id)
        await safe_answer(query, f"Provider set to {provider}")
        await safe_edit(query.message, api_menu_text(cfg), reply_markup=kb_api_menu(cfg))
        return

    if data.startswith("api_field_"):
        field = data.split("api_field_", 1)[1] 
        pretty = {"api_url": "Base URL", "api_key": "API Key", "model_name": "Model ID"}.get(field, field)
        awaiting_reply[user_id] = {"type": "api_field", "extra": {"field": field}}
        await safe_edit(query.message, f"✍️ **Reply to this message with the new {pretty}.**")
        return

    if data == "menu_prompt":
        await safe_edit(query.message, "📝 **Prompt Library**\nSystem prompt = model behaviour. User prompt = your custom focus.", reply_markup=kb_prompt_root())
        return

    if data == "prompt_open_system" or data == "prompt_open_user":
        kind = "system" if data.endswith("system") else "user"
        selected = cfg["system_prompt_name"] if kind == "system" else cfg["user_prompt_name"]
        await safe_edit(query.message, f"📝 **{kind.title()} Prompts**\nSelected: `{selected}`", reply_markup=kb_prompt_list(kind, cfg))
        return

    if data.startswith("promptsel_"):
        _, kind, name = data.split("_", 2)
        lib = load_prompt_library(kind)
        if name in lib:
            if kind == "system":
                cfg["system_prompt_name"] = name
                cfg["system_prompt_text"] = lib[name]
            else:
                cfg["user_prompt_name"] = name
                cfg["user_prompt_text"] = lib[name]
            await save_user_config(user_id)
            await safe_answer(query, f"Selected: {name}")
        await safe_edit(query.message, f"📝 **{kind.title()} Prompts**\nSelected: `{name}`", reply_markup=kb_prompt_list(kind, cfg))
        return

    if data.startswith("promptdel_"):
        _, kind, name = data.split("_", 2)
        ok = delete_prompt(kind, name)
        if ok:
            lib = load_prompt_library(kind)
            fallback_name = next(iter(lib))
            if kind == "system" and cfg["system_prompt_name"] == name:
                cfg["system_prompt_name"] = fallback_name
                cfg["system_prompt_text"] = lib[fallback_name]
                await save_user_config(user_id)
            elif kind == "user" and cfg["user_prompt_name"] == name:
                cfg["user_prompt_name"] = fallback_name
                cfg["user_prompt_text"] = lib[fallback_name]
                await save_user_config(user_id)
            await safe_answer(query, f"Deleted {name}")
        else:
            await safe_answer(query, "Can't delete the last remaining prompt.", show_alert=True)
        await safe_edit(query.message, f"📝 **{kind.title()} Prompts**", reply_markup=kb_prompt_list(kind, cfg))
        return

    if data.startswith("prompt_add_"):
        kind = data.split("prompt_add_", 1)[1]
        awaiting_reply[user_id] = {"type": "prompt_name", "extra": {"kind": kind}}
        await safe_edit(query.message, f"✍️ **Reply to this message with a name for the new {kind} prompt.**")
        return

    if data.startswith("prompt_edit_"):
        kind = data.split("prompt_edit_", 1)[1]
        name = cfg["system_prompt_name"] if kind == "system" else cfg["user_prompt_name"]
        current_text = cfg["system_prompt_text"] if kind == "system" else cfg["user_prompt_text"]
        awaiting_reply[user_id] = {"type": "prompt_body", "extra": {"kind": kind, "name": name, "parts": [], "editing": True}}
        preview = current_text if len(current_text) <= 500 else current_text[:500] + "…"
        await safe_edit(
            query.message,
            f"✏️ **Editing `{name}` ({kind} prompt).**\n\n"
            f"Current text:\n```\n{preview}\n```\n\n"
            f"✍️ **Reply to this message with the new full text.** This will overwrite `{name}` in place.\n"
            f"_If it's too long, split it across multiple messages (each as a reply), then reply `/donedone`._"
        )
        return

    if data == "menu_output":
        await safe_edit(query.message, f"📦 **Output Format**\nCurrent: `{cfg['output_format']}`", reply_markup=kb_output_menu(cfg))
        return

    if data.startswith("outset_"):
        code = data.split("_", 1)[1]
        cfg["output_format"] = code
        await save_user_config(user_id)
        await safe_answer(query, f"Output set to .{code}")
        await safe_edit(query.message, f"📦 **Output Format**\nCurrent: `{cfg['output_format']}`", reply_markup=kb_output_menu(cfg))
        return

    # ---- Extended settings: group menu open ----
    if data.startswith("xf_group_"):
        group = data[len("xf_group_"):]
        title = FIELD_GROUP_TITLES.get(group, group)
        await safe_edit(query.message, f"{title}\nTap a setting to change it.{group_note(cfg)}", reply_markup=kb_field_group_menu(cfg, group))
        return

    # ---- Extended settings: open a specific field editor ----
    if data.startswith("xf_open_"):
        rest = data[len("xf_open_"):]
        group, key = rest.split("_", 1)
        handled = await open_field_editor(query, cfg, group, key)
        if not handled:
            meta = FIELD_REGISTRY[key]
            awaiting_reply[user_id] = {"type": "xf_field", "extra": {"key": key}}
            hint = meta["hint"] or ("a whole number" if meta["argtype"] == "int" else "a decimal number" if meta["argtype"] == "float" else "text")
            await safe_edit(
                query.message,
                f"✍️ **Reply to this message with the new {meta['label']}** ({hint}).\n"
                f"Reply with `default` to reset to Original/Default."
            )
        return

    # ---- Extended settings: bool set ----
    if data.startswith("xfboolset_"):
        rest = data[len("xfboolset_"):]
        key, choice = rest.rsplit("_", 1)
        cfg[key] = None if choice == "default" else (choice == "on")
        await save_user_config(user_id)
        await safe_answer(query, "Updated")
        await safe_edit(query.message, f"{FIELD_REGISTRY[key]['label']}:", reply_markup=kb_field_bool_select(cfg, key))
        return

    # ---- Extended settings: choice set ----
    if data.startswith("xfchoiceset_"):
        rest = data[len("xfchoiceset_"):]
        key, choice = rest.split("::", 1)
        cfg[key] = None if choice == "__default__" else choice
        await save_user_config(user_id)
        await safe_answer(query, "Updated")
        await safe_edit(query.message, f"{FIELD_REGISTRY[key]['label']}:", reply_markup=kb_field_choice_select(cfg, key))
        return

    # ---- Extended settings: reset whole group ----
    if data.startswith("xf_reset_"):
        group = data[len("xf_reset_"):]
        for key in group_keys(cfg, group):      # hidden API-only fields are left untouched in Manual mode
            cfg[key] = None
        await save_user_config(user_id)
        await safe_answer(query, "Group reset to Original/Default")
        title = FIELD_GROUP_TITLES.get(group, group)
        await safe_edit(query.message, f"{title}\nAll settings in this group reset to Original/Default.", reply_markup=kb_field_group_menu(cfg, group))
        return


    # ---- Manual Mode Settings menu ----
    if data == "menu_manual":
        await safe_edit(query.message, manual_menu_text(cfg), reply_markup=kb_manual_menu(cfg))
        return

    if data.startswith("mbatchset_"):
        code = data[len("mbatchset_"):]
        if code not in dict((c, l) for l, c in MANUAL_BATCH_MODES):
            await safe_answer(query, "Unknown batch mode.", show_alert=True)
            return
        cfg["manual_batch_mode"] = code
        await save_user_config(user_id)
        label = next(l for l, c in MANUAL_BATCH_MODES if c == code)
        await safe_answer(query, f"Batch mode: {label}")
        await safe_edit(query.message, manual_menu_text(cfg), reply_markup=kb_manual_menu(cfg))
        return

    # ---- Manual (JSON) mode buttons ----
    if data == "mrenderall":
        mj = manual_jobs.get(user_id)
        if not mj or not mj.get("batch") or all(e["status"] == "done" for e in mj["files"].values()):
            await safe_answer(query, "Nothing to render.", show_alert=True)
            return
        if any(e["status"] == "rendering" for e in mj["files"].values()):
            await safe_answer(query, "Already rendering.", show_alert=True)
            return
        await safe_edit(query.message, "🖌 Starting pass 2 for all files...")
        run_job(manual_render_batch(client, user_id, query.message), query.message, user_id)
        return

    if data == "mmissingall":
        await manual_send_missing_all(client, query, user_id)
        return

    if data.startswith("mrender_"):
        idx = int(data.split("_", 1)[1])
        mj = manual_jobs.get(user_id)
        entry = mj["files"].get(idx) if mj else None
        if not entry or entry["status"] == "done":
            await safe_answer(query, "Nothing to render.", show_alert=True)
            return
        if entry["status"] == "rendering":
            await safe_answer(query, "Already rendering.", show_alert=True)
            return
        await safe_edit(query.message, f"🖌 Starting pass 2 for file {idx}...")
        run_job(manual_render_file(client, user_id, idx, query.message), query.message, user_id)
        return

    if data.startswith("mmissing_"):
        await manual_send_missing(client, query, user_id, int(data.split("_", 1)[1]))
        return

    if data == "menu_backup":
        await safe_edit(
            query.message,
            "💾 **Backup Settings**\n"
            "Export your full settings (language, font, Comic-Translate, "
            "API, prompts, output format) as a JSON file you can save, or "
            "import a previously exported JSON file to restore/copy a config.\n\n"
            "**Note:** The exported JSON also lets you edit all Comic-Translate (`ct_*`) parameters by hand.",
            reply_markup=kb_backup_menu()
        )
        return

    if data == "backup_export":
        await safe_answer(query, "Preparing export...")
        export_path = BASE_DIR / "workspace" / f"settings_export_{user_id}.json"
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(json.dumps(cfg, indent=2))
        await client.send_document(
            query.message.chat.id,
            document=str(export_path),
            caption="📤 Your exported settings. Use **Import Settings** to restore this later or modify advanced flags."
        )
        try:
            export_path.unlink()
        except Exception:
            pass
        return

    if data == "backup_import":
        awaiting_reply[user_id] = {"type": "settings_import"}
        await safe_edit(
            query.message,
            "📥 **Send the exported settings `.json` file now** (as a document).\n"
            "It will replace your current settings entirely."
        )
        return

    if data.startswith("uploadmode_"):
        mode = data.split("_", 1)[1]
        pending_files[user_id] = {"mode": mode, "files": [], "collecting": True}
        mode_label = dict(UPLOAD_MODES).get(f"uploadmode_{mode}", mode)
        hint = {
            "raw": "Now send all your images. Once done, send `/end`.",
            "archive": "Now send your ZIP or CBZ file(s). You can send multiple. Once done, send `/end`.",
            "pdf": "Now send your PDF file(s). You can send multiple. Once done, send `/end`.",
        }.get(mode, "Send your files, then send /end.")
        await safe_edit(query.message, f"📥 **Upload mode:** `{mode}`\n{hint}")
        return

    if data == "start_pipeline":
        await safe_edit(query.message, "🔄 Initializing translation pipeline...")
        active_jobs[user_id] = {"cancel": False, "status_msg": query.message}
        run_job(execute_manga_pipeline(client, query.message, user_id), query.message, user_id)
        return

    if data == "job_cancel":
        job = active_jobs.get(user_id)
        if job:
            job["cancel"] = True
            await safe_answer(query, "Cancelling...")
        return

    if data == "job_continue":
        job_state = paused_jobs.get(user_id)
        if not job_state:
            await safe_answer(query, "No paused job found.", show_alert=True)
            return
        await safe_edit(query.message, "▶️ Resuming translation...")
        active_jobs[user_id] = {"cancel": False, "status_msg": query.message}
        run_job(resume_manga_pipeline(client, query.message, user_id), query.message, user_id)
        return

    if data == "job_send_partial":
        job_state = paused_jobs.get(user_id)
        if not job_state:
            await safe_answer(query, "No paused job found.", show_alert=True)
            return
        await send_partial_results(client, query.message, user_id)
        return

# ================= File Ingestion During /translate Collection =================
@app.on_message((filters.document | filters.photo) & auth_filter)
async def receive_files(client, message: Message):
    user_id = message.from_user.id
    pending_reply = awaiting_reply.get(user_id)

    if pending_reply and pending_reply["type"] == "font_upload" and message.document:
        doc_name = message.document.file_name or ""
        if not doc_name.lower().endswith((".ttf", ".otf")):
            await message.reply_text("❌ Only .ttf or .otf files are allowed.")
            return
        dest = FONTS_DIR / doc_name
        await message.download(file_name=str(dest))
        git_commit_data(f"Add font {doc_name}")
        awaiting_reply.pop(user_id, None)
        cfg = get_user_config(user_id)
        cfg["font_name"] = doc_name
        await save_user_config(user_id)
        await message.reply_text(f"✅ Font `{doc_name}` added to library and selected.", reply_markup=kb_font_menu(cfg))
        return

    if pending_reply and pending_reply["type"] == "settings_import" and message.document:
        doc_name = message.document.file_name or ""
        if not doc_name.lower().endswith(".json"):
            await message.reply_text("❌ Only `.json` files are allowed.")
            return
        import tempfile as _tempfile
        with _tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, doc_name)
            await message.download(file_name=dest)
            try:
                with open(dest, "r") as f:
                    imported = json.load(f)
            except json.JSONDecodeError as e:
                await message.reply_text(
                    f"❌ Invalid JSON — not imported.\n"
                    f"{e.msg} at line {e.lineno}, column {e.colno} (char {e.pos}).\n"
                    f"Fix the file and re-upload; nothing was changed."
                )
                return
            except Exception as e:
                await message.reply_text(f"❌ Couldn't read that file: {e}\nNothing was imported.")
                return

        if not isinstance(imported, dict):
            await message.reply_text("❌ That file doesn't look like an exported settings JSON (expected an object).")
            return

        awaiting_reply.pop(user_id, None)
        merged = default_config()
        unknown_keys = [k for k in imported.keys() if k not in merged]
        known_imported = {k: v for k, v in imported.items() if k in merged}
        merged.update(known_imported)
        cleared = sanitize_cfg_values(merged)
        user_settings[str(user_id)] = merged
        await save_user_config(user_id)
        cfg = get_user_config(user_id)
        report_lines = ["✅ **Settings imported and applied.**"]
        if cleared:
            report_lines.append("\n⚠️ **Invalid values were reset to default:**")
            for field, bad_value in cleared:
                allowed = ", ".join(sorted(VALID_CHOICES[field]))
                report_lines.append(f"• `{field}` = `{bad_value}` → not a valid choice (allowed: {allowed})")
        if unknown_keys:
            shown = ", ".join(unknown_keys[:10])
            more = " ..." if len(unknown_keys) > 10 else ""
            report_lines.append(f"\nℹ️ Ignored {len(unknown_keys)} unrecognized key(s): `{shown}`{more}")
        report_lines.append(
            "\nNote: fonts and prompt library text referenced by name still need "
            "to exist in this bot's library — re-upload/re-add them if missing."
        )
        await message.reply_text("\n".join(report_lines), reply_markup=kb_main_menu(cfg))
        return

    mj = manual_jobs.get(user_id)
    if mj and message.document and (message.document.file_name or "").lower().endswith((".json", ".txt")):
        await handle_manual_json(client, message, user_id, mj)
        return

    queue = pending_files.get(user_id)
    if not queue or not queue.get("collecting"):
        await message.reply_text("ℹ️ Send `/translate` first and select an upload type.")
        return

    mode = queue["mode"]
    if mode == "raw" and not message.photo and not (message.document and (message.document.mime_type or "").startswith("image/")):
        await message.reply_text("❌ Only images are allowed in this mode.")
        return
    if mode == "archive" and not (message.document and message.document.file_name and message.document.file_name.lower().endswith((".zip", ".cbz"))):
        await message.reply_text("❌ Only ZIP/CBZ files are allowed in this mode.")
        return
    if mode == "pdf" and not (message.document and message.document.file_name and message.document.file_name.lower().endswith(".pdf")):
        await message.reply_text("❌ Only PDF files are allowed in this mode.")
        return

    queue["files"].append(message)
    await message.reply_text(f"✅ Queued ({len(queue['files'])} total). Send more, or send `/end`.")

# ================= Generic Reply Capture (settings inputs) =================
@app.on_message(filters.text & filters.reply & auth_filter)
async def handle_reply_capture(client, message: Message):
    user_id = message.from_user.id
    pending_reply = awaiting_reply.get(user_id)
    if not pending_reply:
        return

    cfg = get_user_config(user_id)
    kind = pending_reply["type"]
    text = message.text.strip()

    if kind == "custom_lang":
        cfg["target_lang"] = text
        cfg["target_lang_label"] = "Custom"
        await save_user_config(user_id)
        awaiting_reply.pop(user_id, None)
        await message.reply_text(f"✅ Target language set to `{text}`.", reply_markup=kb_lang_root(cfg))
        return

    if kind == "api_field":
        field = pending_reply["extra"]["field"]
        cfg[field] = text
        await save_user_config(user_id)
        awaiting_reply.pop(user_id, None)
        pretty = {"api_url": "Base URL", "api_key": "API Key", "model_name": "Model ID"}.get(field, field)
        await message.reply_text(f"✅ {pretty} updated.", reply_markup=kb_api_menu(cfg))
        return

    if kind == "xf_field":
        key = pending_reply["extra"]["key"]
        meta = FIELD_REGISTRY[key]
        group = meta["group"]
        back_kb = kb_field_group_menu(cfg, group)

        if text.lower() == "default":
            cfg[key] = None
            await save_user_config(user_id)
            awaiting_reply.pop(user_id, None)
            await message.reply_text(f"✅ {meta['label']} reset to Original/Default.", reply_markup=back_kb)
            return

        argtype = meta["argtype"]
        try:
            if argtype == "int":
                value = int(text)
            elif argtype == "float":
                value = float(text)
            else:
                value = text
        except ValueError:
            hint = meta["hint"] or ("a whole number" if argtype == "int" else "a decimal number")
            await message.reply_text(f"❌ Please reply with {hint}, or `default` to reset. Try again.")
            return

        cfg[key] = value
        await save_user_config(user_id)
        awaiting_reply.pop(user_id, None)
        await message.reply_text(f"✅ {meta['label']} set to `{value}`.", reply_markup=back_kb)
        return


    if kind == "prompt_name":
        prompt_kind = pending_reply["extra"]["kind"]
        if len(text) > PROMPT_NAME_MAX_LEN:
            await message.reply_text(f"❌ Name can't be more than {PROMPT_NAME_MAX_LEN} characters (got `{len(text)}`). Please reply again.")
            return
        awaiting_reply[user_id] = {"type": "prompt_body", "extra": {"kind": prompt_kind, "name": text, "parts": []}}
        await message.reply_text(
            f"✍️ **Reply to this message with the {prompt_kind} prompt text for** `{text}`.\n\n"
            f"_If the prompt is longer than Telegram's 4096 character limit, split it across multiple messages "
            f"(reply each part to this same message). Once you've sent it all, reply `/donedone`._"
        )
        return

    if kind == "prompt_body":
        prompt_kind = pending_reply["extra"]["kind"]
        name = pending_reply["extra"]["name"]
        parts = pending_reply["extra"].setdefault("parts", [])

        if text.strip() == "/donedone":
            if not parts:
                await message.reply_text("❌ No prompt text received yet. Send the text first, then `/donedone`.")
                return
            full_text = "".join(parts)
            is_editing = pending_reply["extra"].get("editing", False)
            add_prompt(prompt_kind, name, full_text)
            if prompt_kind == "system":
                cfg["system_prompt_name"] = name
                cfg["system_prompt_text"] = full_text
            else:
                cfg["user_prompt_name"] = name
                cfg["user_prompt_text"] = full_text
            await save_user_config(user_id)
            awaiting_reply.pop(user_id, None)
            verb = "updated" if is_editing else "added and selected"
            await message.reply_text(
                f"✅ Prompt `{name}` {verb}. ({len(full_text)} characters, {len(parts)} part(s) combined.)",
                reply_markup=kb_prompt_list(prompt_kind, cfg)
            )
            return

        parts.append(text)
        total_len = sum(len(p) for p in parts)
        await message.reply_text(
            f"➕ Part {len(parts)} received ({len(text)} chars, total so far: {total_len}).\n"
            f"Send more, or reply `/donedone` to save."
        )
        return

# ================= Job State for Pause/Resume =================
paused_jobs = {} 

BASE_STAGING = str(BASE_DIR / "workspace")

def build_status_text(mode_label, stage, current_file_idx, total_files, current_image, total_images_in_file, percent):
    bar_filled = int(percent / 10)
    bar = "▓" * bar_filled + "░" * (10 - bar_filled)
    return (
        f"📊 **Translation Status**\n"
        f"Mode: `{mode_label}`\n"
        f"File: `{current_file_idx}/{total_files}`\n"
        f"Stage: {stage}\n"
        f"Progress: [{bar}] {percent}%\n"
        f"Image: `{current_image}/{total_images_in_file}`"
    )

def extract_archive(path, dest_dir):
    with zipfile.ZipFile(path, 'r') as zip_ref:
        zip_ref.extractall(dest_dir)

def extract_pdf(path, dest_dir):
    import fitz  
    zoom = 200 / 72  
    mat = fitz.Matrix(zoom, zoom)
    doc = fitz.open(path)
    try:
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=mat, alpha=False)
            out_path = os.path.join(dest_dir, f"page_{i:03d}.jpg")
            pix.save(out_path)
    finally:
        doc.close()

IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.webp')

def _natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', name)]

def _stitch_group_vertically(input_dir, base_name, slice_files):
    from PIL import Image
    slice_files = sorted(slice_files, key=_natural_key)
    imgs = [Image.open(os.path.join(input_dir, f)).convert("RGB") for f in slice_files]
    total_width = max(im.width for im in imgs)
    total_height = sum(im.height for im in imgs)
    stitched = Image.new("RGB", (total_width, total_height), (255, 255, 255))
    y_offset = 0
    for im in imgs:
        x_offset = (total_width - im.width) // 2
        stitched.paste(im, (x_offset, y_offset))
        y_offset += im.height
    out_name = f"{base_name}__stitched.jpg"
    out_path = os.path.join(input_dir, out_name)
    stitched.save(out_path, quality=95)
    for im in imgs:
        im.close()
    for f in slice_files:
        try:
            os.remove(os.path.join(input_dir, f))
        except Exception:
            pass
    return out_name

def stitch_sliced_images(input_dir):
    all_files = [f for f in os.listdir(input_dir) if f.lower().endswith(IMAGE_EXTS)]
    groups = {}
    singles = []
    for f in all_files:
        stem = os.path.splitext(f)[0]
        if "__" in stem:
            base = stem.split("__", 1)[0]
            groups.setdefault(base, []).append(f)
        else:
            singles.append(f)

    for base, slice_files in groups.items():
        if len(slice_files) > 1:
            _stitch_group_vertically(input_dir, base, slice_files)

def flatten_and_order(input_dir, content_type="manhwa", cfg=None):
    for root, _, files in os.walk(input_dir, topdown=False):
        for f in files:
            if f.lower().endswith(IMAGE_EXTS):
                shutil.move(os.path.join(root, f), os.path.join(input_dir, f))
        if root != input_dir:
            try:
                os.rmdir(root)
            except Exception:
                pass

    stitch_sliced_images(input_dir)

    images = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(IMAGE_EXTS)], key=_natural_key)
    ordered_map = {}
    for idx, fname in enumerate(images, start=1):
        ext = os.path.splitext(fname)[1]
        new_name = f"{idx:03d}{ext}"
        if new_name != fname:
            shutil.move(os.path.join(input_dir, fname), os.path.join(input_dir, new_name))
        ordered_map[idx] = new_name

    return ordered_map

def build_dynamic_system_instruction(cfg):
    system_text = cfg["system_prompt_text"].replace("{target_lang}", cfg["target_lang"])
    return (
        f"{system_text}\n\n"
        f"User Specific Instructions Focus: {cfg['user_prompt_text']}\n"
        f"Produce strictly the final targeted localization stream mapping blocks directly."
    )

# ================= Shared Engine Runner (live logs + stall timeout) =================
# The engine can silently hang on a CPU-only Actions runner - either a
# slow/rate-limited first-time model download, or just very slow CPU
# inference. Previously all
# engine output was captured via PIPE and only printed after the process
# exited (process.communicate()), so a stuck run produced ZERO log output
# until killed - making it impossible to tell "hung" from "slow" from the
# Actions log. This helper streams stdout/stderr live, line by line, and kills
# the process if too long passes without a new translated image appearing.
ENGINE_STALL_TIMEOUT = int(os.environ.get("ENGINE_STALL_TIMEOUT", "900"))  # 15 min default

async def run_engine_subprocess(cmd, env, status_msg, progress_dir=None, total_images=1,
                                 mode_label="Engine", stage_label="🧠 Running", file_idx=1,
                                 total_files=1, cancel_check=None, base_pct=40, pct_span=40,
                                 progress_exts=None):
    """
    Runs `cmd` with live-streamed output and a stall timeout based on new
    files appearing in `progress_dir` (if given). Returns a dict:
      {"returncode": int|None, "timed_out": bool, "tail": str}
    `cancel_check()` (if given) should return True if the user cancelled;
    on cancel this kills the process and returns {"cancelled": True, ...}.
    """
    recent_lines = []
    MAX_RECENT_LINES = 60

    async def _stream_reader(stream, label):
        while True:
            line = await stream.readline()
            if not line:
                break
            text = line.decode(errors="replace").rstrip("\n")
            print(f"[{label}] {text}", flush=True)
            recent_lines.append(text)
            if len(recent_lines) > MAX_RECENT_LINES:
                del recent_lines[0]

    process = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env
    )
    stdout_task = asyncio.create_task(_stream_reader(process.stdout, "stdout"))
    stderr_task = asyncio.create_task(_stream_reader(process.stderr, "stderr"))

    loop = asyncio.get_event_loop()
    start_time = loop.time()
    last_progress_count = -1
    last_progress_time = start_time
    timed_out = False
    cancelled = False

    while process.returncode is None:
        if cancel_check and cancel_check():
            process.kill()
            cancelled = True
            break

        now = loop.time()
        if progress_dir and os.path.exists(progress_dir):
            done_count = len([f for f in os.listdir(progress_dir) if f.lower().endswith(progress_exts or IMAGE_EXTS)])
        else:
            done_count = 0

        if done_count != last_progress_count:
            last_progress_count = done_count
            last_progress_time = now

        stalled_for = now - last_progress_time
        if stalled_for >= ENGINE_STALL_TIMEOUT:
            timed_out = True
            process.kill()
            break

        try:
            await asyncio.wait_for(process.wait(), timeout=2)
        except asyncio.TimeoutError:
            pct = base_pct + int((done_count / max(total_images, 1)) * pct_span)
            mins_stalled = int(stalled_for // 60)
            stall_note = f" (no new output image for {mins_stalled}m)" if mins_stalled >= 2 else ""
            await safe_edit(
                status_msg,
                build_status_text(mode_label, f"{stage_label}{stall_note}", file_idx, total_files, done_count, total_images, min(pct, base_pct + pct_span)),
                reply_markup=kb_cancel_only()
            )

    await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
    tail = "\n".join(recent_lines[-40:])
    return {
        "returncode": process.returncode,
        "timed_out": timed_out,
        "cancelled": cancelled,
        "tail": tail,
    }

# ================= Comic-Translate engine (CPU / GitHub Actions) =================
# The translation engine. It runs ct_cli.py (next to this file) inside its OWN virtualenv so its
# numpy/PySide6/onnxruntime versions can never clash with the bot's. Everything is bootstrapped
# automatically on the first job.
CT_RUNTIME_DIR = BASE_DIR / "ct_runtime"
CT_VENV_DIR = CT_RUNTIME_DIR / "venv"
CT_REPO_DIR = CT_RUNTIME_DIR / "comic-translate"
CT_FONT_DIR = CT_RUNTIME_DIR / "fonts"
CT_CLI = BASE_DIR / "ct_cli.py"
CT_REPO_REF = os.environ.get("CT_REPO_REF", "8977b91a4f7a40c3917c5a268e9e7d78e1d818da")  # tested commit
CT_REPO_URL = f"https://github.com/ogkalu2/comic-translate/archive/{CT_REPO_REF}.zip"
CT_PIP_PACKAGES = [
    "numpy", "pillow", "requests", "setuptools", "certifi", "onnxruntime", "pyside6-essentials",
    "mahotas", "msgpack", "py7zr", "rarfile", "pypdfium2", "keyring", "jaconv", "wget", "shapely",
    "pyclipper", "opencv-python-headless", "six", "send2trash", "PyJWT", "natsort", "psutil", "packaging", "tokenizers",
]
CT_APT_PACKAGES = ["libegl1", "libgl1", "libxkbcommon0", "libfontconfig1", "libraqm0", "libfribidi0"]
CT_FONTS = {
    "ComicNeue-Bold.ttf": "comicneue/ComicNeue-Bold.ttf",
    "NotoNastaliqUrdu.ttf": "notonastaliqurdu/NotoNastaliqUrdu%5Bwght%5D.ttf",
    "NotoSansDevanagari.ttf": "notosansdevanagari/NotoSansDevanagari%5Bwdth,wght%5D.ttf",
}
CT_SRC_NAMES = {"auto": "Auto", "ja": "Japanese", "ko": "Korean", "en": "English", "zh": "Chinese"}
# bot provider -> (ct_cli provider name, needs a custom URL?)
CT_PROVIDERS = {
    "OpenAI": ("OpenAI", False), "Google": ("Gemini", False), "Anthropic": ("Claude", False),
    "OpenRouter": ("OpenRouter", False), "DeepSeek": ("DeepSeek", False), "SpaceXAI": ("xAI Grok", False),
    "Moonshot AI": ("Moonshot", False), "Z.ai": ("Z.ai", False), "QwenCloud": ("Qwen", False),
    "OpenCode": ("OpenCode", False), "OpenAI-Compatible": ("Custom", True),
}
_ct_setup_lock = asyncio.Lock()

def _ct_python():
    return CT_VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

def _ct_run(cmd, timeout=1800):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, ((r.stdout or "") + (r.stderr or ""))[-1200:]

def _ct_setup_blocking():
    """Idempotent first-run bootstrap. Returns an error string, or None when ready."""
    import urllib.request, glob
    CT_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

    # 1) system libs needed by headless Qt + complex-script shaping (best effort, skipped if present)
    try:
        have = subprocess.run("ldconfig -p", shell=True, capture_output=True, text=True).stdout
        if shutil.which("apt-get") and ("libEGL.so.1" not in have or "libraqm.so" not in have):
            pre = [] if (hasattr(os, "geteuid") and os.geteuid() == 0) else (["sudo", "-n"] if shutil.which("sudo") else [])
            subprocess.run(pre + ["apt-get", "-qq", "update"], capture_output=True, timeout=180)
            subprocess.run(pre + ["apt-get", "-qq", "install", "-y"] + CT_APT_PACKAGES, capture_output=True, timeout=300)
    except Exception as e:
        print(f"[ct-setup] apt step skipped: {e}", flush=True)

    # 2) own virtualenv + python deps (re-run only when the package list changes)
    marker = CT_RUNTIME_DIR / ".deps_ok"
    wanted = ",".join(CT_PIP_PACKAGES)
    if not (marker.exists() and marker.read_text() == wanted and _ct_python().exists()):
        print("[ct-setup] creating venv + installing dependencies...", flush=True)
        code, out = _ct_run([sys.executable, "-m", "venv", str(CT_VENV_DIR)], timeout=300)
        if code != 0:
            return f"venv creation failed:\n{out}"
        code, out = _ct_run([str(_ct_python()), "-m", "pip", "install", "-q", "--disable-pip-version-check"] + CT_PIP_PACKAGES)
        if code != 0:
            return f"pip install failed:\n{out}"
        marker.write_text(wanted)

    # 3) comic-translate source (pinned commit)
    ref_file = CT_RUNTIME_DIR / ".repo_ref"
    if not ((CT_REPO_DIR / "modules").is_dir() and ref_file.exists() and ref_file.read_text() == CT_REPO_REF):
        print("[ct-setup] downloading comic-translate source...", flush=True)
        zpath = CT_RUNTIME_DIR / "repo.zip"
        tmp = CT_RUNTIME_DIR / "_repo_tmp"
        try:
            urllib.request.urlretrieve(CT_REPO_URL, str(zpath))
            shutil.rmtree(tmp, ignore_errors=True)
            with zipfile.ZipFile(zpath) as z:
                z.extractall(tmp)
            hits = glob.glob(str(tmp / "**" / "comic.py"), recursive=True)
            if not hits:
                return "comic.py not found inside the downloaded repo zip"
            shutil.rmtree(CT_REPO_DIR, ignore_errors=True)
            shutil.move(os.path.dirname(hits[0]), str(CT_REPO_DIR))
            ref_file.write_text(CT_REPO_REF)
        except Exception as e:
            return f"repo download failed: {e}"
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            if zpath.exists():
                zpath.unlink()

    # 4) default fonts (user fonts from the bot's Font Track still take priority)
    CT_FONT_DIR.mkdir(parents=True, exist_ok=True)
    for fn, rel in CT_FONTS.items():
        dst = CT_FONT_DIR / fn
        if not dst.exists():
            try:
                urllib.request.urlretrieve("https://github.com/google/fonts/raw/main/ofl/" + rel, str(dst))
            except Exception as e:
                print(f"[ct-setup] font download failed {fn}: {e}", flush=True)
    return None

async def ensure_comic_engine():
    """Returns None when Comic-Translate is ready, else a human-readable error."""
    async with _ct_setup_lock:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _ct_setup_blocking)

def _ct_pick_font(cfg):
    if cfg.get("font_name"):
        f = FONTS_DIR / cfg["font_name"]
        if f.exists():
            return str(f)
    want = {"Urdu": "NotoNastaliqUrdu.ttf", "Hindi": "NotoSansDevanagari.ttf"}.get(cfg.get("target_lang"), "ComicNeue-Bold.ttf")
    for name in (want, "ComicNeue-Bold.ttf"):
        if (CT_FONT_DIR / name).exists():
            return str(CT_FONT_DIR / name)
    return None

def build_comic_command(cfg, input_dir, output_dir, job_root, file_idx, system_instruction,
                        mode="auto", state_dir=None, texts_out=None, translations=None, job=None, total_files=1):
    """Returns (cmd, env, report_path, error). `error` is a string when the settings can't be used.
    mode: "auto" = API translation | "ocr" / "render" = manual (JSON) pass 1 / pass 2 (no provider needed)."""
    manual = mode in ("ocr", "render")
    if manual:
        ct_prov, base_url = "Manual", ""
    else:
        prov = CT_PROVIDERS.get(cfg.get("provider"))
        if not prov:
            return None, None, None, (f"Provider `{cfg.get('provider')}` has no built-in endpoint for Comic-Translate. "
                                      f"Use **OpenAI-Compatible** with its URL in the Provider & API menu.")
        ct_prov, needs_url = prov
        base_url = (cfg.get("api_url") or "").strip() if needs_url else ""
        if needs_url and not base_url:
            return None, None, None, "OpenAI-Compatible needs an API URL (Provider & API menu)."
        if not (cfg.get("api_key") or "").strip():
            return None, None, None, "API key is empty (Provider & API menu)."
    font_path = _ct_pick_font(cfg)
    if not font_path and mode != "ocr":
        return None, None, None, "No font available for Comic-Translate (default font download failed and no font set)."
    font_path = font_path or ""

    def pick(key, default):
        v = cfg.get(key)
        return default if v is None else v

    target = cfg.get("target_lang", "English")
    script_target = target in ("Urdu", "Hindi", "Arabic")
    outline_w = int(pick("ct_outline_width", 2))
    ct_cfg = {
        "backend": "onnx", "use_gpu": False,
        "source_lang": CT_SRC_NAMES.get(cfg.get("source_lang", "auto"), "Auto"),
        "target_lang": {"Urdu": "Urdu (script)", "Hindi": "Hindi (Devanagari)"}.get(target, target),
        "osb_blur": pick("ct_osb_blur", "off"),
        "ocr_model": "Default", "inpainter": pick("ct_inpainter", "LaMa"),
        "hd_strategy": pick("ct_hd_strategy", "Resize"), "resize_limit": int(pick("ct_resize_limit", 1024)),
        "provider": ct_prov, "model": cfg.get("model_name") or "", "custom_base_url": base_url,
        "temperature": float(pick("ct_temperature", 0.4)), "send_image": bool(pick("ct_send_image", True)),
        "context_pages": int(pick("ct_context_pages", 2)), "retries": int(pick("ct_retries", 3)),
        "extra_context": "", "extra_rules": system_instruction, "system_prompt": None,
        "font_path": font_path, "max_font_size": int(pick("ct_max_font_size", 40)),
        "min_font_size": int(pick("ct_min_font_size", 11)), "line_spacing": float(pick("ct_line_spacing", 1.15)),
        "upper_case": bool(pick("ct_upper_case", False)), "font_color": str(pick("ct_font_color", "#000000")),
        "auto_color": True, "outline": outline_w > 0, "outline_color": "#FFFFFF", "outline_width": outline_w,
        "use_bubble_area": bool(pick("ct_use_bubble_area", True)), "use_raqm": script_target,
        "split_strips": bool(pick("ct_split_strips", True)), "chunk_ratio": float(pick("ct_chunk_ratio", 2.0)),
        "jpg_quality": 95, "debug": False,
        "job": job or {}, "file_index": file_idx, "total_files": total_files,
    }
    cfg_path = os.path.join(job_root, f"ct_cfg_{mode}_{file_idx:03d}.json")
    report_path = os.path.join(job_root, f"ct_report_{mode}_{file_idx:03d}.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(ct_cfg, f, ensure_ascii=False)   # the API key is NOT written to disk
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["CT_API_KEY"] = "" if manual else cfg["api_key"].strip()
    env.pop("PYTHONPATH", None)   # keep the bot's own site-packages out of the venv process
    cmd = [str(_ct_python()), "-W", "ignore", str(CT_CLI), "--repo", str(CT_REPO_DIR),
           "--input", input_dir, "--output", output_dir, "--config", cfg_path, "--report", report_path]
    if manual:
        cmd += ["--mode", mode, "--state", state_dir]
        if mode == "ocr":
            cmd += ["--texts-out", texts_out]
        else:
            cmd += ["--translations", translations]
    return cmd, env, report_path, None

def comic_report_note(report_path):
    try:
        rep = json.load(open(report_path, encoding="utf-8"))
        n = len(rep.get("failed") or [])
        if n:
            return f"\n⚠️ {n}/{rep.get('pages')} page(s) failed and were kept untranslated"
    except Exception:
        pass
    return ""

# ================= Main Pipeline Runner =================
async def execute_manga_pipeline(client, status_msg: Message, user_id: int):
    cfg = get_user_config(user_id)
    queue = pending_files.get(user_id)

    if not queue or not queue["files"]:
        await safe_edit(status_msg, "❌ Error: No files found in queue. Send `/translate` again.")
        active_jobs.pop(user_id, None)
        return

    if cfg.get("content_type") == "novel":
        await safe_edit(
            status_msg,
            "📝 **Novel content type isn't supported by this pipeline yet.**\n\n"
            "This bot's engine (Comic-Translate) is built around detecting and "
            "redrawing speech bubbles in comic/manga art - it has no bubbles to "
            "find in prose text, so running it here would waste API calls and "
            "likely produce broken output.\n\n"
            "Switch **📚 Content Type** to Manhwa/Manga/Comic for image-based "
            "chapters. Novel/text support would need a separate OCR+translate "
            "path - let the maintainer know if you want that built."
        )
        active_jobs.pop(user_id, None)
        return

    mode = queue["mode"]
    files = queue["files"]
    MODE_LABELS = {"raw": "Raw Images", "archive": "ZIP/CBZ Extraction", "pdf": "PDF Extraction"}
    mode_label = MODE_LABELS.get(mode, mode)

    job_root = os.path.join(BASE_STAGING, str(user_id))
    translated_dir = os.path.join(job_root, "translated")
    is_resuming = user_id in paused_jobs
    if os.path.exists(job_root) and not is_resuming:
        shutil.rmtree(job_root)
    os.makedirs(translated_dir, exist_ok=True)

    total_files = len(files)
    all_translated_outputs = []
    failure_reasons = []
    resume_from = paused_jobs.pop(user_id, {}).get("stopped_at_file") or 1
    manual = is_manual(cfg)
    mj = {"token": secrets.token_hex(3), "job_root": job_root, "total_files": total_files,
          "files": {}, "lock": asyncio.Lock(),
          # batch = all chapters in ONE json (only meaningful with 2+ uploaded files)
          "batch": manual_batch_mode(cfg) == "all_in_one" and total_files > 1} if manual else None

    for file_idx, source_message in enumerate(files, start=1):
        if file_idx < resume_from:
            continue  

        job = active_jobs.get(user_id)
        if job and job["cancel"]:
            if manual:      # nothing to resume in manual mode: drop the half-finished pass 1
                active_jobs.pop(user_id, None)
                pending_files.pop(user_id, None)
                shutil.rmtree(job_root, ignore_errors=True)
                await safe_edit(status_msg, "🛑 **Cancelled.** Manual job discarded.")
                return
            await handle_job_cancelled(client, status_msg, user_id, translated_dir)
            return

        input_dir = os.path.join(job_root, f"input_{file_idx:03d}")
        os.makedirs(input_dir, exist_ok=True)

        await safe_edit(status_msg, build_status_text(mode_label, "📥 Downloading payload", file_idx, total_files, 0, 0, 5))
        downloaded_path = await source_message.download(file_name=os.path.join(job_root, f"src_{file_idx:03d}"))

        if source_message.document and source_message.document.file_name:
            ext = os.path.splitext(source_message.document.file_name)[1] or ".jpg"
        elif source_message.photo:
            ext = ".jpg"
        else:
            ext = ""

        if ext and not downloaded_path.lower().endswith(ext.lower()):
            fixed_path = downloaded_path + ext
            os.rename(downloaded_path, fixed_path)
            downloaded_path = fixed_path

        await safe_edit(status_msg, build_status_text(mode_label, "📂 Extracting", file_idx, total_files, 0, 0, 15))
        if mode == "archive" or downloaded_path.lower().endswith(('.zip', '.cbz')):
            extract_archive(downloaded_path, input_dir)
        elif mode == "pdf" or downloaded_path.lower().endswith('.pdf'):
            extract_pdf(downloaded_path, input_dir)
        else:
            shutil.move(downloaded_path, os.path.join(input_dir, os.path.basename(downloaded_path)))

        ordered_map = flatten_and_order(input_dir, content_type=cfg.get("content_type", "manhwa"), cfg=cfg)
        total_images = len(ordered_map)

        if total_images == 0:
            await safe_edit(status_msg, f"⚠️ File {file_idx}/{total_files}: no valid images found, skipping.")
            continue

        dynamic_system_instruction = build_dynamic_system_instruction(cfg)

        file_translated_dir = os.path.join(translated_dir, f"file_{file_idx:03d}")
        os.makedirs(file_translated_dir, exist_ok=True)

        # SAFETY NET: strip any choice-restricted field holding an invalid value
        # before it can reach ct_cli.py and abort the whole job.
        last_minute_cleared = sanitize_cfg_values(cfg)
        if last_minute_cleared:
            await save_user_config(user_id)
            bad_list = ", ".join(f"{f}='{v}'" for f, v in last_minute_cleared)
            await safe_edit(
                status_msg,
                f"⚠️ Corrected invalid setting(s) before running: {bad_list} "
                f"(reset to default). Continuing..."
            )

        await safe_edit(
            status_msg,
            build_status_text(mode_label, "🛠 Preparing Comic-Translate (first run installs deps + models)", file_idx, total_files, 0, total_images, 30),
            reply_markup=kb_cancel_only()
        )
        setup_err = await ensure_comic_engine()
        if setup_err:
            await safe_edit(status_msg, f"❌ **Comic-Translate setup failed:**\n```\n{setup_err[-900:]}\n```")
            active_jobs.pop(user_id, None)
            return

        if manual:
            # Manual (JSON) mode, pass 1: detect + OCR only, send the JSON, translate nothing here.
            outcome = await manual_pass1(client, status_msg, user_id, cfg, mj, source_message, file_idx,
                                         total_files, input_dir, job_root, mode_label, total_images,
                                         dynamic_system_instruction)
            if outcome == "abort":
                return
            continue

        cmd, subprocess_env, ct_report, ct_err = build_comic_command(
            cfg, input_dir, file_translated_dir, job_root, file_idx, dynamic_system_instruction)
        if ct_err:
            await safe_edit(status_msg, f"❌ **Comic-Translate config problem:** {ct_err}")
            active_jobs.pop(user_id, None)
            return

        await safe_edit(status_msg, 
            build_status_text(mode_label, "🧠 OCR + Translation running", file_idx, total_files, 0, total_images, 40),
            reply_markup=kb_cancel_only()
        )

        try:
            result = await run_engine_subprocess(
                cmd, subprocess_env, status_msg,
                progress_dir=file_translated_dir, total_images=total_images,
                mode_label=mode_label, stage_label="🧠 OCR + Translation running",
                file_idx=file_idx, total_files=total_files,
                cancel_check=lambda: (active_jobs.get(user_id) or {}).get("cancel", False),
                base_pct=40, pct_span=40,
            )

            if result["cancelled"]:
                await handle_job_cancelled(client, status_msg, user_id, translated_dir, file_idx, total_files, ordered_map)
                return

            if result["timed_out"]:
                tail = result["tail"] or "no output captured before stall"
                await safe_edit(
                    status_msg,
                    f"⏱️ **File {file_idx}/{total_files} stalled for over {ENGINE_STALL_TIMEOUT // 60} min "
                    f"with no new output image — killed.**\n"
                    f"This usually means Comic-Translate is stuck downloading models "
                    f"or hanging on CPU inference.\n"
                    f"**Last engine output:**\n```\n{tail[-800:]}\n```"
                )
                active_jobs.pop(user_id, None)
                return

            if result["returncode"] != 0:
                tail = result["tail"] or "no output captured"
                await safe_edit(
                    status_msg,
                    f"❌ **Engine exited with error on file {file_idx}/{total_files}** (code {result['returncode']}):\n```\n{tail[-800:]}\n```"
                )
                active_jobs.pop(user_id, None)
                return
        except Exception as exec_err:
            await safe_edit(status_msg, f"❌ Engine error on file {file_idx}/{total_files}: {exec_err}")
            active_jobs.pop(user_id, None)
            return

        await safe_edit(status_msg, build_status_text(mode_label, "📦 Packaging output", file_idx, total_files, total_images, total_images, 90))

        produced_files = []
        if os.path.exists(file_translated_dir):
            produced_files = [f for f in os.listdir(file_translated_dir) if f.lower().endswith(IMAGE_EXTS)]

        if not produced_files:
            debug_tail = (result["tail"] or "no output captured")[-500:]
            failure_reasons.append((file_idx, debug_tail))
            await safe_edit(
                status_msg,
                f"❌ **File {file_idx}/{total_files} produced no output.**\n"
                f"Engine exited cleanly (code 0) but wrote no translated images.\n```\n{debug_tail}\n```\n"
                f"Skipping to next file."
            )
            continue

        ct_note = comic_report_note(ct_report) if ct_report else ""
        try:
            delivered_path = await deliver_output(client, cfg, source_message, file_idx, total_files,
                                                  file_translated_dir, job_root, total_images, ct_note)
            all_translated_outputs.append((file_idx, delivered_path))
        except Exception as send_err:
            await safe_edit(status_msg, f"❌ **Failed to send file {file_idx}/{total_files}:**\n`{send_err}`")
            active_jobs.pop(user_id, None)
            return

    if manual:
        # pass 1 is over for every file; now the user translates the JSON(s) and sends them back
        pending_files.pop(user_id, None)
        paused_jobs.pop(user_id, None)
        active_jobs.pop(user_id, None)
        if not mj["files"]:
            await safe_edit(status_msg, "⚠️ **No text was found in any file**, so there is nothing to translate.")
            shutil.rmtree(job_root, ignore_errors=True)
            return
        manual_jobs[user_id] = mj
        nums = ", ".join(str(i) for i in sorted(mj["files"]))
        if mj["batch"]:
            await send_batch_json(client, status_msg.chat.id, mj)
            await safe_edit(
                status_msg,
                f"✅ **Pass 1 done** - {len(mj['files'])} chapter(s) (file(s): {nums}) packed into **ONE JSON**.\n"
                f"✍️ Translate that JSON in your chat model, then send the translated `.json` back here. "
                f"The bot cleans + renders every chapter and sends them one by one.\n\n"
                f"`/cancel` discards this job."
            )
            return
        await safe_edit(
            status_msg,
            f"✅ **Pass 1 done** (file(s): {nums}).\n"
            f"✍️ Translate the JSON file(s) above in your chat model, then send the translated `.json` "
            f"back here. The bot cleans + renders the pages as soon as it gets it.\n\n"
            f"`/cancel` discards this job."
        )
        return

    if not all_translated_outputs:
        if failure_reasons:
            last_idx, last_reason = failure_reasons[-1]
            summary = (
                f"⚠️ **Job finished — 0/{total_files} file(s) produced output.**\n\n"
                f"**Last failure (file {last_idx}/{total_files}):**\n```\n{last_reason}\n```"
            )
            if len(failure_reasons) > 1:
                summary += f"\n\n_{len(failure_reasons)} file(s) failed total._"
            await safe_edit(status_msg, summary)
        else:
            await safe_edit(status_msg, "⚠️ **Job finished but no files were produced/sent.** Check the engine logs.")
    else:
        await safe_edit(status_msg, f"✅ **{len(all_translated_outputs)}/{total_files} file(s) translated and sent!**")
    active_jobs.pop(user_id, None)
    pending_files.pop(user_id, None)
    paused_jobs.pop(user_id, None)
    if os.path.exists(job_root):
        shutil.rmtree(job_root, ignore_errors=True)

async def deliver_output(client, cfg, source_message, file_idx, total_files, translated_dir, job_root,
                         total_images, ct_note=""):
    """Package the rendered pages in the chosen output format and send them. Returns the sent file's path."""
    if cfg['output_format'] == 'img':
        image_files = sorted([f for f in os.listdir(translated_dir) if f.lower().endswith(IMAGE_EXTS)])
        archive_base = os.path.join(job_root, f"raw_images_{file_idx:03d}")
        shutil.make_archive(archive_base, "zip", translated_dir)
        raw_zip_path = f"{archive_base}.zip"
        await client.send_document(
            source_message.chat.id,
            document=raw_zip_path,
            caption=(
                f"💥 **File {file_idx}/{total_files} done!**\n"
                f"📦 Format: `Raw Images (.ZIP)`\n"
                f"🖼 Frames: `{len(image_files)}`{ct_note}"
            )
        )
        return raw_zip_path
    output_path = package_output(translated_dir, job_root, file_idx, cfg['output_format'], source_message=source_message)
    await client.send_document(
        source_message.chat.id,
        document=output_path,
        caption=(
            f"💥 **File {file_idx}/{total_files} done!**\n"
            f"📦 Format: `.{cfg['output_format'].upper()}`\n"
            f"🖼 Frames: `{total_images}`{ct_note}"
        )
    )
    return output_path

def build_output_display_name(source_message, file_idx, ext):
    """Build the final filename shown to the user: '<original name> Translate by Yomi Manga Translator.<ext>'.
    Falls back to a generic name if the original filename isn't available."""
    orig_name = None
    if source_message is not None and getattr(source_message, "document", None) and source_message.document.file_name:
        orig_name = os.path.splitext(source_message.document.file_name)[0]
    if not orig_name:
        orig_name = f"output_{file_idx:03d}"
    safe_name = re.sub(r'[\\/:*?"<>|]', "_", orig_name).strip()
    return f"{safe_name} Translate by Yomi Manga Translator.{ext}"


def package_output(source_dir, job_root, file_idx, output_format, source_message=None):
    archive_base = os.path.join(job_root, f"output_{file_idx:03d}")
    if output_format in ("zip", "cbz"):
        shutil.make_archive(archive_base, "zip", source_dir)
        payload = f"{archive_base}.zip"
        ext = "cbz" if output_format == "cbz" else "zip"
        if output_format == "cbz":
            cbz_payload = payload.replace(".zip", ".cbz")
            os.rename(payload, cbz_payload)
            payload = cbz_payload
        final_path = os.path.join(job_root, build_output_display_name(source_message, file_idx, ext))
        os.rename(payload, final_path)
        return final_path
    elif output_format == "pdf":
        images = sorted(Path(source_dir).glob("*.*"))
        pdf_path = f"{archive_base}.pdf"
        try:
            from PIL import Image
            imgs = [Image.open(p).convert("RGB") for p in images if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
            if imgs:
                imgs[0].save(pdf_path, save_all=True, append_images=imgs[1:])
                final_path = os.path.join(job_root, build_output_display_name(source_message, file_idx, "pdf"))
                os.rename(pdf_path, final_path)
                return final_path
        except Exception:
            pass
        shutil.make_archive(archive_base, "zip", source_dir)
        final_path = os.path.join(job_root, build_output_display_name(source_message, file_idx, "zip"))
        os.rename(f"{archive_base}.zip", final_path)
        return final_path
    else:
        shutil.make_archive(archive_base, "zip", source_dir)
        final_path = os.path.join(job_root, build_output_display_name(source_message, file_idx, "zip"))
        os.rename(f"{archive_base}.zip", final_path)
        return final_path

# ================= Manual (JSON) mode =================
# No API needed. Flow:
#   pass 1  bot detects + OCRs every page -> sends a JSON file (instructions + blocks)
#   you     give that JSON to any chat model, get the translated JSON back
#   pass 2  you send the translated JSON here -> bot cleans the text away, renders your translation,
#           packs the result in the chosen output format and sends it
# Everything else (language, prompts, fonts, cleaner, render settings, output format) is shared with API mode.
ID_RE = re.compile(r"^(f\d+_)?p\d+_b\d+$")
SALVAGE_RE = re.compile(r'"id"\s*:\s*"((?:[^"\\]|\\.)*)"(?:(?!"id"\s*:).)*?"translation"\s*:\s*"((?:[^"\\]|\\.)*)"', re.S)

def _manual_base_name(source_message, file_idx):
    name = None
    if source_message is not None and getattr(source_message, "document", None) and source_message.document.file_name:
        name = os.path.splitext(source_message.document.file_name)[0]
    return re.sub(r"[^\w .-]", "_", name or f"file_{file_idx:03d}").strip() or f"file_{file_idx:03d}"

def collect_translations(obj, out=None):
    """Find {block id: translation} anywhere in the JSON a chat model returned. Accepts our own structure,
    a flat {id: text} map, or a list of blocks."""
    if out is None:
        out = {}
    if isinstance(obj, dict):
        if isinstance(obj.get("id"), str):
            if isinstance(obj.get("translation"), str):
                out[obj["id"]] = obj["translation"]
        else:
            for k, v in obj.items():
                if isinstance(k, str) and ID_RE.match(k) and isinstance(v, str):
                    out[k] = v
        for v in obj.values():
            if isinstance(v, (dict, list)):
                collect_translations(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_translations(v, out)
    return out

def load_translations_text(text):
    """Parse what the user sent back. Returns (header, {id: translation}, note).
    Tolerates ```json fences, text around the JSON, and broken / truncated JSON (regex salvage)."""
    t = text.lstrip("﻿").strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t).strip()
    candidates = [t]
    starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    end = max(t.rfind("}"), t.rfind("]"))
    if starts and end > min(starts):
        candidates.append(t[min(starts):end + 1])
    for c in candidates:
        try:
            data = json.loads(c)
        except Exception:
            continue
        header = data.get("job") if isinstance(data, dict) and isinstance(data.get("job"), dict) else None
        return header, collect_translations(data), None
    found = {}
    for bid, tr in SALVAGE_RE.findall(t):
        try:
            found[json.loads(f'"{bid}"')] = json.loads(f'"{tr}"')
        except Exception:
            pass
    if not found:
        return None, {}, "not valid JSON"
    header = {}
    m = re.search(r'"token"\s*:\s*"([0-9a-fA-F]+)"', t)
    if m:
        header["token"] = m.group(1)
    m = re.search(r'"file"\s*:\s*(\d+)', t)
    if m:
        header["file"] = int(m.group(1))
    return (header or None), found, f"the JSON was broken or cut off - recovered {len(found)} block(s) anyway"

def pick_manual_file(mj, header, trs):
    """Which file of the job does this translated JSON belong to? -> file index or None."""
    open_files = {i: e for i, e in mj["files"].items()}
    if isinstance(header, dict):
        if header.get("token") and header.get("token") != mj["token"]:
            return "stale"
        try:
            f = int(header.get("file"))
            if f in open_files:
                return f
        except (TypeError, ValueError):
            pass
    score = {i: len(set(trs) & set(e["expected"])) for i, e in open_files.items()}
    best = max(score.values(), default=0)
    if best == 0:
        return None
    winners = [i for i, s in score.items() if s == best]
    return winners[0] if len(winners) == 1 else None

def manual_missing(entry):
    return [i for i in entry["expected"] if i not in entry["tr"]]

def build_missing_json(entry):
    data = entry["json"]
    pages = []
    for p in data["pages"]:
        blks = [b for b in p["blocks"] if b["id"] not in entry["tr"]]
        if blks:
            pages.append({"page": p["page"], "blocks": blks})
    return {"instructions": data.get("instructions", ""), "job": data.get("job", {}), "pages": pages}

def kb_manual_missing(idx, n_missing):
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(f"▶️ Render now ({n_missing} stay original)", callback_data=f"mrender_{idx}")],
        [InlineKeyboardButton("📄 Get JSON of the missing blocks", callback_data=f"mmissing_{idx}")],
    ])

async def manual_pass1(client, status_msg, user_id, cfg, mj, source_message, file_idx, total_files, input_dir,
                       job_root, mode_label, total_images, system_instruction):
    """Pass 1 for one file: detect + OCR, then send the JSON. -> "ok" | "skip" | "abort" (error already shown)."""
    state_dir = os.path.join(job_root, f"state_{file_idx:03d}")
    texts_path = os.path.join(job_root, f"texts_{file_idx:03d}.json")
    base = _manual_base_name(source_message, file_idx)
    os.makedirs(state_dir, exist_ok=True)
    job_info = {"token": mj["token"], "file": file_idx, "total_files": total_files, "name": base}
    cmd, env, report, err = build_comic_command(
        cfg, input_dir, os.path.join(job_root, f"unused_{file_idx:03d}"), job_root, file_idx, system_instruction,
        mode="ocr", state_dir=state_dir, texts_out=texts_path, job=job_info, total_files=total_files)
    if err:
        await safe_edit(status_msg, f"❌ **Comic-Translate config problem:** {err}")
        active_jobs.pop(user_id, None)
        return "abort"
    label = f"{mode_label} · Manual Pass 1 (OCR)"
    await safe_edit(status_msg, build_status_text(label, "🔎 Detecting + reading text", file_idx, total_files, 0, total_images, 40),
                    reply_markup=kb_cancel_only())
    try:
        result = await run_engine_subprocess(
            cmd, env, status_msg, progress_dir=state_dir, progress_exts=(".json",), total_images=total_images,
            mode_label=label, stage_label="🔎 Detecting + reading text", file_idx=file_idx, total_files=total_files,
            cancel_check=lambda: (active_jobs.get(user_id) or {}).get("cancel", False), base_pct=40, pct_span=50)
    except Exception as e:
        await safe_edit(status_msg, f"❌ Engine error on file {file_idx}/{total_files}: {e}")
        active_jobs.pop(user_id, None)
        return "abort"
    if result["cancelled"]:
        active_jobs.pop(user_id, None)
        pending_files.pop(user_id, None)
        shutil.rmtree(job_root, ignore_errors=True)
        await safe_edit(status_msg, "🛑 **Cancelled.** Manual job discarded.")
        return "abort"
    if result["timed_out"]:
        await safe_edit(status_msg, f"⏱️ **File {file_idx}/{total_files} stalled for over {ENGINE_STALL_TIMEOUT // 60} min — killed.**\n"
                                    f"**Last engine output:**\n```\n{(result['tail'] or 'none')[-800:]}\n```")
        active_jobs.pop(user_id, None)
        return "abort"
    if result["returncode"] != 0 or not os.path.exists(texts_path):
        await safe_edit(status_msg, f"❌ **Engine exited with error on file {file_idx}/{total_files}** "
                                    f"(code {result['returncode']}):\n```\n{(result['tail'] or 'no output')[-800:]}\n```")
        active_jobs.pop(user_id, None)
        return "abort"

    with open(texts_path, encoding="utf-8") as f:
        data = json.load(f)
    expected = {b["id"]: b["text"] for p in data["pages"] for b in p["blocks"]}
    if not expected:
        await client.send_message(source_message.chat.id,
                                  f"⚠️ File {file_idx}/{total_files} (`{base}`): no text found, skipped.")
        return "skip"
    note = comic_report_note(report)
    if not mj.get("batch"):
        json_path = os.path.join(job_root, f"{base} - translate.json")
        shutil.copy(texts_path, json_path)
        await client.send_document(
            source_message.chat.id, document=json_path,
            caption=(f"📝 **File {file_idx}/{total_files} · Pass 1 done**\n"
                     f"🖼 Pages: `{total_images}` · 🔤 Text blocks: `{len(expected)}`{note}\n\n"
                     f"1️⃣ Give this JSON to your chat model (the instructions are inside it).\n"
                     f"2️⃣ Send the translated JSON back here as a file.")
        )
    # (batch mode: nothing is sent per file - one combined JSON is sent after the last file)
    mj["files"][file_idx] = {
        "source_message": source_message, "input_dir": input_dir, "state_dir": state_dir,
        "total_images": total_images, "json": data, "expected": expected, "tr": {}, "status": "waiting",
        "name": base, "ocr_note": note,
    }
    return "ok"

async def handle_manual_json(client, message: Message, user_id: int, mj):
    """The user sent a (translated) JSON while a manual job is waiting."""
    job_root = mj["job_root"]
    path = os.path.join(job_root, f"incoming_{secrets.token_hex(3)}.json")
    await message.download(file_name=path)
    try:
        with open(path, "rb") as f:
            raw = f.read().decode("utf-8-sig", errors="replace")
    finally:
        try:
            os.remove(path)
        except Exception:
            pass
    header, trs, note = load_translations_text(raw)
    if not trs:
        await message.reply_text(
            "❌ Couldn't find any translated blocks in that file (" + (note or "no `translation` fields") + ").\n"
            "Send the JSON your chat model returned - same structure, `translation` filled in.")
        return
    if mj.get("batch"):
        await handle_manual_batch_json(client, message, user_id, mj, header, trs, note)
        return
    idx = pick_manual_file(mj, header, trs)
    if idx == "stale":
        await message.reply_text("❌ That JSON belongs to an older job (token mismatch). "
                                 "Use the JSON file from the current job, or `/cancel` and start again.")
        return
    if idx is None:
        await message.reply_text("❌ Couldn't tell which file this JSON belongs to (block ids don't match). "
                                 "Make sure the model kept every `id` and the `job` header unchanged.")
        return
    entry = mj["files"][idx]
    if entry["status"] == "done":
        await message.reply_text(f"ℹ️ File {idx} is already finished and was sent.")
        return
    if entry["status"] == "rendering":
        await message.reply_text(f"⏳ File {idx} is rendering right now - wait for it to finish.")
        return
    added = 0
    for bid, text in trs.items():
        text = text.strip()
        if bid in entry["expected"] and text:
            if entry["tr"].get(bid) != text:
                added += 1
            entry["tr"][bid] = text
    if not added:
        await message.reply_text(f"❌ No new translated blocks for file {idx} in that JSON "
                                 f"(empty `translation` fields, or ids don't match).")
        return
    missing = manual_missing(entry)
    total = len(entry["expected"])
    extra = f"\n⚠️ {note}." if note else ""
    if missing:
        await message.reply_text(
            f"📥 File {idx}: got **{added}** translation(s) - **{total - len(missing)}/{total}** blocks done, "
            f"**{len(missing)}** missing.{extra}\n\n"
            f"Send another JSON with the rest, or render now (missing blocks keep their original text).",
            reply_markup=kb_manual_missing(idx, len(missing)))
        return
    status = await message.reply_text(f"📥 File {idx}: all **{total}** blocks translated.{extra}\n🖌 Starting pass 2...")
    run_job(manual_render_file(client, user_id, idx, status), status, user_id)

async def manual_render_file(client, user_id, idx, status_msg):
    """Pass 2 for one file: clean + render the user's translations, then send the result."""
    mj = manual_jobs.get(user_id)
    entry = mj["files"].get(idx) if mj else None
    if not entry:
        await safe_edit(status_msg, "❌ No manual job found. Start again with `/translate`.")
        return
    async with mj["lock"]:
        if entry["status"] == "done":
            return
        entry["status"] = "rendering"
        active_jobs[user_id] = {"cancel": False, "status_msg": status_msg}
        job_root, total_files, total_images = mj["job_root"], mj["total_files"], entry["total_images"]
        finished = False
        label = "Manual · Pass 2 (render)"
        try:
            cfg = get_user_config(user_id)
            if sanitize_cfg_values(cfg):
                await save_user_config(user_id)
            out_dir = os.path.join(job_root, "translated", f"file_{idx:03d}")
            shutil.rmtree(out_dir, ignore_errors=True)
            os.makedirs(out_dir, exist_ok=True)
            tr_path = os.path.join(job_root, f"translations_{idx:03d}.json")
            with open(tr_path, "w", encoding="utf-8") as f:
                json.dump(entry["tr"], f, ensure_ascii=False)
            await safe_edit(status_msg, build_status_text(label, "🛠 Preparing engine", idx, total_files, 0, total_images, 30),
                            reply_markup=kb_cancel_only())
            setup_err = await ensure_comic_engine()
            if setup_err:
                await safe_edit(status_msg, f"❌ **Comic-Translate setup failed:**\n```\n{setup_err[-900:]}\n```")
                return
            cmd, env, report, err = build_comic_command(
                cfg, entry["input_dir"], out_dir, job_root, idx, "", mode="render",
                state_dir=entry["state_dir"], translations=tr_path, total_files=total_files)
            if err:
                await safe_edit(status_msg, f"❌ **Comic-Translate config problem:** {err}")
                return
            result = await run_engine_subprocess(
                cmd, env, status_msg, progress_dir=out_dir, total_images=total_images, mode_label=label,
                stage_label="🖌 Cleaning + rendering", file_idx=idx, total_files=total_files,
                cancel_check=lambda: (active_jobs.get(user_id) or {}).get("cancel", False), base_pct=40, pct_span=50)
            if result["cancelled"]:
                await safe_edit(status_msg, "🛑 **Render cancelled.** Your translations are kept - tap render again "
                                            "or send the JSON again. `/cancel` discards the job.",
                                reply_markup=kb_manual_missing(idx, len(manual_missing(entry))))
                return
            if result["timed_out"]:
                await safe_edit(status_msg, f"⏱️ **Render stalled for over {ENGINE_STALL_TIMEOUT // 60} min — killed.**\n"
                                            f"```\n{(result['tail'] or 'none')[-800:]}\n```\nSend the JSON again to retry.")
                return
            if result["returncode"] != 0:
                await safe_edit(status_msg, f"❌ **Engine exited with error on file {idx}/{total_files}** "
                                            f"(code {result['returncode']}):\n```\n{(result['tail'] or 'no output')[-800:]}\n```\n"
                                            f"Send the JSON again to retry.")
                return
            if not [f for f in os.listdir(out_dir) if f.lower().endswith(IMAGE_EXTS)]:
                await safe_edit(status_msg, f"❌ **File {idx}/{total_files} produced no output.**\n"
                                            f"```\n{(result['tail'] or 'none')[-500:]}\n```")
                return
            await safe_edit(status_msg, build_status_text(label, "📦 Packaging output", idx, total_files, total_images, total_images, 95))
            n_missing = len(manual_missing(entry))
            ct_note = comic_report_note(report)
            if n_missing:
                ct_note += f"\n⚠️ {n_missing} block(s) had no translation and were left as original"
            await deliver_output(client, cfg, entry["source_message"], idx, total_files, out_dir, job_root,
                                 total_images, ct_note)
            entry["status"] = "done"
            finished = True
        except Exception as e:
            await safe_edit(status_msg, f"❌ **Render failed:** `{type(e).__name__}: {e}`\nSend the JSON again to retry.")
            return
        finally:
            active_jobs.pop(user_id, None)
            if not finished and entry["status"] == "rendering":
                entry["status"] = "waiting"
    left = [i for i, e in mj["files"].items() if e["status"] != "done"]
    if not left:
        manual_jobs.pop(user_id, None)
        shutil.rmtree(job_root, ignore_errors=True)
        await safe_edit(status_msg, f"✅ **All {len(mj['files'])} file(s) translated and sent!**")
    elif mj.get("batch"):
        await safe_edit(status_msg, f"✅ File {idx} done and sent. {len(left)} more file(s) to render...")
    else:
        await safe_edit(status_msg, f"✅ File {idx} done. Still waiting for the translated JSON of file(s): "
                                    + ", ".join(str(i) for i in sorted(left)))

async def manual_send_missing(client, query, user_id, idx):
    mj = manual_jobs.get(user_id)
    entry = mj["files"].get(idx) if mj else None
    if not entry:
        await safe_answer(query, "No manual job found.", show_alert=True)
        return
    missing = build_missing_json(entry)
    if not missing["pages"]:
        await safe_answer(query, "Nothing is missing.", show_alert=True)
        return
    base = _manual_base_name(entry["source_message"], idx)
    path = os.path.join(mj["job_root"], f"{base} - missing blocks.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(missing, f, ensure_ascii=False, indent=1)
    n = sum(len(p["blocks"]) for p in missing["pages"])
    await client.send_document(query.message.chat.id, document=path,
                               caption=f"📄 File {idx}: the {n} block(s) still missing. Translate it and send it back - "
                                       f"it is merged with what you already sent.")

# ---------- Manual batch mode: ALL chapters in ONE json ----------
BATCH_NOTE = (
    "\n\nBATCH FILE: this JSON holds several chapters inside \"chapters\" (each one has its own \"file\", \"name\" and \"pages\"). "
    "Translate EVERY chapter of this one file. Keep the \"chapters\" structure, every \"file\" number, \"name\", page and block \"id\" "
    "exactly as they are, and return the COMPLETE JSON. The chapters are in reading order - use the earlier chapters as context "
    "for names, tone and flow in the later ones."
)

def _batch_header(mj):
    files = sorted(mj["files"])
    return {"token": mj["token"], "batch": True, "total_files": mj["total_files"],
            "files": [{"file": i, "name": mj["files"][i].get("name") or f"file_{i:03d}"} for i in files]}

def build_batch_json(mj):
    files = sorted(mj["files"])
    first = mj["files"][files[0]]["json"]
    return {
        "instructions": (first.get("instructions") or "") + BATCH_NOTE,
        "job": _batch_header(mj),
        "chapters": [{"file": i, "name": mj["files"][i].get("name") or f"file_{i:03d}",
                      "pages": mj["files"][i]["json"]["pages"]} for i in files],
    }

async def send_batch_json(client, chat_id, mj):
    data = build_batch_json(mj)
    path = os.path.join(mj["job_root"], f"All {len(mj['files'])} chapters - translate.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    pages = sum(e["total_images"] for e in mj["files"].values())
    blocks = sum(len(e["expected"]) for e in mj["files"].values())
    notes = "".join(f"\n• File {i}: {e['ocr_note'].strip().lstrip('⚠️ ').strip()}"
                    for i, e in sorted(mj["files"].items()) if e.get("ocr_note"))
    await client.send_document(
        chat_id, document=path,
        caption=(f"📚 **Batch · Pass 1 done**\n"
                 f"📖 Chapters: `{len(mj['files'])}` · 🖼 Pages: `{pages}` · 🔤 Text blocks: `{blocks}`"
                 f"{(chr(10) + '⚠️ OCR notes:' + notes) if notes else ''}\n\n"
                 f"1️⃣ Give this ONE JSON to your chat model (the instructions are inside it).\n"
                 f"2️⃣ Send the translated JSON back here as a file."))

def apply_batch_translations(mj, trs):
    """Hand every translated block to the chapter it belongs to (block ids are unique across files). -> blocks added/changed."""
    added = 0
    for entry in mj["files"].values():
        if entry["status"] in ("done", "rendering"):
            continue
        for bid, text in trs.items():
            if bid in entry["expected"]:
                text = (text or "").strip()
                if text:
                    if entry["tr"].get(bid) != text:
                        added += 1
                    entry["tr"][bid] = text
    return added

def batch_missing_total(mj):
    return sum(len(manual_missing(e)) for e in mj["files"].values() if e["status"] != "done")

def build_batch_missing_json(mj):
    chapters = []
    for idx in sorted(mj["files"]):
        e = mj["files"][idx]
        if e["status"] == "done":
            continue
        pages = build_missing_json(e)["pages"]
        if pages:
            chapters.append({"file": idx, "name": e.get("name") or f"file_{idx:03d}", "pages": pages})
    first = mj["files"][sorted(mj["files"])[0]]["json"]
    return {"instructions": (first.get("instructions") or "") + BATCH_NOTE, "job": _batch_header(mj), "chapters": chapters}

def kb_batch_missing(n_missing):
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(f"▶️ Render all now ({n_missing} stay original)", callback_data="mrenderall")],
        [InlineKeyboardButton("📄 Get JSON of the missing blocks", callback_data="mmissingall")],
    ])

def batch_progress_text(mj, limit=25):
    lines = []
    for n, idx in enumerate(sorted(mj["files"])):
        e = mj["files"][idx]
        total = len(e["expected"])
        have = total if e["status"] == "done" else total - len(manual_missing(e))
        icon = "✅" if have == total else "⏳"
        if n < limit:
            lines.append(f"{icon} File {idx} · {e.get('name') or ''}: {have}/{total}")
    if len(mj["files"]) > limit:
        lines.append(f"... +{len(mj['files']) - limit} more file(s)")
    return "\n".join(lines)

async def handle_manual_batch_json(client, message, user_id, mj, header, trs, note):
    """The user sent a translated JSON while a batch (all chapters in 1 JSON) job is waiting."""
    if isinstance(header, dict) and header.get("token") and header.get("token") != mj["token"]:
        await message.reply_text("❌ That JSON belongs to an older job (token mismatch). "
                                 "Use the JSON file from the current job, or `/cancel` and start again.")
        return
    if any(e["status"] == "rendering" for e in mj["files"].values()):
        await message.reply_text("⏳ The chapters are rendering right now - wait for them to finish.")
        return
    if not any(bid in e["expected"] for e in mj["files"].values() for bid in trs):
        await message.reply_text("❌ None of the block ids in that file belong to this job. "
                                 "Make sure the model kept every `id` and the `job` header unchanged.")
        return
    added = apply_batch_translations(mj, trs)
    if not added:
        await message.reply_text("❌ No new translated blocks in that JSON (empty `translation` fields, "
                                 "or those chapters were already sent).")
        return
    missing = batch_missing_total(mj)
    total = sum(len(e["expected"]) for e in mj["files"].values() if e["status"] != "done")
    extra = f"\n⚠️ {note}." if note else ""
    if missing:
        await message.reply_text(
            f"📥 Batch: got **{added}** translation(s) - **{total - missing}/{total}** blocks done, "
            f"**{missing}** missing.{extra}\n\n{batch_progress_text(mj)}\n\n"
            f"Send another JSON with the rest, or render now (missing blocks keep their original text).",
            reply_markup=kb_batch_missing(missing))
        return
    n_files = sum(1 for e in mj["files"].values() if e["status"] != "done")
    status = await message.reply_text(f"📥 Batch: all **{total}** blocks translated.{extra}\n"
                                      f"🖌 Starting pass 2 for {n_files} file(s)...")
    run_job(manual_render_batch(client, user_id, status), status, user_id)

async def manual_render_batch(client, user_id, status_msg):
    """Pass 2 for every chapter of the batch, one after the other (each one is sent as soon as it is rendered)."""
    mj = manual_jobs.get(user_id)
    if not mj:
        await safe_edit(status_msg, "❌ No manual job found. Start again with `/translate`.")
        return
    for idx in sorted(mj["files"]):
        entry = mj["files"][idx]
        if entry["status"] == "done":
            continue
        await manual_render_file(client, user_id, idx, status_msg)
        if entry["status"] != "done":      # failed / cancelled: stop here, keep everything, let the user retry
            left = [i for i, e in mj["files"].items() if e["status"] != "done"]
            await client.send_message(
                status_msg.chat.id,
                f"⚠️ Batch stopped at file {idx} ({len(left)} file(s) not finished). Your translations are kept - "
                f"tap below to continue, or `/cancel` to discard the job.",
                reply_markup=kb_batch_missing(batch_missing_total(mj)))
            return

async def manual_send_missing_all(client, query, user_id):
    mj = manual_jobs.get(user_id)
    if not mj or not mj.get("batch"):
        await safe_answer(query, "No manual job found.", show_alert=True)
        return
    missing = build_batch_missing_json(mj)
    if not missing["chapters"]:
        await safe_answer(query, "Nothing is missing.", show_alert=True)
        return
    path = os.path.join(mj["job_root"], "All chapters - missing blocks.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(missing, f, ensure_ascii=False, indent=1)
    n = sum(len(p["blocks"]) for c in missing["chapters"] for p in c["pages"])
    await client.send_document(query.message.chat.id, document=path,
                               caption=f"📄 The {n} block(s) still missing (in {len(missing['chapters'])} chapter(s)). "
                                       f"Translate it and send it back - it is merged with what you already sent.")

async def handle_job_cancelled(client, status_msg, user_id, translated_dir, file_idx=None, total_files=None, ordered_map=None):
    paused_jobs[user_id] = {
        "translated_dir": translated_dir,
        "stopped_at_file": file_idx,
        "total_files": total_files,
    }
    active_jobs.pop(user_id, None)
    await safe_edit(status_msg, 
        "🛑 **Translation stopped.**\nProgress so far has been saved.\nWhat would you like to do?",
        reply_markup=kb_resume_options()
    )

async def resume_manga_pipeline(client, status_msg, user_id):
    await execute_manga_pipeline(client, status_msg, user_id)

async def send_partial_results(client, status_msg, user_id):
    state = paused_jobs.get(user_id)
    if not state:
        await safe_edit(status_msg, "❌ No paused job data found.")
        return
    translated_dir = state["translated_dir"]
    if os.path.exists(translated_dir) and os.listdir(translated_dir):
        archive_base = translated_dir + "_partial"
        shutil.make_archive(archive_base, "zip", translated_dir)
        await client.send_document(
            status_msg.chat.id,
            document=f"{archive_base}.zip",
            caption="📤 Partial translated files (progress so far)."
        )
        os.remove(f"{archive_base}.zip")
    else:
        await safe_edit(status_msg, "⚠️ No translated files available yet.")
    paused_jobs.pop(user_id, None)
    pending_files.pop(user_id, None)

if __name__ == "__main__":
    app.run()
