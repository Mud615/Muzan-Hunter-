import os

# On CPU-only runners (e.g. GitHub Actions hosted runners, typically 2-4
# vCPUs), torch/OpenBLAS/MKL/Paddle each default to spawning as many threads
# as there are visible cores. When several of these libraries are active in
# the same process (as they are during OCR: torch for the VLM, Paddle for
# YOLO), this causes severe thread oversubscription/contention that can make
# a single model.generate() call appear to hang indefinitely, even though
# nothing is actually deadlocked - it's just extreme scheduling thrash.
# Capping thread counts up front (before torch/paddle are imported anywhere,
# including in the main.py subprocess this script launches, which inherits
# this environment) avoids that failure mode. Override via env if a given
# deployment has more cores to spare.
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
import shutil
import zipfile
import asyncio
import subprocess
import io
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

PROVIDERS = ["Google", "OpenAI", "Anthropic", "SpaceXAI", "Meta Model", "DeepSeek", "Z.ai", "Moonshot AI",
             "Xiaomi MiMo", "QwenCloud", "OpenCode", "OpenRouter", "OpenAI-Compatible"]
# Old provider names saved in user_settings.json -> new names (auto-migrated in get_user_config)
PROVIDER_RENAMES = {"Gemini": "Google", "xAI": "SpaceXAI"}
# Env vars MangaTranslator reads the API key from, per provider (same table as the Colab notebook)
PROVIDER_KEY_ENVS = {
    "Google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "SpaceXAI": ("SPACEXAI_API_KEY", "XAI_API_KEY"),
    "Meta Model": ("META_MODEL_API_KEY",), "Moonshot AI": ("MOONSHOT_API_KEY",),
    "Xiaomi MiMo": ("MIMO_API_KEY",), "Z.ai": ("ZAI_API_KEY",),
}
def provider_key_envs(provider):
    return PROVIDER_KEY_ENVS.get(provider, (provider.upper().replace("-", "_").replace(" ", "_") + "_API_KEY",))
def apply_provider_key_env(env, cfg):
    """Export cfg['api_key'] under every env var name the selected provider's SDK may read."""
    key = (cfg.get("api_key") or "").strip()
    if key:
        for n in provider_key_envs(cfg.get("provider", "")):
            env[n] = key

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
        
        # Prompts
        "system_prompt_name": DEFAULT_SYSTEM_PROMPT_NAME,
        "system_prompt_text": DEFAULT_SYSTEM_PROMPT_TEXT,
        "user_prompt_name": DEFAULT_USER_PROMPT_NAME,
        "user_prompt_text": DEFAULT_USER_PROMPT_TEXT,


        # UI Modifiable Flags (Appearance, Detect)
        "min_font_size": None, "max_font_size": None, "auto_vertical_text": None,
        "line_spacing_mult": None,
        "use_ligatures": None, "hyphenate_before_scaling": None,
        "hyphenation_min_word_length": None, "badness_exponent": None, "padding_pixels": None,
        "supersampling_factor": None, "detach_trailing_punctuation": None,
        "confidence": None, "conjoined_confidence": None, "panel_confidence": None,
        "seg_model": None, "conjoined_detection": None,
        "ocr_method": None, "osb_enabled": True,

        # ALL OTHER main.py flags mapped for JSON Import/Export
        "temperature": None, "top_p": None, "top_k": None, "max_tokens": None,
        "translation_mode": None, "reasoning_effort": None, "effort": None, 
        "verbosity": None, "reading_direction": None, "enable_web_search": None,
        "enable_code_execution": None, "use_custom_sampling": None, "media_resolution": None,
        "media_resolution_bubbles": None, "media_resolution_context": None, "image_detail": None,
        "send_full_page_context": None, "parallel_requests": None, "batch_parallel_within_pages": None,
        "batch_previous_context_images": None, "batch_previous_context_texts": None,
        "retry_failed_once": None, "overlap_llm_with_inpaint": None,
        "use_otsu_threshold": None, "thresholding_value": None, "roi_shrink_px": None, 
        "inpaint_colored_bubbles": None, "whiteout_conjoined_bubbles": None,
        "resize_method": None, "image_upscale_mode": None, "image_upscale_factor": None,
        "auto_scale": None, "jpeg_quality": None, "png_compression": None,
        "bubble_min_side_pixels": None, "context_image_max_side_pixels": None,
        "verbose": None, "cpu": None, "cleaning_only": None, "upscaling_only": None, "test_mode": None,
        "osb_inpainting_method": None, "osb_inpainting_backend": None, "osb_inpainting_steps": None,
        "osb_sdnq_quant": None, "osb_sdnq_low_vram": None,
        "osb_sdcpp_cache_mode": None, "osb_sdcpp_diffusion_quant": None, "osb_sdcpp_text_encoder_quant": None,
        "osb_upscale_small_crops": None, "osb_group_inpainting_regions": None,
        "osb_preserve_art": None, "osb_luminance_correction": None, "osb_kontext_residual_threshold": None,
        "osb_seed": None, "osb_max_font_size": None, "osb_min_font_size": None, "osb_use_ligatures": None,
        "osb_outline_ratio": None, "osb_line_spacing_mult": None, "osb_padding_pixels": None,
        "osb_auto_vertical_text": None, "osb_vertical_line_spacing_mult": None, "osb_vertical_font_size_mult": None,
        "osb_bbox_expansion_width": None, "osb_bbox_expansion_height": None,
        "osb_render_expansion_narrow": None, "osb_render_expansion_tiny": None,
        "osb_render_expansion_aspect_threshold": None, "osb_render_expansion_area_threshold": None,
        "osb_text_box_proximity_ratio": None, "osb_confidence": None,
        "osb_caption_boxes_only": None, "osb_recover_missed_text": None, "osb_filter_false_positives": None,
        "osb_follow_tilt": None, "osb_min_area_ignore_ratio": None, "osb_min_side_pixels": None,

        # ---- New in the updated MangaTranslator ----
        "service_tier": None, "opencode_tier": None, "ocr_correction": None, "ero_doujinshi_mode": None,
        "force_cache_translations": None, "batch_terminology_memory": None, "batch_glossary_file": None,
        "image_upscale_model": None, "text_segmentation": None, "use_panel_sorting": None,
        "scale_threshold_to_background": None, "split_long_strips": None, "core_output_format": None,
        "auto_font_size": None, "auto_font_size_scale": None,
        "vertical_line_spacing_mult": None, "vertical_font_size_mult": None, "hf_cache": None,

        # ---- Engine selector + Comic-Translate (CPU) settings ----
        "engine": "manga",   # "manga" = MangaTranslator (original) | "comic" = Comic-Translate (ONNX/CPU)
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
        if cfg.get("provider") in PROVIDER_RENAMES:
            cfg["provider"] = PROVIDER_RENAMES[cfg["provider"]]
            _save_all_settings(user_settings)
        missing = {k: v for k, v in defaults.items() if k not in cfg}
        if missing:
            cfg.update(missing)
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
    comic = cfg is not None and cfg.get("engine") == "comic"
    eng_name = "Comic-Translate (CPU)" if comic else "MangaTranslator"
    rows = [
        [InlineKeyboardButton(f"🔧 Engine: {eng_name}", callback_data="menu_engine")],
        [InlineKeyboardButton("📚 Content Type", callback_data="menu_content_type")],
        [InlineKeyboardButton("🌐 Language Settings", callback_data="menu_lang")],
        [InlineKeyboardButton("🔡 Font Track", callback_data="menu_font")],
    ]
    if comic:
        rows.append([InlineKeyboardButton("🅲 Comic-Translate Settings", callback_data="xf_group_ct")])
    else:
        rows.append([InlineKeyboardButton("🎨 Appearance", callback_data="menu_appearance")])
        if cfg is not None and cfg.get("content_type") != "novel":
            rows.append([InlineKeyboardButton("🎯 Detection Settings", callback_data="menu_detection")])
        rows += [
            [InlineKeyboardButton("🧠 Generation Settings", callback_data="xf_group_generation")],
            [InlineKeyboardButton("🧹 Cleaning & Upscaling", callback_data="xf_group_cleaning")],
            [InlineKeyboardButton("🔤 Rendering", callback_data="xf_group_rendering")],
            [InlineKeyboardButton("⚙️ Batch & Performance", callback_data="xf_group_batch")],
        ]
        if cfg is not None and cfg.get("osb_enabled", True):
            rows.append([InlineKeyboardButton("🫧 OSB Tuning", callback_data="xf_group_osb")])
    rows += [
        [InlineKeyboardButton("⚙️ Provider & API", callback_data="menu_api")],
        [InlineKeyboardButton("📝 Prompt Library", callback_data="menu_prompt")],
        [InlineKeyboardButton("📦 Output Format", callback_data="menu_output")],
        [InlineKeyboardButton("💾 Backup (Import/Export JSON)", callback_data="menu_backup")],
    ]
    return InlineKeyboardMarkup(rows)

def kb_engine_menu(cfg):
    comic = cfg.get("engine") == "comic"
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(f"{'' if comic else '✅ '}MangaTranslator (original)", callback_data="engset_manga")],
        [InlineKeyboardButton(f"{'✅ ' if comic else ''}Comic-Translate (CPU / ONNX)", callback_data="engset_comic")],
        [InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")],
    ])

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

def kb_appearance_menu(cfg):
    rows = [
        [InlineKeyboardButton("🔡 Font & Sizing", callback_data="menu_appear_font")],
        [InlineKeyboardButton("📐 Layout & Quality", callback_data="menu_appear_layout")],
        [InlineKeyboardButton("♻️ Reset All to Original/Default", callback_data="appear_reset_all")],
        [InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")],
    ]
    return InlineKeyboardMarkup(rows)

def _appear_val_label(cfg, field, default_display):
    v = cfg.get(field)
    return f"Original/Default ({default_display})" if v is None else str(v)

def kb_appear_font_menu(cfg):
    min_fs = _appear_val_label(cfg, "min_font_size", "8")
    max_fs = _appear_val_label(cfg, "max_font_size", "32")
    ls_mult = _appear_val_label(cfg, "line_spacing_mult", "1.0")
    lig = cfg.get("use_ligatures")
    lig_label = "Original/Default (Off)" if lig is None else ("✅ On" if lig else "❌ Off")
    avt = cfg.get("auto_vertical_text")
    avt_label = "Original/Default (On)" if avt is None else ("✅ On" if avt else "❌ Off")

    rows = [
        [InlineKeyboardButton(f"🔡 Min Font Size (px): {min_fs}", callback_data="appear_field_min_font_size")],
        [InlineKeyboardButton(f"🔠 Max Font Size (px): {max_fs}", callback_data="appear_field_max_font_size")],
        [InlineKeyboardButton(f"📏 Line Spacing: {ls_mult}", callback_data="appear_field_line_spacing_mult")],
        [InlineKeyboardButton(f"🔗 Ligatures: {lig_label}", callback_data="appear_bool_use_ligatures")],
        [InlineKeyboardButton(f"↕️ Auto-Vertical Text: {avt_label}", callback_data="appear_bool_auto_vertical_text")],
        [InlineKeyboardButton("🔙 Back", callback_data="menu_appearance")],
    ]
    return InlineKeyboardMarkup(rows)

def kb_appear_layout_menu(cfg):
    padding = _appear_val_label(cfg, "padding_pixels", "4.0")
    supersample = _appear_val_label(cfg, "supersampling_factor", "4")
    badness = _appear_val_label(cfg, "badness_exponent", "3.0")
    hyphen_len = _appear_val_label(cfg, "hyphenation_min_word_length", "8")
    hyph_scale = cfg.get("hyphenate_before_scaling")
    hyph_scale_label = "Original/Default (On)" if hyph_scale is None else ("✅ On" if hyph_scale else "❌ Off")
    detach_punct = cfg.get("detach_trailing_punctuation")
    detach_punct_label = "Original/Default (On)" if detach_punct is None else ("✅ On" if detach_punct else "❌ Off")

    rows = [
        [InlineKeyboardButton(f"📦 Bubble Padding (px): {padding}", callback_data="appear_field_padding_pixels")],
        [InlineKeyboardButton(f"✨ Supersampling (1-4): {supersample}", callback_data="appear_field_supersampling_factor")],
        [InlineKeyboardButton(f"📊 Line Badness Exponent: {badness}", callback_data="appear_field_badness_exponent")],
        [InlineKeyboardButton(f"🔤 Hyphenation Min Word Length: {hyphen_len}", callback_data="appear_field_hyphenation_min_word_length")],
        [InlineKeyboardButton(f"✂️ Hyphenate Before Scaling: {hyph_scale_label}", callback_data="appear_bool_hyphenate_before_scaling")],
        [InlineKeyboardButton(f"❗ Detach Trailing Punctuation: {detach_punct_label}", callback_data="appear_bool_detach_trailing_punctuation")],
        [InlineKeyboardButton("🔙 Back", callback_data="menu_appearance")],
    ]
    return InlineKeyboardMarkup(rows)

APPEAR_BOOL_LABELS = {
    "use_ligatures": ("Ligatures", "menu_appear_font"),
    "auto_vertical_text": ("Auto-Vertical Text", "menu_appear_font"),
    "subpixel_rendering": ("Subpixel Rendering", "menu_appear_layout"),
    "hyphenate_before_scaling": ("Hyphenate Before Scaling", "menu_appear_layout"),
    "detach_trailing_punctuation": ("Detach Trailing Punctuation", "menu_appear_layout"),
    "match_original_style": ("Copy Original Text Style", "menu_appearance"),
    "detect_glow": ("Detect Glow/Halo", "menu_appearance"),
}

# Extra explanation shown above the On/Off keyboard for settings whose effect is
# not obvious from the name alone.
APPEAR_BOOL_HINTS = {
    "match_original_style": (
        "Reads the original text's colour and font size from the page — "
        "speech bubbles and outside text both — then renders the "
        "translation in that same style, fitted to the original "
        "bubble/region size.\n\n"
        "Anything that can't be measured cleanly falls back to the normal "
        "settings, so a page never breaks because of this."
    ),
    "detect_glow": (
        "Checks whether the original text had a soft glow/halo around it "
        "(e.g. a coloured blur behind title-card lettering) and, if so, "
        "reproduces that glow's colour and size behind the translation.\n\n"
        "This is separate from the fixed Outline Width setting: outline "
        "always draws the same hard-edged stroke everywhere, while this "
        "only draws a halo where the original page actually had one, and "
        "matches its colour automatically."
    ),
}

def kb_appear_bool_select(cfg, field):
    val = cfg.get(field)
    def mark(v): return "✅ " if val == v else ""
    _, back_target = APPEAR_BOOL_LABELS.get(field, ("Setting", "menu_appearance"))
    rows = [
        [InlineKeyboardButton(f"{mark(True)}On", callback_data=f"appearboolset_{field}_on")],
        [InlineKeyboardButton(f"{mark(False)}Off", callback_data=f"appearboolset_{field}_off")],
        [InlineKeyboardButton(f"{'✅ ' if val is None else ''}Original/Default", callback_data=f"appearboolset_{field}_default")],
        [InlineKeyboardButton("🔙 Back", callback_data=back_target)],
    ]
    return InlineKeyboardMarkup(rows)

FONT_HINTING_OPTIONS = ["none", "slight", "normal", "full"]

def kb_font_hinting_select(cfg):
    current = cfg.get("font_hinting")
    rows = []
    for opt in FONT_HINTING_OPTIONS:
        mark = "✅ " if current == opt else ""
        rows.append([InlineKeyboardButton(f"{mark}{opt}", callback_data=f"hintingset_{opt}")])
    rows.append([InlineKeyboardButton(f"{'✅ ' if current is None else ''}Original/Default (none)", callback_data="hintingset_default")])
    rows.append([InlineKeyboardButton("🔙 Back", callback_data="menu_appear_font")])
    return InlineKeyboardMarkup(rows)

# ================= Detection Settings Keyboards (YOLO/OCR) =================
SEG_MODEL_OPTIONS = ["rfdetr", "sam2", "sam3"]
OCR_METHOD_OPTIONS = ["LLM", "baberu-ocr", "hayai-ocr-v2.5-nova", "manga-ocr", "paddleocr-vl-1.6"]
OCR_METHOD_LABELS = {
    "LLM": "LLM (vision model)",
    "baberu-ocr": "Baberu OCR (local)",
    "hayai-ocr-v2.5-nova": "Hayai OCR v2.5 Nova (local)",
    "manga-ocr": "manga-ocr (Japanese only)",
    "paddleocr-vl-1.6": "PaddleOCR-VL 1.6 (VLM, slow on CPU)",
}
OSB_INPAINTING_METHODS = ["fibo2_edit_turbo", "flux3_klein", "qwen_image_2_1_turbo", "flux_klein_9b",
                          "flux_klein_4b", "flux_kontext", "opencv", "none"]
TRANSLATION_MODE_OPTIONS = ["one-step", "two-step"]

# ================= Value Validation (prevents invalid CLI args reaching main.py) =================
# Mirrors the argparse `choices=[...]` in MangaTranslator/main.py. Any cfg value that
# isn't in these sets (e.g. from a hand-edited or stale imported JSON file) gets
# reset to None (= engine default) instead of being passed to the CLI and crashing
# the whole job with "invalid choice: '...'".
VALID_CHOICES = {
    "translation_mode": set(TRANSLATION_MODE_OPTIONS),
    "seg_model": set(SEG_MODEL_OPTIONS),
    "ocr_method": set(OCR_METHOD_OPTIONS),
    "reading_direction": {"rtl", "ltr"},
    "reasoning_effort": {"max", "xhigh", "high", "medium", "low", "minimal", "none"},
    "effort": {"max", "xhigh", "high", "medium", "low"},
    "verbosity": {"high", "medium", "low"},
    "media_resolution": {"auto", "high", "medium", "low"},
    "media_resolution_bubbles": {"auto", "high", "medium", "low"},
    "media_resolution_context": {"auto", "high", "medium", "low"},
    "image_detail": {"auto", "original", "high", "low"},
    "resize_method": {"model", "model_lite", "lanczos", "none"},
    "image_upscale_model": {"model", "model_lite"},
    "service_tier": {"standard", "flex", "priority"},
    "opencode_tier": {"zen", "go", "OpenCode Zen", "OpenCode Go"},
    "core_output_format": {"auto", "png", "jpeg"},
    "image_upscale_mode": {"off", "initial", "final"},
    "osb_inpainting_method": set(OSB_INPAINTING_METHODS),
    "osb_inpainting_backend": {"default", "sdnq", "sdcpp"},
    "osb_sdnq_quant": {"default", "8bit", "4bit"},
    "osb_sdcpp_cache_mode": {"spectrum", "step-skip", "none"},
}

def sanitize_cfg_values(cfg):
    """Reset any cfg field to None (engine default) if it holds a value that isn't
    a legal choice for that field's CLI flag. Returns [(field, bad_value), ...] that
    were cleared, so the caller can tell the user exactly what was wrong."""
    cleared = []
    for field, allowed in VALID_CHOICES.items():
        val = cfg.get(field)
        if val is not None and val not in allowed:
            cleared.append((field, val))
            cfg[field] = None
    return cleared

# ================= Extended Settings Registry (auto-derived from main.py argparse) =================
# Every field here mirrors an actual --flag in MangaTranslator/main.py exactly (type, default,
# choices), so values entered through these menus can never desync from what the engine accepts.
FIELD_REGISTRY = {
    'temperature': {'group': 'generation', 'label': '🌡 Temperature', 'vtype': 'val', 'argtype': 'float', 'default': 0.1, 'choices': None, 'hint': '0.0-2.0'},
    'top_p': {'group': 'generation', 'label': '🎯 Top P', 'vtype': 'val', 'argtype': 'float', 'default': 0.95, 'choices': None, 'hint': '0.0-1.0'},
    'top_k': {'group': 'generation', 'label': '🔢 Top K', 'vtype': 'val', 'argtype': 'int', 'default': 1, 'choices': None, 'hint': 'positive integer'},
    'max_tokens': {'group': 'generation', 'label': '📏 Max Tokens', 'vtype': 'val', 'argtype': 'int', 'default': None, 'choices': None, 'hint': '2048-32768'},
    'use_custom_sampling': {'group': 'generation', 'label': '🎛 Custom Sampling', 'vtype': 'bool_invert', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'verbosity': {'group': 'generation', 'label': '💬 Verbosity', 'vtype': 'val', 'argtype': 'str', 'default': 'low', 'choices': ['high', 'medium', 'low'], 'hint': None},
    'reading_direction': {'group': 'generation', 'label': '↔️ Reading Direction', 'vtype': 'val', 'argtype': 'str', 'default': 'rtl', 'choices': ['rtl', 'ltr'], 'hint': None},
    'enable_web_search': {'group': 'generation', 'label': '🌐 Web Search', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'enable_code_execution': {'group': 'generation', 'label': '💻 Code Execution', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'media_resolution': {'group': 'generation', 'label': '🖼 Media Resolution', 'vtype': 'val', 'argtype': 'str', 'default': 'auto', 'choices': ['auto', 'high', 'medium', 'low'], 'hint': None},
    'media_resolution_bubbles': {'group': 'generation', 'label': '🫧 Media Resolution (Bubbles)', 'vtype': 'val', 'argtype': 'str', 'default': 'auto', 'choices': ['auto', 'high', 'medium', 'low'], 'hint': None},
    'media_resolution_context': {'group': 'generation', 'label': '📄 Media Resolution (Context)', 'vtype': 'val', 'argtype': 'str', 'default': 'auto', 'choices': ['auto', 'high', 'medium', 'low'], 'hint': None},
    'image_detail': {'group': 'generation', 'label': '🔍 Image Detail', 'vtype': 'val', 'argtype': 'str', 'default': 'auto', 'choices': ['auto', 'original', 'high', 'low'], 'hint': None},
    'send_full_page_context': {'group': 'generation', 'label': '📃 Send Full Page Context', 'vtype': 'bool_invert', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'inpaint_colored_bubbles': {'group': 'cleaning', 'label': '🎨 Inpaint Colored Bubbles', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'use_otsu_threshold': {'group': 'cleaning', 'label': '⬜ Use Otsu Threshold', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'thresholding_value': {'group': 'cleaning', 'label': '🎚 Thresholding Value', 'vtype': 'val', 'argtype': 'int', 'default': 200, 'choices': None, 'hint': '0-255'},
    'roi_shrink_px': {'group': 'cleaning', 'label': '📐 ROI Shrink (px)', 'vtype': 'val', 'argtype': 'int', 'default': 5, 'choices': None, 'hint': '0-10'},
    'whiteout_conjoined_bubbles': {'group': 'cleaning', 'label': '⬜ Whiteout Conjoined Bubbles', 'vtype': 'bool_invert', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'image_upscale_mode': {'group': 'cleaning', 'label': '⬆️ Image Upscale Mode', 'vtype': 'val', 'argtype': None, 'default': 'off', 'choices': ['off', 'initial', 'final'], 'hint': None},
    'image_upscale_factor': {'group': 'cleaning', 'label': '✖️ Image Upscale Factor', 'vtype': 'val', 'argtype': 'float', 'default': 2.0, 'choices': None, 'hint': '1.0-8.0'},
    'jpeg_quality': {'group': 'cleaning', 'label': '🖼 JPEG Quality', 'vtype': 'val', 'argtype': 'int', 'default': 95, 'choices': None, 'hint': '1-100'},
    'png_compression': {'group': 'cleaning', 'label': '🗜 PNG Compression', 'vtype': 'val', 'argtype': 'int', 'default': 2, 'choices': None, 'hint': '0-6'},
    'auto_scale': {'group': 'cleaning', 'label': '📏 Auto Scale', 'vtype': 'bool_invert', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'bubble_min_side_pixels': {'group': 'cleaning', 'label': '🫧 Bubble Min Side (px)', 'vtype': 'val', 'argtype': 'int', 'default': 128, 'choices': None, 'hint': 'positive integer'},
    'context_image_max_side_pixels': {'group': 'cleaning', 'label': '📄 Context Image Max Side (px)', 'vtype': 'val', 'argtype': 'int', 'default': 1024, 'choices': None, 'hint': 'positive integer'},
    'parallel_requests': {'group': 'batch', 'label': '⚙️ Parallel Requests', 'vtype': 'val', 'argtype': 'int', 'default': 1, 'choices': None, 'hint': '1-20'},
    'batch_parallel_within_pages': {'group': 'batch', 'label': '⚙️ Parallel Within Pages', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'batch_previous_context_images': {'group': 'batch', 'label': '🖼 Previous Context Images', 'vtype': 'val', 'argtype': 'int', 'default': 0, 'choices': None, 'hint': '0-10'},
    'batch_previous_context_texts': {'group': 'batch', 'label': '📝 Previous Context Texts', 'vtype': 'val', 'argtype': 'int', 'default': 3, 'choices': None, 'hint': '0-50'},
    'retry_failed_once': {'group': 'batch', 'label': '🔁 Retry Failed Once', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'overlap_llm_with_inpaint': {'group': 'batch', 'label': '⏱ Overlap LLM With Inpaint', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'verbose': {'group': 'batch', 'label': '🔊 Verbose Logging', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'cpu': {'group': 'batch', 'label': '🖥 Force CPU', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'cleaning_only': {'group': 'batch', 'label': '🧹 Cleaning Only', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'upscaling_only': {'group': 'batch', 'label': '⬆️ Upscaling Only', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'test_mode': {'group': 'batch', 'label': '🧪 Test Mode', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'osb_seed': {'group': 'osb', 'label': '🌱 OSB Seed', 'vtype': 'val', 'argtype': 'int', 'default': 1, 'choices': None, 'hint': 'integer'},
    'osb_max_font_size': {'group': 'osb', 'label': '🔠 OSB Max Font Size (px)', 'vtype': 'val', 'argtype': 'int', 'default': 64, 'choices': None, 'hint': 'positive integer'},
    'osb_min_font_size': {'group': 'osb', 'label': '🔡 OSB Min Font Size (px)', 'vtype': 'val', 'argtype': 'int', 'default': 10, 'choices': None, 'hint': 'positive integer'},
    'osb_use_ligatures': {'group': 'osb', 'label': '🔗 OSB Ligatures', 'vtype': 'bool_true', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'osb_render_expansion_narrow': {'group': 'osb', 'label': '↔️ OSB Render Expansion (Narrow)', 'vtype': 'val', 'argtype': 'float', 'default': 1.0, 'choices': None, 'hint': 'decimal'},
    'osb_render_expansion_tiny': {'group': 'osb', 'label': '🔬 OSB Render Expansion (Tiny)', 'vtype': 'val', 'argtype': 'float', 'default': 1.0, 'choices': None, 'hint': 'decimal'},
    'osb_render_expansion_aspect_threshold': {'group': 'osb', 'label': '📐 OSB Aspect Threshold', 'vtype': 'val', 'argtype': 'float', 'default': 0.4, 'choices': None, 'hint': 'decimal'},
    'osb_render_expansion_area_threshold': {'group': 'osb', 'label': '📐 OSB Area Threshold', 'vtype': 'val', 'argtype': 'float', 'default': 0.005, 'choices': None, 'hint': 'decimal'},
    'osb_text_box_proximity_ratio': {'group': 'osb', 'label': '📏 OSB Text Box Proximity Ratio', 'vtype': 'val', 'argtype': 'float', 'default': 0.02, 'choices': None, 'hint': 'decimal'},
    'osb_min_area_ignore_ratio': {'group': 'osb', 'label': '📐 OSB Min Area Ignore Ratio', 'vtype': 'val', 'argtype': 'float', 'default': 0.0, 'choices': None, 'hint': 'decimal'},
    'osb_min_side_pixels': {'group': 'osb', 'label': '🫧 OSB Min Side (px)', 'vtype': 'val', 'argtype': 'int', 'default': 128, 'choices': None, 'hint': 'positive integer'},
    'reasoning_effort': {'group': 'generation', 'label': '🧠 Reasoning Effort', 'vtype': 'val', 'argtype': 'str', 'default': 'default', 'choices': ['max', 'xhigh', 'high', 'medium', 'low', 'minimal', 'none'], 'hint': None},
    'effort': {'group': 'generation', 'label': '⚡ Effort', 'vtype': 'val', 'argtype': 'str', 'default': 'medium', 'choices': ['max', 'xhigh', 'high', 'medium', 'low'], 'hint': None},
    'service_tier': {'group': 'generation', 'label': '🚦 Service Tier', 'vtype': 'val', 'argtype': 'str', 'default': 'standard', 'choices': ['standard', 'flex', 'priority'], 'hint': None},
    'opencode_tier': {'group': 'generation', 'label': '🧭 OpenCode Tier', 'vtype': 'val', 'argtype': 'str', 'default': 'zen', 'choices': ['zen', 'go', 'OpenCode Zen', 'OpenCode Go'], 'hint': None},
    'ocr_correction': {'group': 'generation', 'label': '🔧 OCR Correction', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'ero_doujinshi_mode': {'group': 'generation', 'label': '🔞 Ero/Doujinshi Mode', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'force_cache_translations': {'group': 'generation', 'label': '🗃 Force Cache Translations', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'batch_terminology_memory': {'group': 'generation', 'label': '🧠 Batch Terminology Memory', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'batch_glossary_file': {'group': 'generation', 'label': '📖 Batch Glossary File (path)', 'vtype': 'val', 'argtype': 'str', 'default': None, 'choices': None, 'hint': 'text path on the server'},
    'resize_method': {'group': 'cleaning', 'label': '↔️ Resize Method', 'vtype': 'val', 'argtype': 'str', 'default': 'model_lite', 'choices': ['model', 'model_lite', 'lanczos', 'none'], 'hint': None},
    'image_upscale_model': {'group': 'cleaning', 'label': '⬆️ Image Upscale Model', 'vtype': 'val', 'argtype': 'str', 'default': 'model_lite', 'choices': ['model', 'model_lite'], 'hint': None},
    'text_segmentation': {'group': 'cleaning', 'label': '✂️ Text Segmentation', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'use_panel_sorting': {'group': 'cleaning', 'label': '🧩 Panel Sorting', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'scale_threshold_to_background': {'group': 'cleaning', 'label': '🎚 Scale Threshold To Background', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'split_long_strips': {'group': 'cleaning', 'label': '📏 Split Long Strips', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'core_output_format': {'group': 'cleaning', 'label': '🖼 Engine Image Format', 'vtype': 'val', 'argtype': 'str', 'default': 'png', 'choices': ['auto', 'png', 'jpeg'], 'hint': None},
    'auto_font_size': {'group': 'rendering', 'label': '🔠 Auto Font Size', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'auto_font_size_scale': {'group': 'rendering', 'label': '📈 Auto Font Size Scale', 'vtype': 'val', 'argtype': 'float', 'default': 1.1, 'choices': None, 'hint': 'decimal, e.g. 1.1'},
    'vertical_line_spacing_mult': {'group': 'rendering', 'label': '↕️ Vertical Line Spacing', 'vtype': 'val', 'argtype': 'float', 'default': 1.0, 'choices': None, 'hint': 'decimal'},
    'vertical_font_size_mult': {'group': 'rendering', 'label': '↕️ Vertical Font Size Mult', 'vtype': 'val', 'argtype': 'float', 'default': 1.0, 'choices': None, 'hint': 'decimal'},
    'hf_cache': {'group': 'batch', 'label': '🤗 HF Cache', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'osb_inpainting_method': {'group': 'osb', 'label': '🎨 OSB Inpainting Method', 'vtype': 'val', 'argtype': 'str', 'default': 'opencv', 'choices': ['fibo2_edit_turbo', 'flux3_klein', 'qwen_image_2_1_turbo', 'flux_klein_9b', 'flux_klein_4b', 'flux_kontext', 'opencv', 'none'], 'hint': None},
    'osb_inpainting_backend': {'group': 'osb', 'label': '⚙️ OSB Inpainting Backend', 'vtype': 'val', 'argtype': 'str', 'default': 'default', 'choices': ['default', 'sdnq', 'sdcpp'], 'hint': None},
    'osb_inpainting_steps': {'group': 'osb', 'label': '🔁 OSB Inpainting Steps (0 = model default)', 'vtype': 'val', 'argtype': 'int', 'default': 0, 'choices': None, 'hint': '0-30'},
    'osb_sdnq_quant': {'group': 'osb', 'label': '🔢 OSB SDNQ Quant', 'vtype': 'val', 'argtype': 'str', 'default': 'default', 'choices': ['default', '8bit', '4bit'], 'hint': None},
    'osb_sdnq_low_vram': {'group': 'osb', 'label': '💾 OSB SDNQ Low VRAM', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'osb_sdcpp_cache_mode': {'group': 'osb', 'label': '💾 OSB SDCPP Cache Mode', 'vtype': 'val', 'argtype': 'str', 'default': 'step-skip', 'choices': ['spectrum', 'step-skip', 'none'], 'hint': None},
    'osb_sdcpp_diffusion_quant': {'group': 'osb', 'label': '🔢 OSB SDCPP Diffusion Quant', 'vtype': 'val', 'argtype': 'str', 'default': 'default', 'choices': None, 'hint': 'e.g. Q4_K_M, Q8_0, INT8-ConvRot'},
    'osb_sdcpp_text_encoder_quant': {'group': 'osb', 'label': '🔢 OSB SDCPP Text Encoder Quant', 'vtype': 'val', 'argtype': 'str', 'default': 'default', 'choices': None, 'hint': 'e.g. Q4_K_XL, Q8_0'},
    'osb_upscale_small_crops': {'group': 'osb', 'label': '⬆️ OSB Upscale Small Crops', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'osb_group_inpainting_regions': {'group': 'osb', 'label': '🧩 OSB Group Inpainting Regions', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'osb_preserve_art': {'group': 'osb', 'label': '🖌 OSB Preserve Art', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'osb_luminance_correction': {'group': 'osb', 'label': '💡 OSB Luminance Correction', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'osb_kontext_residual_threshold': {'group': 'osb', 'label': '🎚 OSB Kontext Residual Threshold', 'vtype': 'val', 'argtype': 'float', 'default': 0.15, 'choices': None, 'hint': 'decimal'},
    'osb_outline_ratio': {'group': 'osb', 'label': '⭕ OSB Outline Ratio', 'vtype': 'val', 'argtype': 'float', 'default': 0.15, 'choices': None, 'hint': 'decimal'},
    'osb_line_spacing_mult': {'group': 'osb', 'label': '📏 OSB Line Spacing', 'vtype': 'val', 'argtype': 'float', 'default': 1.0, 'choices': None, 'hint': 'decimal'},
    'osb_padding_pixels': {'group': 'osb', 'label': '📦 OSB Padding (px)', 'vtype': 'val', 'argtype': 'float', 'default': 4.0, 'choices': None, 'hint': 'decimal'},
    'osb_auto_vertical_text': {'group': 'osb', 'label': '↕️ OSB Auto Vertical Text', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'osb_vertical_line_spacing_mult': {'group': 'osb', 'label': '↕️ OSB Vertical Line Spacing', 'vtype': 'val', 'argtype': 'float', 'default': 1.0, 'choices': None, 'hint': 'decimal'},
    'osb_vertical_font_size_mult': {'group': 'osb', 'label': '↕️ OSB Vertical Font Size', 'vtype': 'val', 'argtype': 'float', 'default': 1.0, 'choices': None, 'hint': 'decimal'},
    'osb_bbox_expansion_width': {'group': 'osb', 'label': '📦 OSB Bbox Expansion (Width)', 'vtype': 'val', 'argtype': 'float', 'default': 0.1, 'choices': None, 'hint': 'decimal'},
    'osb_bbox_expansion_height': {'group': 'osb', 'label': '📦 OSB Bbox Expansion (Height)', 'vtype': 'val', 'argtype': 'float', 'default': 0.1, 'choices': None, 'hint': 'decimal'},
    'osb_confidence': {'group': 'osb', 'label': '🎯 OSB Confidence', 'vtype': 'val', 'argtype': 'float', 'default': 0.35, 'choices': None, 'hint': '0.0-1.0'},
    'osb_caption_boxes_only': {'group': 'osb', 'label': '🏷 OSB Caption Boxes Only', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'osb_recover_missed_text': {'group': 'osb', 'label': '🩹 OSB Recover Missed Text', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'osb_filter_false_positives': {'group': 'osb', 'label': '🧹 OSB Filter False Positives', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},
    'osb_follow_tilt': {'group': 'osb', 'label': '📐 OSB Follow Tilt', 'vtype': 'bool_toggle', 'argtype': None, 'default': None, 'choices': None, 'hint': None},

    # ---- Comic-Translate engine (CPU) - these are NOT main.py flags, they feed ct_cli.py ----
    'ct_osb_blur': {'group': 'ct', 'label': '🌫 OSB Transparent Blur', 'vtype': 'val', 'argtype': 'str', 'default': 'off', 'choices': ['off', 'light', 'medium', 'strong'], 'hint': None},
    'ct_inpainter': {'group': 'ct', 'label': '🧹 Cleaner (Inpainter)', 'vtype': 'val', 'argtype': 'str', 'default': 'OpenCV', 'choices': ['OpenCV', 'AOT', 'MI-GAN'], 'hint': None},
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
    'rendering': ['auto_font_size', 'auto_font_size_scale', 'vertical_line_spacing_mult', 'vertical_font_size_mult'],
    'generation': ['temperature', 'top_p', 'top_k', 'max_tokens', 'use_custom_sampling', 'reasoning_effort', 'effort', 'verbosity', 'service_tier', 'opencode_tier', 'reading_direction', 'enable_web_search', 'enable_code_execution', 'media_resolution', 'media_resolution_bubbles', 'media_resolution_context', 'image_detail', 'send_full_page_context', 'ocr_correction', 'ero_doujinshi_mode', 'force_cache_translations', 'batch_terminology_memory', 'batch_glossary_file'],
    'cleaning': ['inpaint_colored_bubbles', 'use_otsu_threshold', 'thresholding_value', 'roi_shrink_px', 'whiteout_conjoined_bubbles', 'text_segmentation', 'use_panel_sorting', 'scale_threshold_to_background', 'resize_method', 'image_upscale_mode', 'image_upscale_factor', 'image_upscale_model', 'split_long_strips', 'core_output_format', 'jpeg_quality', 'png_compression', 'auto_scale', 'bubble_min_side_pixels', 'context_image_max_side_pixels'],
    'batch': ['parallel_requests', 'batch_parallel_within_pages', 'batch_previous_context_images', 'batch_previous_context_texts', 'retry_failed_once', 'overlap_llm_with_inpaint', 'hf_cache', 'verbose', 'cpu', 'cleaning_only', 'upscaling_only', 'test_mode'],
    'ct': ['ct_inpainter', 'ct_osb_blur', 'ct_hd_strategy', 'ct_resize_limit', 'ct_split_strips', 'ct_chunk_ratio', 'ct_send_image', 'ct_context_pages', 'ct_temperature', 'ct_retries', 'ct_max_font_size', 'ct_min_font_size', 'ct_line_spacing', 'ct_upper_case', 'ct_font_color', 'ct_outline_width', 'ct_use_bubble_area'],
    'osb': ['osb_inpainting_method', 'osb_inpainting_backend', 'osb_inpainting_steps', 'osb_sdnq_quant', 'osb_sdnq_low_vram', 'osb_sdcpp_cache_mode', 'osb_sdcpp_diffusion_quant', 'osb_sdcpp_text_encoder_quant', 'osb_upscale_small_crops', 'osb_group_inpainting_regions', 'osb_preserve_art', 'osb_luminance_correction', 'osb_kontext_residual_threshold', 'osb_seed', 'osb_max_font_size', 'osb_min_font_size', 'osb_use_ligatures', 'osb_outline_ratio', 'osb_line_spacing_mult', 'osb_padding_pixels', 'osb_auto_vertical_text', 'osb_vertical_line_spacing_mult', 'osb_vertical_font_size_mult', 'osb_bbox_expansion_width', 'osb_bbox_expansion_height', 'osb_render_expansion_narrow', 'osb_render_expansion_tiny', 'osb_render_expansion_aspect_threshold', 'osb_render_expansion_area_threshold', 'osb_text_box_proximity_ratio', 'osb_confidence', 'osb_caption_boxes_only', 'osb_recover_missed_text', 'osb_filter_false_positives', 'osb_follow_tilt', 'osb_min_area_ignore_ratio', 'osb_min_side_pixels'],
}

FIELD_GROUP_TITLES = {
    "generation": "🧠 Generation Settings",
    "cleaning": "🧹 Cleaning & Upscaling",
    "rendering": "🔤 Rendering (Auto Font Size / Vertical)",
    "batch": "⚙️ Batch & Performance",
    "osb": "🫧 OSB (Outside-Bubble Text) Tuning",
    "ct": "🅲 Comic-Translate (CPU) Settings",
}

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

def kb_field_group_menu(cfg, group):
    keys = FIELD_GROUPS[group]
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

def _detect_val_label(cfg, field, default_display):
    v = cfg.get(field)
    return f"Original/Default ({default_display})" if v is None else str(v)

def kb_detection_menu(cfg):
    conf = _detect_val_label(cfg, "confidence", "0.35")
    conj_conf = _detect_val_label(cfg, "conjoined_confidence", "0.65")
    panel_conf = _detect_val_label(cfg, "panel_confidence", "0.45")
    seg = _detect_val_label(cfg, "seg_model", "rfdetr")
    ocr_raw = cfg.get("ocr_method")
    ocr = "Original/Default (LLM)" if ocr_raw is None else OCR_METHOD_LABELS.get(ocr_raw, ocr_raw)
    conj_det = cfg.get("conjoined_detection")
    conj_det_label = "Original/Default (On)" if conj_det is None else ("✅ On" if conj_det else "❌ Off")

    trans_mode = _detect_val_label(cfg, "translation_mode", "one-step")

    rows = [
        [InlineKeyboardButton(f"🎯 Bubble Confidence: {conf}", callback_data="detect_field_confidence")],
        [InlineKeyboardButton(f"🔗 Conjoined Confidence: {conj_conf}", callback_data="detect_field_conjoined_confidence")],
        [InlineKeyboardButton(f"🖼 Panel Confidence: {panel_conf}", callback_data="detect_field_panel_confidence")],
        [InlineKeyboardButton(f"🧩 Conjoined Bubble Detection: {conj_det_label}", callback_data="detect_bool_conjoined_detection")],
        [InlineKeyboardButton(f"🧠 Segmentation Model: {seg}", callback_data="detect_seg_open")],
        [InlineKeyboardButton(f"👁 OCR Method: {ocr}", callback_data="detect_ocr_open")],
        [InlineKeyboardButton(f"🔀 Translation Mode: {trans_mode}", callback_data="detect_transmode_open")],
        [InlineKeyboardButton("♻️ Reset All to Original/Default", callback_data="detect_reset_all")],
        [InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")],
    ]
    return InlineKeyboardMarkup(rows)

def kb_translation_mode_select(cfg):
    current = cfg.get("translation_mode")
    rows = []
    for opt in TRANSLATION_MODE_OPTIONS:
        mark = "✅ " if current == opt else ""
        label = f"{opt} (combines OCR/Translate)" if opt == "one-step" else f"{opt} (separates OCR/Translate — better for weaker LLMs)"
        rows.append([InlineKeyboardButton(f"{mark}{label}", callback_data=f"transmodeset_{opt}")])
    rows.append([InlineKeyboardButton(f"{'✅ ' if current is None else ''}Original/Default (one-step)", callback_data="transmodeset_default")])
    rows.append([InlineKeyboardButton("🔙 Back", callback_data="menu_detection")])
    return InlineKeyboardMarkup(rows)

def kb_detect_bool_select(cfg, field):
    val = cfg.get(field)
    def mark(v): return "✅ " if val == v else ""
    rows = [
        [InlineKeyboardButton(f"{mark(True)}On", callback_data=f"detectboolset_{field}_on")],
        [InlineKeyboardButton(f"{mark(False)}Off", callback_data=f"detectboolset_{field}_off")],
        [InlineKeyboardButton(f"{'✅ ' if val is None else ''}Original/Default", callback_data=f"detectboolset_{field}_default")],
        [InlineKeyboardButton("🔙 Back", callback_data="menu_detection")],
    ]
    return InlineKeyboardMarkup(rows)

def kb_seg_model_select(cfg):
    current = cfg.get("seg_model")
    rows = []
    for opt in SEG_MODEL_OPTIONS:
        mark = "✅ " if current == opt else ""
        rows.append([InlineKeyboardButton(f"{mark}{opt}", callback_data=f"segset_{opt}")])
    rows.append([InlineKeyboardButton(f"{'✅ ' if current is None else ''}Original/Default (rfdetr)", callback_data="segset_default")])
    rows.append([InlineKeyboardButton("🔙 Back", callback_data="menu_detection")])
    return InlineKeyboardMarkup(rows)

def kb_ocr_method_select(cfg):
    current = cfg.get("ocr_method")
    rows = []
    for opt in OCR_METHOD_OPTIONS:
        mark = "✅ " if current == opt else ""
        label = OCR_METHOD_LABELS.get(opt, opt)
        rows.append([InlineKeyboardButton(f"{mark}{label}", callback_data=f"ocrmethodset_{opt}")])
    rows.append([InlineKeyboardButton(f"{'✅ ' if current is None else ''}Original/Default (LLM)", callback_data="ocrmethodset_default")])
    rows.append([InlineKeyboardButton("🔙 Back", callback_data="menu_detection")])
    return InlineKeyboardMarkup(rows)

def kb_api_menu(cfg):
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(f"Provider: {cfg['provider']}", callback_data="api_provider_open")],
        [InlineKeyboardButton(f"Base URL: {cfg['api_url'] or 'not set'}", callback_data="api_field_api_url")],
        [InlineKeyboardButton("API Key: " + ("••••••" if cfg['api_key'] else "not set"), callback_data="api_field_api_key")],
        [InlineKeyboardButton(f"Model ID: {cfg['model_name'] or 'not set'}", callback_data="api_field_model_name")],
        [InlineKeyboardButton("🔙 Main Menu", callback_data="main_menu")],
    ])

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
    osb_mark = "✅ " if cfg.get("osb_enabled", True) else "❌ "
    rows.append([InlineKeyboardButton(f"{osb_mark}OSB (Outside-Bubble Text)", callback_data="osb_toggle")])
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
        "⚙️ Send `/settings` to configure engine, language, font, API, and prompts."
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
        await message.reply_text("✅ Session cleared.")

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

    if data == "menu_engine":
        await safe_edit(
            query.message,
            "🔧 **Translation Engine**\n"
            f"Current: `{'Comic-Translate (CPU)' if cfg.get('engine') == 'comic' else 'MangaTranslator'}`\n\n"
            "🅼 **MangaTranslator**: the original engine (all existing settings).\n"
            "🅲 **Comic-Translate**: ogkalu2/comic-translate - runs on CPU with ONNX models "
            "(detector + OCR + OpenCV/AOT/MI-GAN cleaner) and your LLM does the translation. "
            "First job downloads ~1 GB of models, so the first run is slow.\n\n"
            "Language, font, provider/API, prompts and output format are shared by both engines.",
            reply_markup=kb_engine_menu(cfg)
        )
        return

    if data.startswith("engset_"):
        cfg["engine"] = "comic" if data.endswith("comic") else "manga"
        await save_user_config(user_id)
        await safe_answer(query, "Engine updated")
        await safe_edit(
            query.message,
            f"🔧 **Translation Engine** set to `{'Comic-Translate (CPU)' if cfg['engine'] == 'comic' else 'MangaTranslator'}`.",
            reply_markup=kb_engine_menu(cfg)
        )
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

    if data == "menu_appearance":
        await safe_edit(
            query.message,
            "🎨 **Appearance Settings**\n"
            "Controls how translated text is rendered inside speech bubbles.\n"
            "_\"Original/Default\" = untouched, exactly like before this menu existed._",
            reply_markup=kb_appearance_menu(cfg)
        )
        return

    if data == "menu_appear_font":
        await safe_edit(
            query.message,
            "🔡 **Font & Sizing**",
            reply_markup=kb_appear_font_menu(cfg)
        )
        return

    if data == "menu_appear_layout":
        await safe_edit(
            query.message,
            "📐 **Layout & Quality**",
            reply_markup=kb_appear_layout_menu(cfg)
        )
        return

    if data.startswith("appear_field_"):
        field = data.split("appear_field_", 1)[1]
        pretty = {
            "min_font_size": "Min Font Size (px)",
            "max_font_size": "Max Font Size (px)",
            "line_spacing_mult": "Line Spacing Multiplier",
            "padding_pixels": "Bubble Padding (px)",
            "supersampling_factor": "Supersampling Factor (1-4)",
            "badness_exponent": "Line Badness Exponent (2-4)",
            "hyphen_penalty": "Hyphen Penalty (100-2000)",
            "hyphenation_min_word_length": "Hyphenation Min Word Length (4-10)",
            "match_original_style_tolerance": "Copy-Style Size Tolerance (0.0-1.0)",
        }.get(field, field)
        int_fields = {"min_font_size", "max_font_size", "supersampling_factor", "hyphenation_min_word_length"}
        hint = "a whole number, e.g. `14`" if field in int_fields else "a decimal, e.g. `1.2`"
        awaiting_reply[user_id] = {"type": "appear_field", "extra": {"field": field}}
        await safe_edit(
            query.message,
            f"✍️ **Reply to this message with the new {pretty}** ({hint}).\n"
            f"Reply with `default` to reset to Original/Default."
        )
        return

    if data == "appear_hinting_open":
        await safe_edit(query.message, "🔎 **Font Hinting Mode:**", reply_markup=kb_font_hinting_select(cfg))
        return

    if data.startswith("hintingset_"):
        choice = data.split("_", 1)[1]
        cfg["font_hinting"] = None if choice == "default" else choice
        await save_user_config(user_id)
        await safe_answer(query, "Font Hinting updated")
        await safe_edit(query.message, "🔎 **Font Hinting Mode:**", reply_markup=kb_font_hinting_select(cfg))
        return

    if data.startswith("appear_bool_"):
        field = data.split("appear_bool_", 1)[1]
        label, _ = APPEAR_BOOL_LABELS.get(field, (field, "menu_appearance"))
        hint = APPEAR_BOOL_HINTS.get(field)
        body = f"⚙️ **{label}:**" + (f"\n\n{hint}" if hint else "")
        await safe_edit(query.message, body, reply_markup=kb_appear_bool_select(cfg, field))
        return

    if data.startswith("appearboolset_"):
        rest = data[len("appearboolset_"):]
        field, choice = rest.rsplit("_", 1)
        cfg[field] = None if choice == "default" else (choice == "on")
        await save_user_config(user_id)
        await safe_answer(query, "Updated")
        label, _ = APPEAR_BOOL_LABELS.get(field, (field, "menu_appearance"))
        hint = APPEAR_BOOL_HINTS.get(field)
        body = f"⚙️ **{label}:**" + (f"\n\n{hint}" if hint else "")
        await safe_edit(query.message, body, reply_markup=kb_appear_bool_select(cfg, field))
        return

    if data == "appear_reset_all":
        for field in (
            "min_font_size", "max_font_size", "auto_vertical_text", "line_spacing_mult",
            "use_ligatures", "hyphenate_before_scaling",
            "hyphenation_min_word_length", "badness_exponent",
            "padding_pixels", "supersampling_factor", "detach_trailing_punctuation",
        ):
            cfg[field] = None
        await save_user_config(user_id)
        await safe_answer(query, "Appearance reset to Original/Default")
        await safe_edit(
            query.message,
            "🎨 **Appearance Settings**\nAll settings reset to Original/Default.",
            reply_markup=kb_appearance_menu(cfg)
        )
        return

    if data == "menu_api":
        await safe_edit(query.message, 
            "⚙️ **Provider & API Configuration**",
            reply_markup=kb_api_menu(cfg)
        )
        return

    if data == "api_provider_open":
        await safe_edit(query.message, "⚙️ **Select Provider:**", reply_markup=kb_provider_select(cfg))
        return

    if data.startswith("provset_"):
        provider = data.split("_", 1)[1]
        cfg["provider"] = provider
        await save_user_config(user_id)
        await safe_answer(query, f"Provider set to {provider}")
        await safe_edit(query.message, "⚙️ **Provider & API Configuration**", reply_markup=kb_api_menu(cfg))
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

    if data == "osb_toggle":
        cfg["osb_enabled"] = not cfg.get("osb_enabled", True)
        await save_user_config(user_id)
        state = "ON" if cfg["osb_enabled"] else "OFF"
        await safe_answer(query, f"OSB text detection turned {state}")
        await safe_edit(query.message, f"📦 **Output Format**\nCurrent: `{cfg['output_format']}`", reply_markup=kb_output_menu(cfg))
        return

    if data == "menu_detection":
        await safe_edit(
            query.message,
            "🎯 **Detection Settings (YOLO/OCR)**\n"
            "Controls how speech bubbles and panels get detected before "
            "translation, and which OCR path reads the text.\n\n"
            "• **Bubble Confidence**: threshold for the main bubble detector.\n"
            "• **Conjoined Confidence**: threshold for detecting bubbles fused "
            "together (secondary YOLO pass).\n"
            "• **Panel Confidence**: threshold for panel-boundary detection.\n"
            "• **Conjoined Bubble Detection**: on/off for that secondary pass.\n"
            "• **Segmentation Model**: yolo / sam2 / sam3.\n"
            "• **Bubble Detector Model**: which primary detector weights to use.\n"
            "• **OSB Model Variant**: manga vs webtoon detector for outside-"
            "speech-bubble text; auto-follows Content Type unless overridden.\n"
            "• **Duplicate Box IoU Threshold**: two detected bubbles closer "
            "than this overlap (IoU) are treated as duplicates and the "
            "weaker one is dropped. Raise it (e.g. 0.85) if adjacent-but-"
            "distinct bubbles/captions are being silently discarded.\n"
            "• **OCR Method**: vision LLM vs local manga-ocr/paddleocr-vl/"
            "paddleocr-classic/paddleocr-classic-v5 (local options need "
            "`two-step` translation mode). PaddleOCR (Classic, v4 or v5) "
            "supports Japanese, Korean, Chinese, and English; v5 is "
            "newer and more accurate.\n\n"
            "_\"Original/Default\" = untouched, exactly like before this menu existed._",
            reply_markup=kb_detection_menu(cfg)
        )
        return

    if data.startswith("detect_field_"):
        field = data.split("detect_field_", 1)[1]
        pretty = {
            "confidence": "Bubble Confidence (0.0-1.0)",
            "conjoined_confidence": "Conjoined Confidence (0.0-1.0)",
            "panel_confidence": "Panel Confidence (0.0-1.0)",
        }.get(field, field)
        awaiting_reply[user_id] = {"type": "detect_field", "extra": {"field": field}}
        await safe_edit(
            query.message,
            f"✍️ **Reply to this message with the new {pretty}** (a decimal, e.g. `0.6`).\n"
            f"Reply with `default` to reset to Original/Default."
        )
        return

    if data == "detect_bool_conjoined_detection":
        await safe_edit(query.message, "🧩 **Conjoined Bubble Detection:**", reply_markup=kb_detect_bool_select(cfg, "conjoined_detection"))
        return

    if data.startswith("detectboolset_"):
        rest = data[len("detectboolset_"):]
        field, choice = rest.rsplit("_", 1)
        cfg[field] = None if choice == "default" else (choice == "on")
        await save_user_config(user_id)
        await safe_answer(query, "Updated")
        await safe_edit(query.message, "🧩 **Conjoined Bubble Detection:**", reply_markup=kb_detect_bool_select(cfg, field))
        return

    if data == "detect_seg_open":
        await safe_edit(query.message, "🧠 **Segmentation Model:**", reply_markup=kb_seg_model_select(cfg))
        return

    if data.startswith("segset_"):
        choice = data.split("_", 1)[1]
        cfg["seg_model"] = None if choice == "default" else choice
        await save_user_config(user_id)
        await safe_answer(query, "Segmentation model updated")
        await safe_edit(query.message, "🧠 **Segmentation Model:**", reply_markup=kb_seg_model_select(cfg))
        return

    if data == "detect_ocr_open":
        await safe_edit(query.message, "👁 **OCR Method:**", reply_markup=kb_ocr_method_select(cfg))
        return

    if data.startswith("ocrmethodset_"):
        choice = data.split("_", 1)[1]
        cfg["ocr_method"] = None if choice == "default" else choice
        await save_user_config(user_id)
        await safe_answer(query, "OCR method updated")
        await safe_edit(query.message, "👁 **OCR Method:**", reply_markup=kb_ocr_method_select(cfg))
        return

    if data == "detect_transmode_open":
        await safe_edit(query.message, "🔀 **Translation Mode:**", reply_markup=kb_translation_mode_select(cfg))
        return

    if data.startswith("transmodeset_"):
        choice = data.split("_", 1)[1]
        cfg["translation_mode"] = None if choice == "default" else choice
        await save_user_config(user_id)
        await safe_answer(query, "Translation mode updated")
        await safe_edit(query.message, "🔀 **Translation Mode:**", reply_markup=kb_translation_mode_select(cfg))
        return

    if data == "detect_reset_all":
        for field in (
            "confidence", "conjoined_confidence", "panel_confidence", "seg_model",
            "conjoined_detection", "ocr_method", "translation_mode",
        ):
            cfg[field] = None
        await save_user_config(user_id)
        await safe_answer(query, "Detection settings reset to Original/Default")
        await safe_edit(
            query.message,
            "🎯 **Detection Settings (YOLO/OCR)**\nAll settings reset to Original/Default.",
            reply_markup=kb_detection_menu(cfg)
        )
        return
    # ---- Extended settings: group menu open ----
    if data.startswith("xf_group_"):
        group = data[len("xf_group_"):]
        title = FIELD_GROUP_TITLES.get(group, group)
        await safe_edit(query.message, f"{title}\nTap a setting to change it.", reply_markup=kb_field_group_menu(cfg, group))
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
        for key in FIELD_GROUPS[group]:
            cfg[key] = None
        await save_user_config(user_id)
        await safe_answer(query, "Group reset to Original/Default")
        title = FIELD_GROUP_TITLES.get(group, group)
        await safe_edit(query.message, f"{title}\nAll settings in this group reset to Original/Default.", reply_markup=kb_field_group_menu(cfg, group))
        return


    if data == "menu_backup":
        await safe_edit(
            query.message,
            "💾 **Backup Settings**\n"
            "Export your full settings (language, font, appearance, "
            "API, prompts, output format) as a JSON file you can save, or "
            "import a previously exported JSON file to restore/copy a config.\n\n"
            "**Note:** By exporting this JSON, you can also manually edit all 70+ hidden parameters from `main.py`!",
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

    if kind == "appear_field":
        field = pending_reply["extra"]["field"]
        pretty = {
            "min_font_size": "Min Font Size (px)",
            "max_font_size": "Max Font Size (px)",
            "line_spacing_mult": "Line Spacing Multiplier",
            "padding_pixels": "Bubble Padding (px)",
            "supersampling_factor": "Supersampling Factor",
            "badness_exponent": "Line Badness Exponent",
            "hyphen_penalty": "Hyphen Penalty",
            "hyphenation_min_word_length": "Hyphenation Min Word Length",
            "match_original_style_tolerance": "Copy-Style Size Tolerance",
        }.get(field, field)
        font_fields = {"min_font_size", "max_font_size", "line_spacing_mult", "match_original_style_tolerance"}
        back_kb = kb_appear_font_menu(cfg) if field in font_fields else kb_appear_layout_menu(cfg)

        if text.lower() == "default":
            cfg[field] = None
            await save_user_config(user_id)
            awaiting_reply.pop(user_id, None)
            await message.reply_text(f"✅ {pretty} reset to Original/Default.", reply_markup=back_kb)
            return

        int_fields = {"min_font_size", "max_font_size", "supersampling_factor", "hyphenation_min_word_length"}
        is_int_field = field in int_fields
        # Copy-Style tolerance may legitimately be 0.0 (pin to the measured size exactly).
        zero_ok_fields = {"match_original_style_tolerance"}
        try:
            value = int(text) if is_int_field else float(text)
            if value < 0 or (value == 0 and field not in zero_ok_fields):
                raise ValueError
        except ValueError:
            hint = "a positive whole number (e.g. `14`)" if is_int_field else "a positive decimal (e.g. `1.2`)"
            await message.reply_text(f"❌ Please reply with {hint}, or `default` to reset. Try again.")
            return

        range_checks = {
            "supersampling_factor": (1, 4),
            "badness_exponent": (2, 4),
            "hyphen_penalty": (100, 2000),
            "hyphenation_min_word_length": (4, 10),
            "padding_pixels": (2, 12),
            "match_original_style_tolerance": (0.0, 1.0),
        }
        if field in range_checks:
            lo, hi = range_checks[field]
            if not (lo <= value <= hi):
                await message.reply_text(f"❌ {pretty} should be between {lo} and {hi}. Try again.")
                return

        if field in ("min_font_size", "max_font_size"):
            other_field = "max_font_size" if field == "min_font_size" else "min_font_size"
            other_value = cfg.get(other_field)
            if other_value is not None:
                if field == "min_font_size" and value > other_value:
                    await message.reply_text(f"❌ Min Font Size ({value}) can't be greater than Max Font Size ({other_value}). Try again.")
                    return
                if field == "max_font_size" and value < other_value:
                    await message.reply_text(f"❌ Max Font Size ({value}) can't be less than Min Font Size ({other_value}). Try again.")
                    return

        cfg[field] = value
        await save_user_config(user_id)
        awaiting_reply.pop(user_id, None)
        await message.reply_text(f"✅ {pretty} set to `{value}`.", reply_markup=back_kb)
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


    if kind == "detect_field":
        field = pending_reply["extra"]["field"]
        pretty = {
            "confidence": "Bubble Confidence",
            "conjoined_confidence": "Conjoined Confidence",
            "panel_confidence": "Panel Confidence",
        }.get(field, field)

        if text.lower() == "default":
            cfg[field] = None
            await save_user_config(user_id)
            awaiting_reply.pop(user_id, None)
            await message.reply_text(f"✅ {pretty} reset to Original/Default.", reply_markup=kb_detection_menu(cfg))
            return

        try:
            value = float(text)
            if not (0.0 <= value <= 1.0):
                raise ValueError
        except ValueError:
            await message.reply_text(f"❌ Please reply with a decimal between 0.0 and 1.0 (e.g. `0.6`), or `default` to reset. Try again.")
            return

        cfg[field] = value
        await save_user_config(user_id)
        awaiting_reply.pop(user_id, None)
        await message.reply_text(f"✅ {pretty} set to `{value}`.", reply_markup=kb_detection_menu(cfg))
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

# ================= MangaTranslator CLI Mappings =================
_cli_help_cache = {"text": None}

def _get_main_help_text():
    if _cli_help_cache["text"] is None:
        try:
            result = subprocess.run(
                ["python", "MangaTranslator/main.py", "--help"],
                capture_output=True, text=True, timeout=30
            )
            _cli_help_cache["text"] = (result.stdout or "") + (result.stderr or "")
        except Exception:
            _cli_help_cache["text"] = ""
    return _cli_help_cache["text"]

def cli_supports_flag(flag):
    return flag in _get_main_help_text()

# Master CLI Flag Mapper
CLI_MAPPINGS = {
    # --- rendering ---
    "min_font_size": ("--min-font-size", "val"), "max_font_size": ("--max-font-size", "val"),
    "line_spacing_mult": ("--line-spacing-mult", "val"), "padding_pixels": ("--padding-pixels", "val"),
    "supersampling_factor": ("--supersampling-factor", "val"),
    "auto_vertical_text": ("--auto-vertical-text", "bool_toggle"), "use_ligatures": ("--use-ligatures", "bool_toggle"),
    "hyphenate_before_scaling": ("--hyphenate-before-scaling", "bool_toggle"),
    "detach_trailing_punctuation": ("--detach-trailing-punctuation", "bool_toggle"),
    "hyphenation_min_word_length": ("--hyphenation-min-word-length", "val"), "badness_exponent": ("--badness-exponent", "val"),
    "auto_font_size": ("--auto-font-size", "bool_toggle"), "auto_font_size_scale": ("--auto-font-size-scale", "val"),
    "vertical_line_spacing_mult": ("--vertical-line-spacing-mult", "val"), "vertical_font_size_mult": ("--vertical-font-size-mult", "val"),
    # --- LLM / translation ---
    "temperature": ("--temperature", "val"), "top_p": ("--top-p", "val"), "top_k": ("--top-k", "val"),
    "max_tokens": ("--max-tokens", "val"), "translation_mode": ("--translation-mode", "val"),
    "use_custom_sampling": ("--custom-sampling", "bool_toggle"), "ocr_method": ("--ocr-method", "val"),
    "reasoning_effort": ("--reasoning-effort", "val"), "effort": ("--effort", "val"), "verbosity": ("--verbosity", "val"),
    "service_tier": ("--service-tier", "val"), "opencode_tier": ("--opencode-tier", "val"),
    "reading_direction": ("--reading-direction", "val"), "enable_web_search": ("--enable-web-search", "bool_toggle"),
    "enable_code_execution": ("--enable-code-execution", "bool_toggle"), "media_resolution": ("--media-resolution", "val"),
    "media_resolution_bubbles": ("--media-resolution-bubbles", "val"), "media_resolution_context": ("--media-resolution-context", "val"),
    "image_detail": ("--image-detail", "val"), "send_full_page_context": ("--full-page-context", "bool_toggle"),
    "ocr_correction": ("--ocr-correction", "bool_toggle"), "ero_doujinshi_mode": ("--ero-doujinshi-mode", "bool_toggle"),
    "force_cache_translations": ("--force-cache-translations", "bool_toggle"),
    "batch_terminology_memory": ("--batch-terminology-memory", "bool_toggle"), "batch_glossary_file": ("--batch-glossary-file", "val"),
    # --- detection / cleaning ---
    "confidence": ("--confidence", "val"), "conjoined_confidence": ("--conjoined-confidence", "val"),
    "panel_confidence": ("--panel-confidence", "val"), "seg_model": ("--seg-model", "val"),
    "conjoined_detection": ("--conjoined-detection", "bool_toggle"), "use_panel_sorting": ("--use-panel-sorting", "bool_toggle"),
    "text_segmentation": ("--text-segmentation", "bool_toggle"),
    "scale_threshold_to_background": ("--scale-threshold-to-background", "bool_toggle"),
    "inpaint_colored_bubbles": ("--inpaint-colored-bubbles", "bool_toggle"), "use_otsu_threshold": ("--use-otsu-threshold", "bool_toggle"),
    "thresholding_value": ("--thresholding-value", "val"), "roi_shrink_px": ("--roi-shrink-px", "val"),
    "whiteout_conjoined_bubbles": ("--whiteout-conjoined-bubbles", "bool_toggle"),
    "resize_method": ("--resize-method", "val"), "image_upscale_mode": ("--image-upscale-mode", "val"),
    "image_upscale_factor": ("--image-upscale-factor", "val"), "image_upscale_model": ("--image-upscale-model", "val"),
    "split_long_strips": ("--split-long-strips", "bool_toggle"), "core_output_format": ("--output-format", "val"),
    "jpeg_quality": ("--jpeg-quality", "val"), "png_compression": ("--png-compression", "val"),
    "auto_scale": ("--auto-scale", "bool_toggle"), "bubble_min_side_pixels": ("--bubble-min-side-pixels", "val"),
    "context_image_max_side_pixels": ("--context-image-max-side-pixels", "val"),
    # --- batch / perf ---
    "parallel_requests": ("--parallel-requests", "val"),
    "batch_parallel_within_pages": ("--batch-parallel-within-pages", "bool_toggle"),
    "batch_previous_context_images": ("--batch-previous-context-images", "val"),
    "batch_previous_context_texts": ("--batch-previous-context-texts", "val"),
    "retry_failed_once": ("--retry-failed-once", "bool_toggle"), "overlap_llm_with_inpaint": ("--overlap-llm-with-inpaint", "bool_toggle"),
    "verbose": ("--verbose", "bool_toggle"), "hf_cache": ("--hf-cache", "bool_toggle"),
    "cpu": ("--cpu", "bool_toggle"), "cleaning_only": ("--cleaning-only", "bool_toggle"), "upscaling_only": ("--upscaling-only", "bool_toggle"),
    "test_mode": ("--test-mode", "bool_toggle"),
    # --- OSB (outside-bubble text) ---
    "osb_inpainting_method": ("--osb-inpainting-method", "val"), "osb_inpainting_backend": ("--osb-inpainting-backend", "val"),
    "osb_inpainting_steps": ("--osb-inpainting-steps", "val"),
    "osb_sdnq_quant": ("--osb-sdnq-quant", "val"), "osb_sdnq_low_vram": ("--osb-sdnq-low-vram", "bool_toggle"),
    "osb_sdcpp_cache_mode": ("--osb-sdcpp-cache-mode", "val"), "osb_sdcpp_diffusion_quant": ("--osb-sdcpp-diffusion-quant", "val"),
    "osb_sdcpp_text_encoder_quant": ("--osb-sdcpp-text-encoder-quant", "val"),
    "osb_upscale_small_crops": ("--osb-upscale-small-crops", "bool_toggle"),
    "osb_group_inpainting_regions": ("--osb-group-inpainting-regions", "bool_toggle"),
    "osb_preserve_art": ("--osb-preserve-art", "bool_toggle"), "osb_luminance_correction": ("--osb-luminance-correction", "bool_toggle"),
    "osb_kontext_residual_threshold": ("--osb-kontext-residual-threshold", "val"),
    "osb_seed": ("--osb-seed", "val"), "osb_max_font_size": ("--osb-max-font-size", "val"),
    "osb_min_font_size": ("--osb-min-font-size", "val"), "osb_use_ligatures": ("--osb-use-ligatures", "bool_toggle"),
    "osb_outline_ratio": ("--osb-outline-ratio", "val"), "osb_line_spacing_mult": ("--osb-line-spacing-mult", "val"),
    "osb_padding_pixels": ("--osb-padding-pixels", "val"), "osb_auto_vertical_text": ("--osb-auto-vertical-text", "bool_toggle"),
    "osb_vertical_line_spacing_mult": ("--osb-vertical-line-spacing-mult", "val"),
    "osb_vertical_font_size_mult": ("--osb-vertical-font-size-mult", "val"),
    "osb_bbox_expansion_width": ("--osb-bbox-expansion-width", "val"), "osb_bbox_expansion_height": ("--osb-bbox-expansion-height", "val"),
    "osb_render_expansion_narrow": ("--osb-render-expansion-narrow", "val"), "osb_render_expansion_tiny": ("--osb-render-expansion-tiny", "val"),
    "osb_render_expansion_aspect_threshold": ("--osb-render-expansion-aspect-threshold", "val"),
    "osb_render_expansion_area_threshold": ("--osb-render-expansion-area-threshold", "val"),
    "osb_text_box_proximity_ratio": ("--osb-text-box-proximity-ratio", "val"), "osb_confidence": ("--osb-confidence", "val"),
    "osb_caption_boxes_only": ("--osb-caption-boxes-only", "bool_toggle"),
    "osb_recover_missed_text": ("--osb-recover-missed-text", "bool_toggle"),
    "osb_filter_false_positives": ("--osb-filter-false-positives", "bool_toggle"),
    "osb_follow_tilt": ("--osb-follow-tilt", "bool_toggle"),
    "osb_min_area_ignore_ratio": ("--osb-min-area-ignore-ratio", "val"), "osb_min_side_pixels": ("--osb-min-side-pixels", "val"),
}

def cli_append_flag(cmd, flag, val_type, val):
    """Append one mapped setting to `cmd`, but ONLY if the installed engine's --help lists the flag
    (so a flag that doesn't exist in this MangaTranslator version is skipped, never crashes the job).
    bool_toggle: True -> --flag, False -> --no-flag (argparse BooleanOptionalAction style)."""
    if val is None:
        return
    if val_type == "val":
        if str(val).strip() in ("", "default"):
            return
        if flag == "--osb-inpainting-steps" and str(val) == "0":
            return
        if cli_supports_flag(flag):
            cmd += [flag, str(val)]
    elif val_type == "bool_toggle":
        if val is True and cli_supports_flag(flag):
            cmd.append(flag)
        elif val is False:
            neg = "--no-" + flag[2:]
            if cli_supports_flag(neg):
                cmd.append(neg)

# ================= Shared Engine Runner (live logs + stall timeout) =================
# Local OCR methods (manga-ocr / paddleocr-vl / paddleocr-classic / paddleocr-classic-v5) can silently hang on a CPU-only
# Actions runner - either a slow/rate-limited first-time weight download, or
# just very slow CPU inference on a VLM like PaddleOCR-VL. Previously all
# engine output was captured via PIPE and only printed after the process
# exited (process.communicate()), so a stuck run produced ZERO log output
# until killed - making it impossible to tell "hung" from "slow" from the
# Actions log. This helper streams stdout/stderr live, line by line, and kills
# the process if too long passes without a new translated image appearing.
ENGINE_STALL_TIMEOUT = int(os.environ.get("ENGINE_STALL_TIMEOUT", "900"))  # 15 min default

async def run_engine_subprocess(cmd, env, status_msg, progress_dir=None, total_images=1,
                                 mode_label="Engine", stage_label="🧠 Running", file_idx=1,
                                 total_files=1, cancel_check=None, base_pct=40, pct_span=40):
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
            done_count = len([f for f in os.listdir(progress_dir) if f.lower().endswith(IMAGE_EXTS)])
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
# A second translation engine selectable via /settings -> Engine. It runs ct_cli.py (next to this
# file) inside its OWN virtualenv so its numpy/PySide6/onnxruntime versions can never clash with
# MangaTranslator's. Everything is bootstrapped automatically on the first job.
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

def build_comic_command(cfg, input_dir, output_dir, job_root, file_idx, system_instruction):
    """Returns (cmd, env, report_path, error). `error` is a string when the settings can't be used."""
    prov = CT_PROVIDERS.get(cfg.get("provider"))
    if not prov:
        return None, None, None, (f"Provider `{cfg.get('provider')}` has no built-in endpoint for Comic-Translate. "
                                  f"Use **OpenAI-Compatible** with its URL, or switch the engine back to MangaTranslator.")
    ct_prov, needs_url = prov
    base_url = (cfg.get("api_url") or "").strip() if needs_url else ""
    if needs_url and not base_url:
        return None, None, None, "OpenAI-Compatible needs an API URL (Provider & API menu)."
    if not (cfg.get("api_key") or "").strip():
        return None, None, None, "API key is empty (Provider & API menu)."
    font_path = _ct_pick_font(cfg)
    if not font_path:
        return None, None, None, "No font available for Comic-Translate (default font download failed and no font set)."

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
        "ocr_model": "Default", "inpainter": "OpenCV" if pick("ct_inpainter", "LaMa") == "LaMa" else cfg["ct_inpainter"],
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
    }
    cfg_path = os.path.join(job_root, f"ct_cfg_{file_idx:03d}.json")
    report_path = os.path.join(job_root, f"ct_report_{file_idx:03d}.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(ct_cfg, f, ensure_ascii=False)   # the API key is NOT written to disk
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["CT_API_KEY"] = cfg["api_key"].strip()
    env.pop("PYTHONPATH", None)   # keep the bot's own site-packages out of the venv process
    cmd = [str(_ct_python()), "-W", "ignore", str(CT_CLI), "--repo", str(CT_REPO_DIR),
           "--input", input_dir, "--output", output_dir, "--config", cfg_path, "--report", report_path]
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
            "This bot's engine (MangaTranslator) is built around detecting and "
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
    font_dir_for_run = os.path.join(job_root, "fonts")
    is_resuming = user_id in paused_jobs
    if os.path.exists(job_root) and not is_resuming:
        shutil.rmtree(job_root)
    os.makedirs(translated_dir, exist_ok=True)
    os.makedirs(font_dir_for_run, exist_ok=True)

    if cfg.get("font_name"):
        src_font = FONTS_DIR / cfg["font_name"]
        if src_font.exists():
            shutil.copy(src_font, font_dir_for_run)

    total_files = len(files)
    all_translated_outputs = []  
    failure_reasons = []  
    resume_from = paused_jobs.pop(user_id, {}).get("stopped_at_file") or 1

    for file_idx, source_message in enumerate(files, start=1):
        if file_idx < resume_from:
            continue  

        job = active_jobs.get(user_id)
        if job and job["cancel"]:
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

        subprocess_env = os.environ.copy()
        subprocess_env['PYTHONUNBUFFERED'] = '1'
        subprocess_env['INPUT_LANG'] = cfg['source_lang']
        subprocess_env['PROVIDER'] = cfg['provider']
        subprocess_env['API_URL'] = cfg['api_url']
        subprocess_env['API_KEY'] = cfg['api_key']
        apply_provider_key_env(subprocess_env, cfg)
        subprocess_env['MODEL_NAME'] = cfg['model_name']
        subprocess_env['SPECIAL_INS'] = dynamic_system_instruction

        file_translated_dir = os.path.join(translated_dir, f"file_{file_idx:03d}")
        os.makedirs(file_translated_dir, exist_ok=True)

        # Tall manhwa/webtoon pages routinely exceed
        # PIL's default ~89-megapixel DecompressionBombWarning threshold. This is
        # expected content for this bot, not an actual attack, so we silence it
        # via a `-W` interpreter flag on the command itself (not PYTHONWARNINGS,
        # which caused "Invalid -W option ignored" errors here before due to
        # env-var parsing/quoting differences across shells). The filter format
        # is "action:message:category:module", and DecompressionBombWarning is
        # a UserWarning subclass, so filtering on UserWarning with the message
        # prefix "Image size" catches it without needing PIL importable yet.
        cmd = [
            "python",
            "-W", "ignore:Image size:UserWarning",
            "MangaTranslator/main.py",
            "--input", input_dir,
            "--output", file_translated_dir,
            "--batch",
            "--font-dir", font_dir_for_run,
            "--input-language", cfg['source_lang'],
            "--output-language", cfg['target_lang'],
            "--provider", cfg['provider'],
            "--openai-compatible-url", cfg['api_url'],
            "--openai-compatible-api-key", cfg['api_key'],
            "--model-name", cfg['model_name'],
            "--special-instructions", dynamic_system_instruction
        ]

        if cfg.get("osb_enabled", True) and cli_supports_flag("--osb-enable"):
            cmd.append("--osb-enable")
            if cli_supports_flag("--osb-font-dir"):
                cmd += ["--osb-font-dir", font_dir_for_run]

        # SAFETY NET: strip any choice-restricted field holding an invalid value
        # (e.g. a stale/hand-edited translation_mode like "contextual") before it
        # can reach main.py's argparse and abort the whole job with "invalid choice".
        last_minute_cleared = sanitize_cfg_values(cfg)
        if last_minute_cleared:
            await save_user_config(user_id)
            bad_list = ", ".join(f"{f}='{v}'" for f, v in last_minute_cleared)
            await safe_edit(
                status_msg,
                f"⚠️ Corrected invalid setting(s) before running: {bad_list} "
                f"(reset to engine default). Continuing..."
            )


        # INJECT ALL CUSTOM PARAMETERS
        for key, config_meta in CLI_MAPPINGS.items():
            flag, val_type = config_meta
            val = cfg.get(key)
            if key == "osb_inpainting_method" and val in (None, "default", "lama_manga"):
                val = "opencv"   # LaMa removed: OpenCV is much faster on CPU
            cli_append_flag(cmd, flag, val_type, val)

        # ---- Engine switch: Comic-Translate replaces the command; everything else stays identical ----
        use_comic = cfg.get("engine") == "comic"
        ct_report = None
        if use_comic:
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
                    f"This usually means the local OCR model (manga-ocr/paddleocr-vl/paddleocr-classic/paddleocr-classic-v5) is stuck "
                    f"downloading weights or hanging on CPU inference.\n"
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

        ct_note = comic_report_note(ct_report) if (use_comic and ct_report) else ""
        try:
            if cfg['output_format'] == 'img':
                image_files = sorted(
                    [f for f in os.listdir(file_translated_dir) if f.lower().endswith(IMAGE_EXTS)]
                )
                archive_base = os.path.join(job_root, f"raw_images_{file_idx:03d}")
                shutil.make_archive(archive_base, "zip", file_translated_dir)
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
                all_translated_outputs.append((file_idx, raw_zip_path))
            else:
                output_path = package_output(file_translated_dir, job_root, file_idx, cfg['output_format'], source_message=source_message)
                all_translated_outputs.append((file_idx, output_path))
                await client.send_document(
                    source_message.chat.id,
                    document=output_path,
                    caption=(
                        f"💥 **File {file_idx}/{total_files} done!**\n"
                        f"📦 Format: `.{cfg['output_format'].upper()}`\n"
                        f"🖼 Frames: `{total_images}`{ct_note}"
                    )
                )
        except Exception as send_err:
            await safe_edit(status_msg, f"❌ **Failed to send file {file_idx}/{total_files}:**\n`{send_err}`")
            active_jobs.pop(user_id, None)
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

def report_engine_compat():
    """Startup log: which bot settings the installed MangaTranslator core does NOT understand."""
    help_text = _get_main_help_text()
    if not help_text:
        print("[compat] WARNING: could not read `MangaTranslator/main.py --help` - flags will not be sent.", flush=True)
        return
    missing = []
    for key, (flag, vtype) in CLI_MAPPINGS.items():
        probe = flag if vtype == "val" else flag
        if probe not in help_text:
            missing.append(flag)
    print(f"[compat] engine flags unsupported by this core (skipped automatically): {len(missing)}", flush=True)
    if missing:
        print("[compat]   " + " ".join(missing), flush=True)

if __name__ == "__main__":
    try:
        report_engine_compat()
    except Exception as _e:
        print("[compat] check failed:", _e, flush=True)
    app.run()
