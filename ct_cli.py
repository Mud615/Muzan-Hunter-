# @title 2️⃣ Headless runner (just run it)
# ct_cli.py - headless CPU runner for ogkalu2/comic-translate (used by the Telegram bot)
# Reuses the repo's detector, OCR, mask + inpainting (ONNX / CPU); adds its own LLM
# translator (any OpenAI-compatible API, Claude) and a PIL text renderer.
# Usage: python ct_cli.py --repo DIR --input DIR --output DIR --config cfg.json [--report r.json]
#   manual (no API): --mode ocr --state DIR --texts-out t.json   then   --mode render --state DIR --translations tr.json
# The API key is read from the CT_API_KEY env var (never written to disk).
import os, sys, re, io, json, time, glob, shutil, zipfile, base64, threading, traceback
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

# ----------------------------------------------------------------------------
# Target-language styles (prompt rules)
# ----------------------------------------------------------------------------
LANG_STYLES = {
    "Roman Urdu": "Write in ROMAN URDU: Urdu language written ONLY in Latin/English letters (e.g. 'Tum kahan ja rahe ho?', 'Mujhe maaf kar do'). Use natural Pakistani conversational Urdu words (zaroor, bilkul, yaar, kya, kyun, acha). NEVER use Urdu/Arabic script.",
    "Roman Hindi": "Write in ROMAN HINDI: Hindi language written ONLY in Latin/English letters (e.g. 'Tum kahan ja rahe ho?', 'Mujhe maaf kar do'). Use natural everyday Indian Hindi. NEVER use Devanagari script.",
    "Hinglish": "Write in HINGLISH: casual Indian mix of Hindi and English, in Latin letters only (e.g. 'Bro, ye plan totally crazy hai!', 'Tension mat le, sab handle ho jayega'). Keep it natural, like young people text each other.",
    "Urdulish": "Write in URDULISH: casual Pakistani mix of Urdu and English, in Latin letters only (e.g. 'Yaar ye scene bohat serious hai', 'Chill karo, sab theek ho jayega'). Natural, like Pakistani youth speak.",
    "Urdu (script)": "Write in proper URDU script (Nastaliq/Arabic letters).",
    "Hindi (Devanagari)": "Write in proper HINDI using Devanagari script.",
}

def target_rules(target_lang: str) -> str:
    return LANG_STYLES.get(target_lang, f"Write in natural {target_lang}.")

def is_latin_target(target_lang: str) -> bool:
    return target_lang not in ("Urdu (script)", "Hindi (Devanagari)", "Arabic", "Persian",
                               "Japanese", "Korean", "Chinese", "Russian", "Thai", "Hebrew")

DEFAULT_SYSTEM_PROMPT = """You are an expert comic/manga translator. Translate {source} comic text into {target}.
{rules}
Rules:
- The text was OCR'd from a comic page; it may contain typos. Infer the intended meaning.
- Keep the tone, emotion, slang, jokes and character personality. Make it sound like real spoken dialogue, short and punchy for speech bubbles.
- Sound effects (SFX) can be translated to a short equivalent or left as-is.
- If a block is gibberish or only punctuation, return it unchanged.
- You get a JSON object {{"block_0": "...", "block_1": "..."}}. Return ONLY a JSON object with the SAME keys and the translated text as values. No explanations, no markdown."""

# Manual (JSON) mode: the translation is done by the user in a chat model, so the instructions travel
# inside the JSON file that the bot sends out.
MANUAL_SYSTEM_PROMPT = """You are an expert comic/manga translator. Translate {source} comic text into {target}.
{rules}
Rules:
- The text was OCR'd from comic pages; it may contain typos. Infer the intended meaning.
- Keep the tone, emotion, slang, jokes and character personality. Make it sound like real spoken dialogue, short and punchy for speech bubbles.
- Sound effects (SFX) can be translated to a short equivalent or left as-is.
- If a block is gibberish or only punctuation, copy the text unchanged into "translation".
- You receive a JSON file with comic pages. Every block has an "id", the OCR "text" and a "type" ("bubble" = speech bubble, "other" = text outside bubbles / SFX). Write your translation of each block into its "translation" field.
- Keep every id, every page and the whole structure exactly as it is. Do not add, remove, merge or split blocks. Never leave "translation" empty.
- Read the whole file first and translate with the context of the neighbouring blocks and pages, so names, tone and flow stay consistent.
- Return the COMPLETE JSON only (same structure, "instructions" and "job" included). Valid JSON, no explanations, no markdown code fences."""


def build_system_text(cfg, manual=False):
    sp = cfg.get("system_prompt") or (MANUAL_SYSTEM_PROMPT if manual else DEFAULT_SYSTEM_PROMPT)
    text = sp.format(source=cfg["source_lang"] if cfg["source_lang"] != "Auto" else "the original language",
                     target=cfg["target_lang"], rules=target_rules(cfg["target_lang"]))
    if cfg.get("extra_context"):
        text += "\n\nStory context / glossary (follow it):\n" + cfg["extra_context"]
    if cfg.get("extra_rules"):
        text += "\n\nExtra rules:\n" + cfg["extra_rules"]
    return text

# ----------------------------------------------------------------------------
# Repo bootstrap
# ----------------------------------------------------------------------------
_BOOT = {}

def bootstrap(repo_dir: str, backend: str = "onnx"):
    if _BOOT.get("ok"):
        return
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    os.chdir(repo_dir)
    import logging
    logging.basicConfig(level=logging.WARNING)
    # Never use the comic-translate account / keyring
    import app.account.auth.token_storage as ts
    ts.get_token = lambda *a, **k: None
    # Colab: only CUDA + CPU for ONNX (TensorRT EP is listed but not installed)
    import onnxruntime as ort
    import modules.utils.device as dev
    if "CUDAExecutionProvider" in ort.get_available_providers():
        dev.get_providers = lambda device=None: (["CPUExecutionProvider"] if str(device).lower() == "cpu"
                                                 else ["CUDAExecutionProvider", "CPUExecutionProvider"])
    import modules.ocr.factory as ocrf
    import modules.translation.factory as trf
    ocrf.get_token = lambda *a, **k: None
    trf.get_token = lambda *a, **k: None
    ocrf.OCRFactory._DEFAULT_BACKEND = "onnx"  # torch OCR engines are not shipped in the repo
    if backend == "torch":
        # optional: run inpainting on PyTorch (needs torch installed; CPU runners should use "onnx")
        from modules.inpainting.lama import LaMa
        from modules.inpainting.aot import AOT
        from modules.inpainting.mi_gan import MIGAN
        for cls in (LaMa, AOT, MIGAN):
            cls.preferred_backend = "torch"
    _BOOT["ok"] = True


class _UI:
    @staticmethod
    def tr(s):
        return s


class HeadlessSettings:
    """Duck-typed stand-in for the GUI SettingsPage."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.ui = _UI()

    def get_tool_selection(self, name):
        return {"detector": "RT-DETR-v2", "ocr": self.cfg["ocr_model"],
                "inpainter": self.cfg["inpainter"], "translator": "Custom"}.get(name)

    def is_gpu_enabled(self):
        return bool(self.cfg.get("use_gpu", True))

    def get_credentials(self, service=""):
        c = self.cfg
        if service in ("Open AI GPT",):
            return {"api_key": c.get("openai_key", "")}
        if service in ("Google Gemini",):
            return {"api_key": c.get("gemini_key", "")}
        if service in ("Microsoft Azure",):
            return {"api_key_ocr": c.get("azure_ocr_key", ""), "endpoint": c.get("azure_ocr_endpoint", "")}
        if service in ("Google Cloud",):
            return {"api_key": c.get("gcv_key", "")}
        return {}

    def get_llm_settings(self):
        return {"extra_context": self.cfg.get("extra_context", ""), "image_input_enabled": False,
                "temperature": 0.3}

    def get_hd_strategy_settings(self):
        return {"strategy": self.cfg.get("hd_strategy", "Resize"),
                "resize_limit": int(self.cfg.get("resize_limit", 1024)),
                "crop_margin": 512, "crop_trigger_size": 512}

    def is_logged_in(self):
        return True


class HeadlessMain:
    def __init__(self, settings):
        self.settings_page = settings
        self.lang_mapping = {}
        self.webtoon_mode = False
        self.blk_list = []

# ----------------------------------------------------------------------------
# Translator
# ----------------------------------------------------------------------------
PROVIDER_URLS = {
    "OpenAI": "https://api.openai.com/v1",
    "Gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "OpenRouter": "https://openrouter.ai/api/v1",
    "Groq": "https://api.groq.com/openai/v1",
    "DeepSeek": "https://api.deepseek.com/v1",
    "xAI Grok": "https://api.x.ai/v1",
    "Mistral": "https://api.mistral.ai/v1",
    "Moonshot": "https://api.moonshot.ai/v1",
    "Z.ai": "https://api.z.ai/api/paas/v4",
    "Qwen": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    "OpenCode": "https://opencode.ai/zen/v1",
}


class FatalTranslateError(RuntimeError):
    """Auth / endpoint problems - retrying every page would just waste time."""


def _encode_img(img_rgb, max_side=1280):
    im = Image.fromarray(img_rgb)
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def _parse_json(text):
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError("No JSON in model reply: " + text[:200])
    return json.loads(m.group(0))


class LLMTranslator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.provider = cfg["provider"]
        self.model = cfg["model"]
        self.key = cfg["api_key"]
        self.base = (cfg.get("custom_base_url") or PROVIDER_URLS.get(self.provider, "")).rstrip("/")
        self.history = []  # (src_json, out_json) of previous pages for consistency
        self.system = build_system_text(cfg)

    def _user_text(self, src_json):
        parts = []
        n = int(self.cfg.get("context_pages", 0))
        if n and self.history:
            ctx = "\n".join(f"SOURCE: {s}\nTRANSLATION: {t}" for s, t in self.history[-n:])
            parts.append("Previous pages (for consistency of names/tone, do NOT re-translate):\n" + ctx)
        parts.append("Translate this page:\n" + src_json)
        return "\n\n".join(parts)

    def _call_openai(self, user, img):
        content = [{"type": "text", "text": user}]
        if img is not None:
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}})
        payload = {"model": self.model, "temperature": float(self.cfg.get("temperature", 0.3)),
                   "messages": [{"role": "system", "content": self.system},
                                {"role": "user", "content": content if img is not None else user}]}
        h = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        r = requests.post(self.base + "/chat/completions", headers=h, json=payload, timeout=180)
        if r.status_code in (401, 403, 404):
            raise FatalTranslateError(f"HTTP {r.status_code}: {r.text[:300]}")
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
        return r.json()["choices"][0]["message"]["content"]

    def _call_claude(self, user, img):
        content = []
        if img is not None:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img}})
        content.append({"type": "text", "text": user})
        payload = {"model": self.model, "max_tokens": 4096, "temperature": float(self.cfg.get("temperature", 0.3)),
                   "system": self.system, "messages": [{"role": "user", "content": content}]}
        h = {"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        r = requests.post("https://api.anthropic.com/v1/messages", headers=h, json=payload, timeout=180)
        if r.status_code in (401, 403, 404):
            raise FatalTranslateError(f"HTTP {r.status_code}: {r.text[:300]}")
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
        return "".join(b.get("text", "") for b in r.json()["content"])

    def _google_free(self, texts):
        from deep_translator import GoogleTranslator
        tgt = self.cfg.get("google_target_code") or "en"
        gt = GoogleTranslator(source="auto", target=tgt)
        return {k: (gt.translate(v) if v.strip() else v) for k, v in texts.items()}

    def translate(self, texts: dict, page_img=None):
        if not texts:
            return {}
        if self.provider == "Google Translate (free)":
            return self._google_free(texts)
        src_json = json.dumps(texts, ensure_ascii=False)
        img = _encode_img(page_img) if (page_img is not None and self.cfg.get("send_image")) else None
        user = self._user_text(src_json)
        last = None
        for attempt in range(int(self.cfg.get("retries", 3))):
            try:
                out = self._call_claude(user, img) if self.provider == "Claude" else self._call_openai(user, img)
                data = _parse_json(out)
                res = {k: str(data.get(k, texts[k])) for k in texts}
                self.history.append((src_json, json.dumps(res, ensure_ascii=False)))
                return res
            except FatalTranslateError:
                raise
            except Exception as e:
                last = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Translation failed: {last}")

# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def _wrap(draw, text, font, max_w):
    words = text.split()
    if not words:
        return [""]
    lines, cur = [], words[0]
    for w in words[1:]:
        t = cur + " " + w
        if draw.textlength(t, font=font) <= max_w:
            cur = t
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    # hard-break single words wider than the box
    out = []
    for ln in lines:
        if draw.textlength(ln, font=font) <= max_w or len(ln) < 4:
            out.append(ln)
            continue
        piece = ""
        for ch in ln:
            if draw.textlength(piece + ch + "-", font=font) > max_w and piece:
                out.append(piece + "-")
                piece = ch
            else:
                piece += ch
        out.append(piece)
    return out


def _fit(draw, text, font_path, w, h, max_fs, min_fs, spacing, stroke, layout):
    lo, hi, best = min_fs, max_fs, None
    while lo <= hi:
        fs = (lo + hi) // 2
        f = ImageFont.truetype(font_path, fs, layout_engine=layout)
        lines = _wrap(draw, text, f, w)
        lh = fs * spacing
        tw = max(draw.textlength(l, font=f) for l in lines) + 2 * stroke
        th = lh * len(lines) + 2 * stroke
        widest_word = max(draw.textlength(x, font=f) for x in text.split()) if text.split() else 0
        if th <= h and tw <= w + 2 and widest_word <= w:
            best = (fs, f, lines)
            lo = fs + 1
        else:
            hi = fs - 1
    if best is None:
        f = ImageFont.truetype(font_path, min_fs, layout_engine=layout)
        best = (min_fs, f, _wrap(draw, text, f, w))
    return best


def render_page(img_rgb, blocks, cfg):
    im = Image.fromarray(img_rgb).convert("RGB")
    draw = ImageDraw.Draw(im)
    layout = ImageFont.Layout.RAQM if (cfg.get("use_raqm") and ImageFont.core.HAVE_RAQM) else ImageFont.Layout.BASIC
    spacing = float(cfg.get("line_spacing", 1.15))
    for blk in blocks:
        text = (blk.translation or "").strip()
        if len(text) < 2 and not text.isalnum():
            continue
        if cfg.get("upper_case"):
            text = text.upper()
        x1, y1, x2, y2 = [int(v) for v in blk.xyxy[:4]]
        # prefer the bubble area for horizontal targets when it is clearly bigger
        if cfg.get("use_bubble_area", True) and getattr(blk, "bubble_xyxy", None) is not None and blk.text_class == "text_bubble":
            bx1, by1, bx2, by2 = [int(v) for v in blk.bubble_xyxy[:4]]
            bw, bh = bx2 - bx1, by2 - by1
            ix, iy = int(bw * 0.15), int(bh * 0.18)
            cx1, cy1, cx2, cy2 = bx1 + ix, by1 + iy, bx2 - ix, by2 - iy
            if (cx2 - cx1) * (cy2 - cy1) > (x2 - x1) * (y2 - y1):
                x1, y1, x2, y2 = min(x1, cx1), min(y1, cy1), max(x2, cx2), max(y2, cy2)
                x1, y1, x2, y2 = max(x1, bx1), max(y1, by1), min(x2, bx2), min(y2, by2)
        w, h = max(10, x2 - x1), max(10, y2 - y1)
        stroke = int(cfg.get("outline_width", 2)) if cfg.get("outline", True) else 0
        fs, font, lines = _fit(draw, text, cfg["font_path"], w, h, int(cfg.get("max_font_size", 40)),
                               int(cfg.get("min_font_size", 10)), spacing, stroke, layout)
        lh = fs * spacing
        total_h = lh * len(lines)
        y = y1 + (h - total_h) / 2
        color = cfg.get("font_color", "#000000")
        if cfg.get("auto_color") and getattr(blk, "font_color", None):
            fc = blk.font_color
            if isinstance(fc, (tuple, list)) and len(fc) >= 3:
                color = tuple(int(c) for c in fc[:3])
        outline_color = cfg.get("outline_color", "#FFFFFF")
        if isinstance(color, tuple) and sum(color) < 200 * 3 // 2:
            outline_color = "#FFFFFF"
        elif isinstance(color, tuple):
            outline_color = "#000000"
        for ln in lines:
            lw = draw.textlength(ln, font=font)
            x = x1 + (w - lw) / 2
            draw.text((x, y), ln, font=font, fill=color, stroke_width=stroke, stroke_fill=outline_color)
            y += lh
    return np.array(im)


# ----------------------------------------------------------------------------
# Tall-strip (manhwa / webtoon) handling
# ----------------------------------------------------------------------------
def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def plan_chunks(img_rgb, ratio=2.0, trigger=2.6):
    """Split a very tall image into [(y0, y1), ...] cutting at quiet (low-detail) rows so
    speech bubbles are not sliced. Normal-shaped pages come back as a single chunk."""
    h, w = img_rgb.shape[:2]
    if h <= w * trigger:
        return [(0, h)]
    target = int(w * ratio)
    gray = np.asarray(Image.fromarray(img_rgb).convert("L"), dtype=np.float32)
    busy = gray[:, :: max(1, w // 256)].std(axis=1)               # per-row detail
    k = 9
    busy = np.convolve(busy, np.ones(k) / k, mode="same")        # smooth a bit
    cuts, start = [], 0
    while h - start > target * 1.25:
        lo, hi = start + int(target * 0.6), start + target
        cut = lo + int(np.argmin(busy[lo:hi]))
        cuts.append((start, cut))
        start = cut
    cuts.append((start, h))
    return cuts


# ----------------------------------------------------------------------------
# OSB transparent blur
# ----------------------------------------------------------------------------
OSB_BLUR = {"light": 0.12, "medium": 0.22, "strong": 0.40}   # sigma as a share of text size


def _osb_box(b, W, H):
    x1, y1, x2, y2 = [int(v) for v in b.xyxy[:4]]
    pad = 6
    return max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)


def blur_osb(img, blks, level):
    """KineMaster-style see-through blur patch, only over text outside speech bubbles."""
    import cv2
    out = img.copy()
    H, W = img.shape[:2]
    for b in blks:
        x1, y1, x2, y2 = _osb_box(b, W, H)
        w, h = x2 - x1, y2 - y1
        if w < 2 or h < 2:
            continue
        sigma = max(3.0, min(w, h, 160) * OSB_BLUR[level])
        m = int(sigma * 2)                       # blur with surrounding context
        ax1, ay1, ax2, ay2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
        soft = cv2.GaussianBlur(np.ascontiguousarray(out[ay1:ay2, ax1:ax2]), (0, 0), sigma)
        soft = soft[y1 - ay1:y2 - ay1, x1 - ax1:x2 - ax1]
        alpha = np.zeros((h, w), np.float32)     # feathered edges
        e = max(1, min(6, w // 4, h // 4))
        alpha[e:h - e, e:w - e] = 1
        alpha = cv2.GaussianBlur(alpha, (0, 0), e / 2 + 0.5)[..., None]
        roi = out[y1:y2, x1:x2]
        out[y1:y2, x1:x2] = (soft * alpha + roi * (1 - alpha) + 0.5).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
class Pipeline:
    """mode: "auto"   = detect + OCR + LLM translate + clean + render (API providers)
             "ocr"    = manual pass 1: detect + OCR only, state saved to disk
             "render" = manual pass 2: clean + render from saved state + user's translations"""
    def __init__(self, cfg, mode="auto"):
        self.cfg = cfg
        self.mode = mode
        bootstrap(cfg["repo_dir"], cfg.get("backend", "onnx"))
        from modules.detection.factory import DetectionEngineFactory
        from modules.ocr.processor import OCRProcessor
        from pipeline.inpainting import InpaintingHandler, call_inpaint_image
        from modules.utils.pipeline_config import get_config
        from modules.utils.image_utils import generate_mask
        from modules.utils.textblock import sort_blk_list
        from modules.rendering.render import get_best_render_area
        from modules.detection.script_detection import ScriptDetector
        import imkit as imk
        self._DetectionEngineFactory, self._OCRProcessor, self._ScriptDetector = \
            DetectionEngineFactory, OCRProcessor, ScriptDetector
        self.imk = imk
        self.settings = HeadlessSettings(cfg)
        self.main = HeadlessMain(self.settings)
        t = time.time()
        self.detector = self.ocr = self.script_detector = None
        if mode in ("auto", "ocr"):
            self._load_analysis()
        self.inpainter = None
        if mode in ("auto", "render"):
            print("[ct] loading inpainter...", flush=True)
            self.inpainter = InpaintingHandler(self.main)
        self.call_inpaint = call_inpaint_image
        self.get_config = get_config
        self.generate_mask = generate_mask
        self.sort_blk_list = sort_blk_list
        self.best_area = get_best_render_area
        self.translator = LLMTranslator(cfg) if mode == "auto" else None
        self.pool = ThreadPoolExecutor(max_workers=2)
        print(f"[ct] models ready in {time.time()-t:.1f}s", flush=True)

    def _load_analysis(self):
        """Detector + OCR (loaded lazily in render mode, only if the saved state can't be reused)."""
        if self.detector is not None:
            return
        print("[ct] loading detector + OCR...", flush=True)
        self.detector = self._DetectionEngineFactory.create_engine(
            self.settings, "RT-DETR-v2", self.cfg.get("backend", "onnx"))
        self.ocr = self._OCRProcessor()
        self.ocr.initialize(self.main, self.cfg["source_lang"])
        self.script_detector = self._ScriptDetector() if self.cfg["source_lang"] == "Auto" else None

    # -- stage 1: detect + OCR --------------------------------------------------
    def analyze_image(self, img):
        """-> (blocks with .text, timings). Deterministic for the same image."""
        self._load_analysis()
        T = {}
        t = time.time()
        blks = self.detector.detect(img)
        T["detect"] = time.time() - t
        if not blks:
            return [], T
        if self.script_detector:
            self.script_detector.annotate_blocks(img, blks)
        t = time.time()
        self.ocr.process(img, blks)
        blks = self.sort_blk_list(blks, self.cfg["source_lang"] == "Japanese")
        T["ocr"] = time.time() - t
        blks = [b for b in blks if b.text and any(ch.isalnum() for ch in b.text)]
        return blks, T

    # -- stage 2: mask + inpaint (+ OSB blur) -----------------------------------
    def clean_image(self, img, blks):
        mask = self.generate_mask(img, blks)
        level = self.cfg.get("osb_blur", "off")
        osb = [b for b in blks if getattr(b, "text_class", "") != "text_bubble"] if level in OSB_BLUR else []
        if osb:                                  # blur these instead of cleaning them
            mask = mask.copy()
            for b in osb:
                x1, y1, x2, y2 = _osb_box(b, img.shape[1], img.shape[0])
                mask[y1:y2, x1:x2] = 0
        if mask.any():
            clean = self.call_inpaint(self.inpainter, img, mask, self.get_config(self.settings), blk_list=blks)
            clean = self.imk.convert_scale_abs(clean)
        else:                                    # everything on this page is being blurred
            clean = img.copy()
        if osb:
            clean = blur_osb(clean, osb, level)
        return clean

    def process_image(self, img):
        T = {}
        blks, T = self.analyze_image(img)
        if not blks:
            return img, [], T
        texts = {f"block_{i}": b.text for i, b in enumerate(blks)}

        # translation (network) runs in parallel with inpainting (CPU)
        t_tr = time.time()
        fut = self.pool.submit(self.translator.translate, texts, img)
        t = time.time()
        try:
            clean = self.clean_image(img, blks)
        except Exception:
            fut.cancel()
            raise
        T["inpaint"] = time.time() - t
        tr = fut.result()
        T["translate"] = time.time() - t_tr
        for i, b in enumerate(blks):
            b.translation = tr.get(f"block_{i}", "")
        t = time.time()
        self.best_area(blks, img, clean)
        out = render_page(clean, blks, self.cfg)
        T["render"] = time.time() - t
        return out, blks, T

    def process_page(self, img):
        """Like process_image, but cuts very tall strips into bubble-safe chunks first."""
        if not self.cfg.get("split_strips", True):
            return self.process_image(img)
        chunks = plan_chunks(img, float(self.cfg.get("chunk_ratio", 2.0)))
        if len(chunks) == 1:
            return self.process_image(img)
        outs, all_blks, TT = [], [], {}
        for (y0, y1) in chunks:
            o, b, T = self.process_image(np.ascontiguousarray(img[y0:y1]))
            outs.append(o)
            all_blks += b
            for k, v in T.items():
                TT[k] = TT.get(k, 0.0) + v
        return np.concatenate(outs, axis=0), all_blks, TT

    # -- manual mode ------------------------------------------------------------
    def chunks_for(self, img):
        if not self.cfg.get("split_strips", True):
            return [(0, img.shape[0])]
        return plan_chunks(img, float(self.cfg.get("chunk_ratio", 2.0)))

    def ocr_page(self, img):
        """Manual pass 1 for one page -> (chunks, [blocks per chunk], timings)."""
        chunks = self.chunks_for(img)
        per_chunk, TT = [], {}
        for (y0, y1) in chunks:
            blks, T = self.analyze_image(np.ascontiguousarray(img[y0:y1]))
            per_chunk.append(blks)
            for k, v in T.items():
                TT[k] = TT.get(k, 0.0) + v
        return chunks, per_chunk, TT

    def render_from_state(self, img, meta, per_chunk, tr):
        """Manual pass 2 for one page. tr = {block id: translation}. Blocks without a translation are
        left untouched (not cleaned) so the page never ends up with an empty bubble."""
        ids = [b["id"] for b in meta["blocks"]]
        chunks = [(c["y0"], c["y1"]) for c in meta["chunks"]]
        k, skipped, outs = 0, 0, []
        for (y0, y1), blks in zip(chunks, per_chunk):
            sub = np.ascontiguousarray(img[y0:y1])
            keep = []
            for b in blks:
                text = str(tr.get(ids[k]) or "").strip()
                k += 1
                if text:
                    b.translation = text
                    keep.append(b)
                else:
                    skipped += 1
            if keep:
                clean = self.clean_image(sub, keep)
                self.best_area(keep, sub, clean)
                outs.append(render_page(clean, keep, self.cfg))
            else:
                outs.append(sub)
        return (outs[0] if len(outs) == 1 else np.concatenate(outs, axis=0)), skipped, k


def _save(arr, dst, cfg):
    pim = Image.fromarray(arr)
    ext = os.path.splitext(dst)[1].lower()
    if ext in (".jpg", ".jpeg"):
        pim.save(dst, quality=int(cfg.get("jpg_quality", 92)))
    elif ext == ".webp":
        pim.save(dst, quality=int(cfg.get("jpg_quality", 92)))
    else:
        pim.save(dst)


def run_dir(cfg, in_dir, out_dir, report_path=None):
    """Translate every image in in_dir (flat, already ordered) -> same file names in out_dir."""
    Image.MAX_IMAGE_PIXELS = None
    files = sorted([f for f in os.listdir(in_dir) if f.lower().endswith(IMG_EXT)], key=natural_key)
    if not files:
        print("[ct] no images found", flush=True)
        return 2
    os.makedirs(out_dir, exist_ok=True)
    try:
        pipe = Pipeline(cfg)
    except Exception as e:
        traceback.print_exc()
        print(f"[ct] ENGINE INIT FAILED (models download / dependency problem): {e}", flush=True)
        return 5
    n, fails, times, log = len(files), [], [], {}
    fatal = None
    for i, rel in enumerate(files, 1):
        p, dst = os.path.join(in_dir, rel), os.path.join(out_dir, rel)
        t0, status = time.time(), "ok"
        T, blks = {}, []
        try:
            img = pipe.imk.read_image(p)
            if img.ndim == 2:
                img = np.stack([img] * 3, -1)
            img = img[..., :3]
            out, blks, T = pipe.process_page(img)
            _save(out, dst, cfg)
            log[rel] = [{"src": b.text, "tr": b.translation} for b in blks]
        except FatalTranslateError as e:
            fatal = str(e)
            status = f"FATAL: {e}"
            print(f"[ct] {i}/{n} {rel} | {status}", flush=True)
            break
        except Exception as e:
            status = f"ERROR: {e}"
            fails.append((rel, str(e)[:300]))
            if cfg.get("debug"):
                traceback.print_exc()
            shutil.copy(p, dst)          # keep the chapter complete: original page
        dt = time.time() - t0
        times.append(dt)
        avg = sum(times) / len(times)
        stages = " ".join(f"{k}:{v:.1f}s" for k, v in T.items())
        print(f"[ct] {i}/{n} {rel} | {dt:.1f}s ({stages}) | blocks:{len(blks)} | avg {avg:.1f}s | "
              f"ETA {avg*(n-i)/60:.1f}m | {status}", flush=True)
    if report_path:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump({"pages": n, "failed": fails, "fatal": fatal, "texts": log}, f, ensure_ascii=False)
    if fatal:
        print("[ct] STOPPED: " + fatal, flush=True)
        return 4
    if fails and len(fails) == n:
        print("[ct] ALL pages failed. Last error: " + fails[-1][1], flush=True)
        return 3
    if fails:
        print(f"[ct] WARNING: {len(fails)}/{n} page(s) failed and were kept untranslated", flush=True)
    return 0


# ----------------------------------------------------------------------------
# Manual (JSON) mode: pass 1 = detect + OCR -> JSON for the user, pass 2 = clean + render
# ----------------------------------------------------------------------------
def _list_images(in_dir):
    return sorted([f for f in os.listdir(in_dir) if f.lower().endswith(IMG_EXT)], key=natural_key)


def _read_rgb(pipe, p):
    img = pipe.imk.read_image(p)
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    return img[..., :3]


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def run_ocr_dir(cfg, in_dir, state_dir, texts_out, report_path=None):
    """Manual pass 1. Writes <state_dir>/<page>.meta.json (+ .pkl with the detected blocks) per page and
    texts_out = the JSON the user translates."""
    import pickle
    Image.MAX_IMAGE_PIXELS = None
    files = _list_images(in_dir)
    if not files:
        print("[ct] no images found", flush=True)
        return 2
    os.makedirs(state_dir, exist_ok=True)
    try:
        pipe = Pipeline(cfg, "ocr")
    except Exception as e:
        traceback.print_exc()
        print(f"[ct] ENGINE INIT FAILED (models download / dependency problem): {e}", flush=True)
        return 5
    n, fails, times, pages = len(files), [], [], []
    prefix = f"f{int(cfg.get('file_index', 1))}_" if int(cfg.get("total_files", 1)) > 1 else ""
    for i, rel in enumerate(files, 1):
        t0, status, T = time.time(), "ok", {}
        meta = {"page": rel, "chunks": [], "blocks": [], "pickled": False}
        try:
            img = _read_rgb(pipe, os.path.join(in_dir, rel))
            chunks, per_chunk, T = pipe.ocr_page(img)
            meta["chunks"] = [{"y0": int(a), "y1": int(b)} for a, b in chunks]
            k = 0
            for blks in per_chunk:
                for b in blks:
                    k += 1
                    meta["blocks"].append({
                        "id": f"{prefix}p{i}_b{k}", "text": b.text.strip(),
                        "type": "bubble" if getattr(b, "text_class", "") == "text_bubble" else "other"})
            pkl = os.path.join(state_dir, rel + ".pkl")
            try:
                with open(pkl, "wb") as f:
                    pickle.dump(per_chunk, f, protocol=4)
                meta["pickled"] = True
            except Exception as e:           # render pass will re-detect instead (deterministic)
                print(f"[ct] note: could not pickle blocks of {rel}: {e}", flush=True)
                if os.path.exists(pkl):
                    os.remove(pkl)
        except Exception as e:
            status = f"ERROR: {e}"
            fails.append((rel, str(e)[:300]))
            meta = {"page": rel, "chunks": [], "blocks": [], "pickled": False, "error": str(e)[:300]}
            if cfg.get("debug"):
                traceback.print_exc()
        _write_json(os.path.join(state_dir, rel + ".meta.json"), meta)   # also the progress marker
        pages.append({"page": rel, "blocks": [dict(b, translation="") for b in meta["blocks"]]})
        dt = time.time() - t0
        times.append(dt)
        avg = sum(times) / len(times)
        stages = " ".join(f"{k}:{v:.1f}s" for k, v in T.items())
        print(f"[ct] OCR {i}/{n} {rel} | {dt:.1f}s ({stages}) | blocks:{len(meta['blocks'])} | avg {avg:.1f}s | "
              f"ETA {avg*(n-i)/60:.1f}m | {status}", flush=True)
    _write_json(texts_out, {"instructions": build_system_text(cfg, manual=True),
                            "job": cfg.get("job", {}), "pages": pages})
    if report_path:
        _write_json(report_path, {"pages": n, "failed": fails, "fatal": None,
                                  "blocks": sum(len(p["blocks"]) for p in pages)})
    if fails and len(fails) == n:
        print("[ct] ALL pages failed. Last error: " + fails[-1][1], flush=True)
        return 3
    if fails:
        print(f"[ct] WARNING: {len(fails)}/{n} page(s) failed OCR and will stay untranslated", flush=True)
    return 0


def run_render_dir(cfg, in_dir, out_dir, state_dir, translations_path, report_path=None):
    """Manual pass 2. translations_path = flat JSON {block id: translated text}."""
    import pickle
    Image.MAX_IMAGE_PIXELS = None
    files = _list_images(in_dir)
    if not files:
        print("[ct] no images found", flush=True)
        return 2
    os.makedirs(out_dir, exist_ok=True)
    with open(translations_path, encoding="utf-8") as f:
        tr = json.load(f)
    try:
        pipe = Pipeline(cfg, "render")
    except Exception as e:
        traceback.print_exc()
        print(f"[ct] ENGINE INIT FAILED (models download / dependency problem): {e}", flush=True)
        return 5
    n, fails, times, log = len(files), [], [], {}
    for i, rel in enumerate(files, 1):
        p, dst = os.path.join(in_dir, rel), os.path.join(out_dir, rel)
        t0, status, skipped, total = time.time(), "ok", 0, 0
        try:
            mp = os.path.join(state_dir, rel + ".meta.json")
            if not os.path.exists(mp):
                raise RuntimeError("no pass-1 data for this page")
            with open(mp, encoding="utf-8") as f:
                meta = json.load(f)
            if not meta["blocks"]:                      # nothing detected (or OCR failed): keep the page
                shutil.copy(p, dst)
                status = "no text" if not meta.get("error") else "kept original (OCR had failed)"
            else:
                img = _read_rgb(pipe, p)
                per_chunk = None
                pkl = os.path.join(state_dir, rel + ".pkl")
                if meta.get("pickled") and os.path.exists(pkl):
                    try:
                        with open(pkl, "rb") as f:
                            per_chunk = pickle.load(f)
                    except Exception as e:
                        print(f"[ct] note: saved blocks of {rel} unreadable ({e}), re-detecting", flush=True)
                if per_chunk is None:                   # fallback: detection + OCR are deterministic
                    _, per_chunk, _ = pipe.ocr_page(img)
                if sum(len(c) for c in per_chunk) != len(meta["blocks"]):
                    raise RuntimeError("block count differs from pass 1")
                out, skipped, total = pipe.render_from_state(img, meta, per_chunk, tr)
                _save(out, dst, cfg)
            log[rel] = [{"id": b["id"], "src": b["text"], "tr": tr.get(b["id"], "")} for b in meta["blocks"]]
        except Exception as e:
            status = f"ERROR: {e}"
            fails.append((rel, str(e)[:300]))
            if cfg.get("debug"):
                traceback.print_exc()
            shutil.copy(p, dst)          # keep the chapter complete: original page
        dt = time.time() - t0
        times.append(dt)
        avg = sum(times) / len(times)
        print(f"[ct] {i}/{n} {rel} | {dt:.1f}s | blocks:{total} untranslated:{skipped} | avg {avg:.1f}s | "
              f"ETA {avg*(n-i)/60:.1f}m | {status}", flush=True)
    if report_path:
        _write_json(report_path, {"pages": n, "failed": fails, "fatal": None, "texts": log})
    if fails and len(fails) == n:
        print("[ct] ALL pages failed. Last error: " + fails[-1][1], flush=True)
        return 3
    if fails:
        print(f"[ct] WARNING: {len(fails)}/{n} page(s) failed and were kept untranslated", flush=True)
    return 0


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--mode", choices=["auto", "ocr", "render"], default="auto",
                    help="auto = LLM translate | ocr = manual pass 1 | render = manual pass 2")
    ap.add_argument("--state", default=None, help="manual mode: dir for pass-1 data (written by ocr, read by render)")
    ap.add_argument("--texts-out", default=None, help="ocr mode: JSON file for the user to translate")
    ap.add_argument("--translations", default=None, help="render mode: flat JSON {block id: translation}")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["repo_dir"] = os.path.abspath(a.repo)   # bootstrap() chdirs into the repo, so keep every path absolute
    cfg["api_key"] = os.environ.get("CT_API_KEY", "") or cfg.get("api_key", "")
    cfg["openai_key"] = cfg["gemini_key"] = cfg["api_key"]
    import warnings, logging
    warnings.filterwarnings("ignore")
    logging.getLogger().setLevel(logging.ERROR)
    ab = lambda x: os.path.abspath(x) if x else None
    if a.mode == "ocr":
        sys.exit(run_ocr_dir(cfg, ab(a.input), ab(a.state), ab(a.texts_out), ab(a.report)))
    if a.mode == "render":
        sys.exit(run_render_dir(cfg, ab(a.input), ab(a.output), ab(a.state), ab(a.translations), ab(a.report)))
    sys.exit(run_dir(cfg, ab(a.input), ab(a.output), ab(a.report)))


if __name__ == "__main__":
    main()
