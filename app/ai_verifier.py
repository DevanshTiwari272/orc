"""Multimodal AI handwriting interpretation & self-verification layer for SpareLink.

Supports NVIDIA NIM (OpenAI-compatible multimodal endpoint) and Google Gemini.
Never fabricates missing part numbers, brands, quantities, or confidence values.
"""

import base64
import io
import json
import logging
import re

import httpx
from PIL import Image, ImageOps

from .config import get_ai_settings
from .parser import (
    LOOKALIKE,
    _enrich_with_catalog,
    assign_sequences,
    detect_script_language,
    normalise_multilingual_text,
    normalise_part,
)

logger = logging.getLogger("sparelink.ai")

_DISCOVERED_GEMINI_MODEL: str | None = None
_PREFERRED_GEMINI_MODELS = (
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
)

PROMPT_TEMPLATE = (
    "You are a multimodal document intelligence & handwriting recognition specialist for SpareLink (industrial spare parts).\n"
    "Examine the COMPLETE image visually and contextually, preserving exact visual reading order (top-to-bottom, left-to-right, or RTL if applicable).\n"
    "Baseline OCR context: {ocr_summary}\n"
    "Rules:\n"
    "1. Distinguish spare-part vendor notes (even extremely messy Hindi/Marathi/English/Hinglish handwriting, unstructured lists, crossed-out words, overwrites, insertions, multiple items on one line), printed parts lists, labels, catalogs, or spare-part photos from unrelated uploads (poems, essays, schoolwork, personal notes, random screenshots/landscapes).\n"
    "2. If unrelated, set classification='unrelated', document_type='unrelated', entries=[].\n"
    "3. Keep original script in 'orig' (e.g. Devanagari 'बोल्ट M8'), provide 'translit' if non-Latin, and English spare-part meaning in 'norm' (e.g. 'Bolt M8').\n"
    "4. Detect deliberately crossed-out words ('crossed': true) vs overwritten corrections ('corr' + 'corr_ok': true). Never drop crossed-out entries silently; retain them in original sequence.\n"
    "5. NEVER invent unseen quantities, brands, or manufacturer part numbers. Never use price/MRP or serial row numbers as quantity. Set unknown confidence to null.\n"
    "6. Watch O/0, I/1, S/5, B/8, Z/2, M/N carefully.\n"
    "Return ONLY valid JSON matching:\n"
    '{{"classification":"spare_part"|"unrelated"|"uncertain",'
    '"document_type":"handwritten_vendor_note"|"printed_parts_list"|"industrial_label"|"parts_catalog"|"physical_spare_part"|"unrelated",'
    '"detected_languages":["en"],'
    '"reading_direction":"ltr"|"rtl",'
    '"confidence":null,'
    '"reason":"brief",'
    '"matches_ocr":true,'
    '"suggested_corrections":{{"name":null,"brand":null,"part_number_issue":null}},'
    '"entries":[{{"seq":1,"orig":"","translit":null,"norm":"","cat":"","b":"","p":"","sz":"","len":null,"q":null,"lang":"en","crossed":false,"corr":null,"corr_ok":false,"conf":null,"bbox":null,"unc":[]}}]}}'
)

# Gemini constrained JSON output schema. Keep this aligned with _parse_ai_json.
GEMINI_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "classification": {"type": "STRING", "enum": ["spare_part", "unrelated", "uncertain"]},
        "document_type": {"type": "STRING"},
        "detected_languages": {"type": "ARRAY", "items": {"type": "STRING"}},
        "reading_direction": {"type": "STRING", "enum": ["ltr", "rtl"]},
        "confidence": {"type": "NUMBER", "nullable": True},
        "reason": {"type": "STRING"},
        "matches_ocr": {"type": "BOOLEAN"},
        "suggested_corrections": {
            "type": "OBJECT",
            "properties": {
                "name": {"type": "STRING", "nullable": True},
                "brand": {"type": "STRING", "nullable": True},
                "part_number_issue": {"type": "STRING", "nullable": True},
            },
            "required": ["name", "brand", "part_number_issue"],
        },
        "entries": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "seq": {"type": "INTEGER"},
                    "orig": {"type": "STRING"},
                    "translit": {"type": "STRING", "nullable": True},
                    "norm": {"type": "STRING"},
                    "cat": {"type": "STRING"},
                    "b": {"type": "STRING"},
                    "p": {"type": "STRING"},
                    "sz": {"type": "STRING"},
                    "len": {"type": "INTEGER", "nullable": True},
                    "q": {"type": "INTEGER", "nullable": True},
                    "lang": {"type": "STRING"},
                    "crossed": {"type": "BOOLEAN"},
                    "corr": {"type": "STRING", "nullable": True},
                    "corr_ok": {"type": "BOOLEAN"},
                    "conf": {"type": "NUMBER", "nullable": True},
                    "bbox": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                    "unc": {"type": "ARRAY", "items": {"type": "STRING"}},
                },
                "required": ["seq", "orig", "translit", "norm", "cat", "b", "p", "sz", "len", "q", "lang", "crossed", "corr", "corr_ok", "conf", "bbox", "unc"],
            },
        },
    },
    "required": ["classification", "document_type", "detected_languages", "reading_direction", "confidence", "reason", "matches_ocr", "suggested_corrections", "entries"],
}


def reset_model_cache() -> None:
    global _DISCOVERED_GEMINI_MODEL
    _DISCOVERED_GEMINI_MODEL = None


def _resolve_gemini_model(settings: dict) -> str:
    global _DISCOVERED_GEMINI_MODEL
    if settings.get("model_explicit"):
        return settings["model"]
    if _DISCOVERED_GEMINI_MODEL:
        return _DISCOVERED_GEMINI_MODEL

    url = "https://generativelanguage.googleapis.com/v1beta/models"
    try:
        with httpx.Client(timeout=min(8.0, settings["timeout"])) as client:
            resp = client.get(url, headers={"x-goog-api-key": settings["api_key"]})
            if resp.status_code == 200:
                models = resp.json().get("models") or []
                supported = {
                    m.get("name", "").removeprefix("models/")
                    for m in models
                    if "generateContent" in (m.get("supportedGenerationMethods") or [])
                }
                for cand in _PREFERRED_GEMINI_MODELS:
                    if cand in supported:
                        _DISCOVERED_GEMINI_MODEL = cand
                        return cand
    except Exception:
        pass
    _DISCOVERED_GEMINI_MODEL = settings["model"]
    return _DISCOVERED_GEMINI_MODEL


def prepare_image_for_api(
    image_bytes: bytes, max_side: int = 1600, quality: int = 86
) -> tuple[str, str]:
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


def _crop_region_for_api(image_bytes: bytes, bbox: list[int]) -> tuple[str, str] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        bx, by, bw, bh = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if bw <= 0 or bh <= 0:
        return None
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        iw, ih = img.size
        pad = 25.0
        x0 = max(0, int(((bx - pad) / 1000.0) * iw))
        y0 = max(0, int(((by - pad) / 1000.0) * ih))
        x1 = min(iw, int(((bx + bw + pad) / 1000.0) * iw))
        y1 = min(ih, int(((by + bh + pad) / 1000.0) * ih))
        if x1 - x0 < 12 or y1 - y0 < 12:
            return None
        crop = img.crop((x0, y0, x1, y1))
        if max(crop.size) < 600:
            scale = min(3.0, 600.0 / max(crop.size))
            crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=90, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


def _build_prompt(ocr_lines: list[str], parsed_items: list[dict]) -> str:
    if not ocr_lines:
        ocr_text = "(local OCR extracted no clear text; examine image directly)"
    elif len(ocr_lines) <= 12:
        ocr_text = " | ".join(ocr_lines)[:700]
    else:
        ocr_text = (
            f"{len(ocr_lines)} OCR lines, {len(parsed_items)} locally parsed. "
            "Sample: " + " | ".join(ocr_lines[:6])[:350]
        )
    return PROMPT_TEMPLATE.format(ocr_summary=ocr_text)


def _clean_opt_str(val, max_len: int) -> str | None:
    if val is None:
        return None
    text = str(val).strip()
    if not text or text.lower() in {"null", "none", "n/a", "unknown"}:
        return None
    return text[:max_len]


def _clean_int_opt(val, max_val: int = 1_000_000) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        q = int(float(val))
        return q if 0 <= q <= max_val else None
    except (TypeError, ValueError):
        return None


def _clean_conf_01(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        c = float(val)
        if c > 1.0:
            c = c / 100.0
        return round(max(0.0, min(1.0, c)), 2)
    except (TypeError, ValueError):
        return None


def _clean_bbox(val) -> list[int] | None:
    if not isinstance(val, (list, tuple)) or len(val) != 4:
        return None
    try:
        nums = [max(0, min(1000, int(float(v)))) for v in val]
        return nums if nums[2] > 0 and nums[3] > 0 else None
    except (TypeError, ValueError):
        return None


def _parse_ai_json(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I | re.S).strip()
    data = json.loads(cleaned)
    classification = str(data.get("classification", "uncertain")).strip().lower()
    if classification not in {"spare_part", "unrelated", "uncertain"}:
        classification = "uncertain"
    doc_type = str(data.get("document_type", "unknown")).strip().lower() or "unknown"
    langs = [str(l).strip().lower() for l in (data.get("detected_languages") or []) if str(l).strip()]
    reading_dir = str(data.get("reading_direction", "ltr")).strip().lower()
    if reading_dir not in {"ltr", "rtl"}:
        reading_dir = "ltr"

    confidence = _clean_conf_01(data.get("confidence"))
    reason = str(data.get("reason", "")).strip()[:220]
    matches_ocr = bool(data.get("matches_ocr", True))
    corr_raw = data.get("suggested_corrections") or {}
    if not isinstance(corr_raw, dict):
        corr_raw = {}
    corrections = {
        "name": _clean_opt_str(corr_raw.get("name"), 80),
        "brand": _clean_opt_str(corr_raw.get("brand"), 60),
        "part_number_issue": _clean_opt_str(corr_raw.get("part_number_issue"), 140),
    }

    raw_entries = data.get("entries") if "entries" in data else (data.get("items") or [])
    if not isinstance(raw_entries, list):
        raw_entries = []
    parsed_entries: list[dict] = []
    for idx, raw_item in enumerate(raw_entries[:100], start=1):
        if not isinstance(raw_item, dict):
            continue
        orig = _clean_opt_str(raw_item.get("orig") or raw_item.get("original_text"), 180) or ""
        norm = _clean_opt_str(
            raw_item.get("norm") or raw_item.get("normalized_name") or raw_item.get("n") or raw_item.get("name"),
            100,
        ) or ""
        translit = _clean_opt_str(raw_item.get("translit") or raw_item.get("transliteration"), 120)
        cat = (_clean_opt_str(raw_item.get("cat") or raw_item.get("category"), 40) or "").lower()
        brand = _clean_opt_str(raw_item.get("b") or raw_item.get("brand"), 60) or ""
        part = _clean_opt_str(
            raw_item.get("p") or raw_item.get("part_number") or raw_item.get("manufacturer_part_number"),
            100,
        ) or ""
        size = (_clean_opt_str(raw_item.get("sz") or raw_item.get("size"), 40) or "").upper()
        length_mm = _clean_int_opt(raw_item.get("len") if "len" in raw_item else raw_item.get("length_mm"), 100_000)
        qty = _clean_int_opt(raw_item.get("q") if "q" in raw_item else raw_item.get("quantity"))
        lang = (_clean_opt_str(raw_item.get("lang") or raw_item.get("language"), 16) or "").lower()
        if not lang:
            lang = detect_script_language(orig or norm)
        crossed = bool(raw_item.get("crossed") if "crossed" in raw_item else raw_item.get("crossed_out", False))
        corr = _clean_opt_str(raw_item.get("corr") or raw_item.get("corrected_text"), 120)
        corr_ok = bool(raw_item.get("corr_ok") if "corr_ok" in raw_item else raw_item.get("correction_supported", False))
        e_conf = _clean_conf_01(raw_item.get("conf") if "conf" in raw_item else raw_item.get("confidence"))
        bbox = _clean_bbox(raw_item.get("bbox") or raw_item.get("source_region"))
        unc = [str(u).strip() for u in (raw_item.get("unc") or raw_item.get("uncertainty_reasons") or []) if str(u).strip()]

        if orig or norm or part:
            seq = _clean_int_opt(raw_item.get("seq") or raw_item.get("sequence"), 1000) or idx
            parsed_entries.append({
                "sequence": seq,
                "original_text": orig or norm,
                "transliteration": translit,
                "name": norm or normalise_multilingual_text(orig),
                "normalized_name": norm or normalise_multilingual_text(orig),
                "category": cat,
                "brand": brand,
                "part_number": part.upper(),
                "size": size,
                "length_mm": length_mm,
                "quantity": qty,
                "language": lang,
                "crossed_out": crossed,
                "corrected_text": corr,
                "correction_supported": corr_ok,
                "confidence": round(e_conf * 100, 1) if e_conf is not None else None,
                "source_region": bbox,
                "ai_uncertainty": unc,
            })

    parsed_entries.sort(key=lambda e: e["sequence"])
    return {
        "status": "ok",
        "classification": classification,
        "document_type": doc_type,
        "detected_languages": langs or ["en"],
        "reading_direction": reading_dir,
        "confidence": confidence,
        "reason": reason,
        "matches_ocr": matches_ocr,
        "suggested_corrections": corrections,
        "items": parsed_entries,
    }


def _call_nvidia(
    settings: dict, prompt: str, b64_img: str, mime: str, max_tokens: int
) -> dict:
    if not settings["model"]:
        return {
            "status": "error",
            "classification": "uncertain",
            "document_type": "unknown",
            "detected_languages": [],
            "reading_direction": "ltr",
            "confidence": None,
            "reason": "NVIDIA_MODEL is empty in .env. Set a vision-capable NVIDIA NIM model.",
            "matches_ocr": True,
            "suggested_corrections": {"name": None, "brand": None, "part_number_issue": None},
            "items": [],
        }

    url = settings["api_url"]
    payload = {
        "model": settings["model"],
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64_img}"}},
            ],
        }],
    }
    headers = {
        "Authorization": f"Bearer {settings['api_key']}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=settings["timeout"]) as client:
        resp = client.post(url, json=payload, headers=headers)
        if resp.status_code in (401, 403):
            return {
                "status": "auth_error",
                "classification": "uncertain",
                "document_type": "unknown",
                "detected_languages": [],
                "reading_direction": "ltr",
                "confidence": None,
                "reason": f"NVIDIA authentication failed (HTTP {resp.status_code}). Check NVIDIA_API_KEY.",
                "matches_ocr": True,
                "suggested_corrections": {"name": None, "brand": None, "part_number_issue": None},
                "items": [],
            }
        if resp.status_code == 429:
            return {
                "status": "quota_exhausted",
                "classification": "uncertain",
                "document_type": "unknown",
                "detected_languages": [],
                "reading_direction": "ltr",
                "confidence": None,
                "reason": "NVIDIA API rate limit / quota exhausted (HTTP 429).",
                "matches_ocr": True,
                "suggested_corrections": {"name": None, "brand": None, "part_number_issue": None},
                "items": [],
            }
        if resp.status_code in (400, 404, 422):
            detail = resp.text[:300]
            hint = (
                " The configured NVIDIA model may be text-only or invalid; use a vision-capable model."
                if any(k in detail.lower() for k in ("image", "vision", "multimodal", "content", "model"))
                else ""
            )
            return {
                "status": "error",
                "classification": "uncertain",
                "document_type": "unknown",
                "detected_languages": [],
                "reading_direction": "ltr",
                "confidence": None,
                "reason": f"NVIDIA API error (HTTP {resp.status_code}): {detail}.{hint}",
                "matches_ocr": True,
                "suggested_corrections": {"name": None, "brand": None, "part_number_issue": None},
                "items": [],
            }
        resp.raise_for_status()
        body = resp.json()

    text = body["choices"][0]["message"]["content"]
    parsed = _parse_ai_json(text)
    parsed["model"] = settings["model"]
    return parsed


def _call_gemini(
    settings: dict, prompt: str, b64_img: str, mime: str, max_tokens: int
) -> dict:
    model = _resolve_gemini_model(settings)
    base_url = settings["api_url"] or (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    )
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": mime, "data": b64_img}},
            ]
        }],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": max(max_tokens, 8192),
            "responseMimeType": "application/json",
            "responseSchema": GEMINI_RESPONSE_SCHEMA,
        },
    }
    headers = {"x-goog-api-key": settings["api_key"], "Content-Type": "application/json"}
    with httpx.Client(timeout=settings["timeout"]) as client:
        resp = client.post(base_url, json=payload, headers=headers)
        if resp.status_code == 429:
            return {
                "status": "quota_exhausted",
                "classification": "uncertain",
                "document_type": "unknown",
                "detected_languages": [],
                "reading_direction": "ltr",
                "confidence": None,
                "reason": "Gemini API rate limit / quota exhausted (HTTP 429). Falling back to local OCR.",
                "matches_ocr": True,
                "suggested_corrections": {"name": None, "brand": None, "part_number_issue": None},
                "items": [],
            }
        resp.raise_for_status()
        body = resp.json()

    candidates = body.get("candidates") or []
    if not candidates:
        feedback = body.get("promptFeedback") or {}
        raise ValueError(f"Gemini returned no candidates (promptFeedback={feedback})")
    candidate = candidates[0]
    finish_reason = candidate.get("finishReason", "UNKNOWN")
    if finish_reason == "MAX_TOKENS":
        raise ValueError("Gemini response was truncated (MAX_TOKENS); increase output budget or reduce image/detail")
    parts = (candidate.get("content") or {}).get("parts") or []
    text_parts = [part.get("text", "") for part in parts if isinstance(part, dict) and part.get("text")]
    if not text_parts:
        raise ValueError(f"Gemini returned no text (finishReason={finish_reason})")
    raw_text = "\\n".join(text_parts)
    try:
        parsed = _parse_ai_json(raw_text)
    except json.JSONDecodeError as exc:
        logger.warning(
            "Gemini returned invalid JSON: model=%s finishReason=%s position=%s excerpt=%r",
            model, finish_reason, exc.pos,
            raw_text[max(0, exc.pos - 100):exc.pos + 100],
        )
        raise
    parsed["model"] = model
    parsed["finish_reason"] = finish_reason
    return parsed


def _call_openai(
    settings: dict, prompt: str, b64_img: str, mime: str, max_tokens: int, detail: str
) -> dict:
    url = settings["api_url"] or "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": settings["model"],
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64_img}", "detail": detail}},
            ],
        }],
    }
    headers = {
        "Authorization": f"Bearer {settings['api_key']}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=settings["timeout"]) as client:
        resp = client.post(url, json=payload, headers=headers)
        if getattr(resp, "status_code", 200) == 429:
            return {
                "status": "quota_exhausted",
                "classification": "uncertain",
                "document_type": "unknown",
                "detected_languages": [],
                "reading_direction": "ltr",
                "confidence": None,
                "reason": "AI API quota exhausted (HTTP 429). Falling back to local OCR.",
                "matches_ocr": True,
                "suggested_corrections": {"name": None, "brand": None, "part_number_issue": None},
                "items": [],
            }
        resp.raise_for_status()
        body = resp.json()
    text = body["choices"][0]["message"]["content"]
    return _parse_ai_json(text)


def _reverify_ambiguous_crop(settings: dict, image_bytes: bytes, entry: dict) -> dict | None:
    bbox = entry.get("source_region")
    if not bbox:
        return None
    cropped = _crop_region_for_api(image_bytes, bbox)
    if cropped is None:
        return None
    b64_crop, mime = cropped
    prompt = (
        f"Re-read this zoomed crop carefully. Prior reading: orig='{entry.get('original_text', '')}', "
        f"norm='{entry.get('name', '')}', part='{entry.get('part_number', '')}', qty={entry.get('quantity')}. "
        "Watch O/0, I/1, S/5, B/8, Z/2, M/N and Hindi/English strokes. Do not guess unreadable letters.\n"
        'Return ONLY JSON: {"orig":"","norm":"","p":"","q":null,"conf":null,"note":""}'
    )
    try:
        if settings["provider"] == "gemini":
            model = _resolve_gemini_model(settings)
            url = settings["api_url"] or f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            payload = {
                "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": mime, "data": b64_crop}}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "maxOutputTokens": 512,
                    "responseMimeType": "application/json",
                    "responseSchema": {
                        "type": "OBJECT",
                        "properties": {
                            "orig": {"type": "STRING"},
                            "norm": {"type": "STRING"},
                            "p": {"type": "STRING"},
                            "q": {"type": "INTEGER", "nullable": True},
                            "conf": {"type": "NUMBER", "nullable": True},
                            "note": {"type": "STRING"},
                        },
                        "required": ["orig", "norm", "p", "q", "conf", "note"],
                    },
                },
            }
            with httpx.Client(timeout=settings["timeout"]) as client:
                r = client.post(url, json=payload, headers={"x-goog-api-key": settings["api_key"], "Content-Type": "application/json"})
                if r.status_code != 200:
                    return None
                raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.S))
    except Exception:
        return None
    return None


def verify_with_ai(
    image_bytes: bytes,
    ocr_lines: list[str],
    parsed_items: list[dict],
    image_size: tuple[int, int] = (1000, 1000),
) -> dict:
    settings = get_ai_settings()
    if not settings["enabled"]:
        return {
            "status": "skipped",
            "classification": "uncertain",
            "document_type": "unknown",
            "detected_languages": [],
            "reading_direction": "ltr",
            "confidence": None,
            "reason": "AI verification not configured (set NVIDIA_API_KEY or GEMINI_API_KEY in .env).",
            "matches_ocr": True,
            "suggested_corrections": {"name": None, "brand": None, "part_number_issue": None},
            "items": [],
        }

    logger.info(
        "AI request started: provider=%s model=%s api_key_detected=%s image_bytes=%d",
        settings["provider"],
        settings["model"] or "(unset)",
        bool(settings["api_key"]),
        len(image_bytes),
    )

    is_dense_or_messy = (
        len(ocr_lines) == 0
        or len(ocr_lines) > 6
        or len(parsed_items) == 0
        or min(image_size) < 700
    )
    max_side = 1600 if is_dense_or_messy else 1024
    quality = 88 if is_dense_or_messy else 80
    max_tokens = 4096 if is_dense_or_messy else 600
    detail = "high" if is_dense_or_messy else "low"

    try:
        b64_img, mime = prepare_image_for_api(image_bytes, max_side=max_side, quality=quality)
        prompt = _build_prompt(ocr_lines, parsed_items)
        if settings["provider"] == "gemini":
            result = _call_gemini(settings, prompt, b64_img, mime, max_tokens=max_tokens)
        elif settings["provider"] == "nvidia":
            result = _call_nvidia(settings, prompt, b64_img, mime, max_tokens=max_tokens)
        else:
            result = _call_openai(settings, prompt, b64_img, mime, max_tokens=max_tokens, detail=detail)

        if result.get("status") == "ok" and result.get("items"):
            low_entries = [
                it for it in result["items"]
                if it.get("source_region") and (it.get("confidence") is None or it["confidence"] < 70)
            ]
            if low_entries:
                crop_res = _reverify_ambiguous_crop(settings, image_bytes, low_entries[0])
                if isinstance(crop_res, dict) and crop_res.get("note"):
                    low_entries[0]["ai_uncertainty"] = list(low_entries[0].get("ai_uncertainty") or []) + [
                        f"Crop check: {str(crop_res['note'])[:100]}"
                    ]
                    new_p = _clean_opt_str(crop_res.get("p"), 100)
                    if new_p and low_entries[0].get("part_number") and new_p.upper() != low_entries[0]["part_number"]:
                        low_entries[0]["ai_uncertainty"].append(f"Crop read part='{new_p.upper()}' (disagrees)")
        return result
    except (
        httpx.TimeoutException,
        httpx.HTTPError,
        KeyError,
        IndexError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        logger.warning("AI verification failed gracefully (%s): %s", type(exc).__name__, exc)
        return {
            "status": "error",
            "classification": "uncertain",
            "document_type": "unknown",
            "detected_languages": [],
            "reading_direction": "ltr",
            "confidence": None,
            "reason": f"AI verification unavailable ({type(exc).__name__}).",
            "matches_ocr": True,
            "suggested_corrections": {"name": None, "brand": None, "part_number_issue": None},
            "items": [],
        }


def _lookalike_key(part_number: str) -> str:
    return normalise_part(part_number).translate(LOOKALIKE)


def _new_ai_item(ai_it: dict, reason: str, fallback_conf_pct: float | None) -> dict:
    uncertain = []
    reasons = {}
    conf_pct = ai_it.get("confidence")
    if conf_pct is None:
        conf_pct = fallback_conf_pct

    if ai_it.get("crossed_out"):
        uncertain.append("name")
        reasons["name"] = "Crossed out on vendor note — confirm before keeping"
    elif not ai_it.get("name"):
        uncertain.append("name")
        reasons["name"] = "Part name unclear — verify"
    elif conf_pct is None or conf_pct < 78 or ai_it.get("ai_uncertainty"):
        uncertain.append("name")
        reasons["name"] = "; ".join(ai_it.get("ai_uncertainty") or ["Extracted from handwriting — confirm"])

    if not ai_it.get("brand"):
        uncertain.append("brand")
        reasons["brand"] = "Brand not written on note"

    if not ai_it.get("part_number"):
        uncertain.append("part_number")
        reasons["part_number"] = "No manufacturer part number written"
    elif conf_pct is None or conf_pct < 78:
        uncertain.append("part_number")
        reasons["part_number"] = "Verify handwritten/printed part number"

    if ai_it.get("quantity") is None:
        uncertain.append("quantity")
        reasons["quantity"] = "Quantity not visible — enter count"
    elif conf_pct is None or conf_pct < 78:
        uncertain.append("quantity")
        reasons["quantity"] = "Verify handwritten quantity"

    return _enrich_with_catalog({
        "sequence": ai_it.get("sequence", 1),
        "page": 1,
        "name": ai_it.get("name", ""),
        "normalized_name": ai_it.get("normalized_name") or ai_it.get("name", ""),
        "original_text": ai_it.get("original_text") or ai_it.get("name", ""),
        "transliteration": ai_it.get("transliteration"),
        "category": ai_it.get("category", ""),
        "brand": ai_it.get("brand", ""),
        "part_number": ai_it.get("part_number", ""),
        "manufacturer_part_number": ai_it.get("part_number") or None,
        "size": ai_it.get("size", ""),
        "length_mm": ai_it.get("length_mm"),
        "suggestion": "",
        "quantity": ai_it.get("quantity"),
        "language": ai_it.get("language", "en"),
        "crossed_out": bool(ai_it.get("crossed_out", False)),
        "corrected_text": ai_it.get("corrected_text"),
        "correction_supported": bool(ai_it.get("correction_supported", False)),
        "source_region": ai_it.get("source_region"),
        "uncertain": uncertain,
        "uncertain_reasons": reasons,
        "confidence": conf_pct,
        "raw_text": ai_it.get("original_text") or "[AI extracted from image]",
        "ai_note": reason,
    })


def apply_ai_verification(items: list[dict], ai_result: dict) -> tuple[bool, str, list[dict]]:
    status = ai_result.get("status")
    if status != "ok":
        if items:
            return True, ai_result.get("reason", ""), assign_sequences(items)
        return False, ai_result.get("reason") or "No spare parts were recognised from the image.", []

    classification = ai_result["classification"]
    confidence = ai_result.get("confidence")
    reason = ai_result["reason"] or "Verified with AI."

    if classification == "unrelated" and (confidence is None or confidence >= 0.65):
        return False, f"Image rejected: not an industrial spare part ({reason}).", []

    ai_items = ai_result.get("items") or []
    corrections = ai_result.get("suggested_corrections", {})
    fallback_conf = round(confidence * 100, 1) if confidence is not None else None

    if ai_items:
        merged: list[dict] = []
        used_local: set[int] = set()
        local_by_norm: dict[str, list[int]] = {}
        local_by_look: dict[str, list[int]] = {}
        for idx, loc in enumerate(items):
            nk = normalise_part(loc.get("part_number", ""))
            lk = _lookalike_key(loc.get("part_number", ""))
            if nk:
                local_by_norm.setdefault(nk, []).append(idx)
            if lk:
                local_by_look.setdefault(lk, []).append(idx)

        for ai_it in ai_items:
            nk = normalise_part(ai_it["part_number"])
            lk = _lookalike_key(ai_it["part_number"])
            match_idx = None
            if nk or lk:
                for cand in local_by_norm.get(nk, []) + local_by_look.get(lk, []):
                    if cand not in used_local:
                        match_idx = cand
                        break

            if match_idx is None:
                merged.append(_new_ai_item(ai_it, reason, fallback_conf))
                continue

            used_local.add(match_idx)
            loc = dict(items[match_idx])
            reasons = dict(loc.get("uncertain_reasons") or {})
            uncertain = list(loc.get("uncertain") or [])
            loc["sequence"] = ai_it.get("sequence", loc.get("sequence", 1))
            loc["original_text"] = ai_it.get("original_text") or loc.get("original_text") or loc.get("raw_text", "")
            loc["transliteration"] = ai_it.get("transliteration")
            loc["language"] = ai_it.get("language") or loc.get("language", "en")
            loc["crossed_out"] = bool(ai_it.get("crossed_out", loc.get("crossed_out", False)))
            loc["corrected_text"] = ai_it.get("corrected_text") or loc.get("corrected_text")
            if ai_it.get("source_region"):
                loc["source_region"] = ai_it["source_region"]

            loc_nk = normalise_part(loc.get("part_number", ""))
            if ai_it["part_number"] and nk != loc_nk:
                loc["suggestion"] = ai_it["part_number"]
                loc["part_number"] = ai_it["part_number"]
                if "part_number" not in uncertain:
                    uncertain.append("part_number")
                reasons["part_number"] = f"AI corrected OCR lookalike (OCR saw '{loc_nk}') — verify"

            if ai_it["name"] and (not loc.get("name") or (loc.get("confidence") or 0) < 75):
                loc["name"] = ai_it["name"]
                loc["normalized_name"] = ai_it["normalized_name"]
                if "name" not in uncertain:
                    uncertain.append("name")
                reasons["name"] = "AI refined part name — verify"

            if ai_it["brand"] and not loc.get("brand"):
                loc["brand"] = ai_it["brand"]
                if "brand" not in uncertain:
                    uncertain.append("brand")
                reasons["brand"] = "AI identified brand — verify"

            if ai_it["size"] and not loc.get("size"):
                loc["size"] = ai_it["size"]
            if ai_it["length_mm"] is not None and loc.get("length_mm") is None:
                loc["length_mm"] = ai_it["length_mm"]

            if ai_it["quantity"] is not None:
                if loc.get("quantity") is None or (loc.get("confidence") or 0) < 70:
                    loc["quantity"] = ai_it["quantity"]
                    if "quantity" not in uncertain:
                        uncertain.append("quantity")
                    reasons["quantity"] = "AI extracted quantity — confirm"
                elif loc.get("quantity") == ai_it["quantity"] and "quantity" in uncertain:
                    uncertain.remove("quantity")
                    reasons.pop("quantity", None)

            if ai_it.get("ai_uncertainty"):
                note_txt = "; ".join(ai_it["ai_uncertainty"])
                if "part_number" not in uncertain:
                    uncertain.append("part_number")
                reasons["part_number"] = (
                    f"{reasons['part_number']}; {note_txt}" if reasons.get("part_number") else note_txt
                )

            loc["uncertain"] = uncertain
            loc["uncertain_reasons"] = reasons
            loc["ai_note"] = reason
            merged.append(_enrich_with_catalog(loc))

        if ai_result.get("document_type") != "handwritten_vendor_note":
            covered_keys = {
                normalise_part(m.get("part_number") or m.get("size") or "")
                for m in merged
                if (m.get("part_number") or m.get("size"))
            }
            for idx, loc in enumerate(items):
                loc_key = normalise_part(loc.get("part_number") or loc.get("size") or "")
                if idx not in used_local and (loc.get("confidence") or 0) >= 75 and loc_key not in covered_keys:
                    merged.append(loc)

        return True, reason, assign_sequences(merged)

    if items:
        for item in items:
            reasons = dict(item.get("uncertain_reasons") or {})
            uncertain = list(item.get("uncertain") or [])
            if not ai_result.get("matches_ocr", True):
                for field_name in ("name", "part_number"):
                    if field_name not in uncertain:
                        uncertain.append(field_name)
                reasons.setdefault("part_number", f"AI cross-check flagged discrepancy: {reason}")
            if corrections.get("name") and corrections["name"].lower() != (item.get("name") or "").lower():
                if "name" not in uncertain:
                    uncertain.append("name")
                reasons["name"] = f"AI suggested product type: {corrections['name']}"
            if corrections.get("brand") and not item.get("brand"):
                if "brand" not in uncertain:
                    uncertain.append("brand")
                reasons["brand"] = f"AI observed brand hint: {corrections['brand']}"
            if corrections.get("part_number_issue"):
                if "part_number" not in uncertain:
                    uncertain.append("part_number")
                reasons["part_number"] = f"AI check: {corrections['part_number_issue']}"
            item["uncertain"] = uncertain
            item["uncertain_reasons"] = reasons
            if reason:
                item["ai_note"] = reason
        return True, reason, assign_sequences(items)

    if classification == "spare_part" and (confidence is None or confidence >= 0.65):
        visual_name = corrections.get("name") or ""
        draft = _enrich_with_catalog({
            "sequence": 1,
            "page": 1,
            "name": visual_name,
            "normalized_name": visual_name,
            "original_text": "[Visual spare-part classification; no label text extracted]",
            "brand": "",
            "part_number": "",
            "manufacturer_part_number": None,
            "suggestion": "",
            "quantity": None,
            "language": "en",
            "crossed_out": False,
            "corrected_text": None,
            "source_region": None,
            "uncertain": ["name", "brand", "part_number", "quantity"],
            "uncertain_reasons": {
                "name": "Detected visually — confirm exact part name",
                "brand": "No brand text read — enter if known",
                "part_number": "No readable part number on image — enter manually",
                "quantity": "Quantity not visible — enter count",
            },
            "confidence": fallback_conf,
            "raw_text": "[Visual spare-part classification; no label text extracted]",
            "ai_note": reason,
        })
        return True, reason, [draft]

    return False, (
        "Unable to identify this part — please take another clearer photograph."
    ), []
