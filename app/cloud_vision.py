"""Optional Google Cloud Vision DOCUMENT_TEXT_DETECTION client with hard usage cap."""

import base64
import logging
import threading

import httpx

from .config import get_cloud_vision_settings
from .ocr import OcrLine

logger = logging.getLogger("sparelink.cloud_vision")

_lock = threading.Lock()
_call_count = 0


def reset_usage_counter() -> None:
    """Reset the in-process Cloud Vision call counter (primarily for tests)."""
    global _call_count
    with _lock:
        _call_count = 0


def get_usage_count() -> int:
    with _lock:
        return _call_count


def detect_document_text(image_bytes: bytes) -> dict:
    """Run DOCUMENT_TEXT_DETECTION if explicitly enabled and within hard quota."""
    global _call_count
    settings = get_cloud_vision_settings()
    if not settings["enabled"]:
        return {"status": "disabled", "lines": [], "languages": [], "reason": "Cloud Vision disabled."}

    with _lock:
        if _call_count >= settings["max_calls"]:
            return {
                "status": "limit_reached",
                "lines": [],
                "languages": [],
                "reason": f"Cloud Vision hard call limit ({settings['max_calls']}) reached.",
            }
        _call_count += 1

    b64_img = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "requests": [{
            "image": {"content": b64_img},
            "features": [{"type": "DOCUMENT_TEXT_DETECTION"}],
        }]
    }
    url = "https://vision.googleapis.com/v1/images:annotate"
    headers = {
        "X-Goog-Api-Key": settings["api_key"],
        "Content-Type": "application/json",
    }

    try:
        with httpx.Client(timeout=settings["timeout"]) as client:
            resp = client.post(url, json=payload, headers=headers)
            if resp.status_code == 429:
                return {
                    "status": "quota_exhausted",
                    "lines": [],
                    "languages": [],
                    "reason": "Google Cloud Vision quota exhausted (HTTP 429).",
                }
            resp.raise_for_status()
            body = resp.json()
    except (httpx.TimeoutException, httpx.HTTPError, ValueError) as exc:
        logger.warning("Cloud Vision failed gracefully (%s): %s", type(exc).__name__, exc)
        return {
            "status": "error",
            "lines": [],
            "languages": [],
            "reason": f"Cloud Vision unavailable ({type(exc).__name__}).",
        }

    responses = body.get("responses") or []
    if not responses:
        return {"status": "ok", "lines": [], "languages": [], "reason": "No text returned."}
    first = responses[0]
    if first.get("error"):
        msg = first["error"].get("message", "Cloud Vision API error")
        return {"status": "error", "lines": [], "languages": [], "reason": msg}

    full_ann = first.get("fullTextAnnotation") or {}
    pages = full_ann.get("pages") or []
    langs: list[str] = []
    lines: list[OcrLine] = []

    for page in pages:
        for prop_lang in (page.get("property") or {}).get("detectedLanguages") or []:
            code = prop_lang.get("languageCode")
            if code and code not in langs:
                langs.append(code)

        for b_idx, block in enumerate(page.get("blocks") or []):
            for para in block.get("paragraphs") or []:
                words_out: list[tuple[str, float]] = []
                word_boxes: list[tuple[str, float, int, int, int, int]] = []
                for word in para.get("words") or []:
                    symbols = word.get("symbols") or []
                    w_text = "".join(s.get("text", "") for s in symbols).strip()
                    if not w_text:
                        continue
                    w_conf = float(word.get("confidence", 0.7)) * 100.0
                    verts = (word.get("boundingBox") or {}).get("vertices") or []
                    xs = [int(v.get("x", 0)) for v in verts] or [0]
                    ys = [int(v.get("y", 0)) for v in verts] or [0]
                    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                    words_out.append((w_text, w_conf))
                    word_boxes.append((w_text, w_conf, x0, y0, max(1, x1 - x0), max(1, y1 - y0)))
                if words_out:
                    line_text = " ".join(w for w, _ in words_out)
                    mean_c = sum(c for _, c in words_out) / len(words_out)
                    lx = min(wb[2] for wb in word_boxes)
                    ty = min(wb[3] for wb in word_boxes)
                    rx = max(wb[2] + wb[4] for wb in word_boxes)
                    by = max(wb[3] + wb[5] for wb in word_boxes)
                    lines.append(OcrLine(
                        text=line_text,
                        confidence=round(mean_c, 1),
                        words=words_out,
                        block_num=b_idx,
                        bbox=(lx, ty, max(1, rx - lx), max(1, by - ty)),
                        word_boxes=word_boxes,
                    ))

    if not lines and full_ann.get("text"):
        for idx, raw_line in enumerate(full_ann["text"].splitlines()):
            t = raw_line.strip()
            if t:
                lines.append(OcrLine(text=t, confidence=75.0, block_num=idx))

    return {
        "status": "ok",
        "lines": lines,
        "languages": langs,
        "reason": f"Cloud Vision detected {len(lines)} text blocks.",
    }
