"""Image preprocessing and OCR for SpareLink.

Uses OpenCV + Pillow preprocessing (adaptive resizing, denoising, CLAHE contrast
enhancement, illumination normalization, sharpening, skew correction, table
border removal, 2-column table splitting, and ROI cropping) paired with selective
Tesseract PSM modes.
"""

from dataclasses import dataclass, field
import io
import logging
import math
import re

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import find_tesseract_cmd

logger = logging.getLogger("sparelink")

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "MPO"}
MAX_BYTES = 10_000_000
MAX_PIXELS = 40_000_000
TESS_BASE_CFG = "--oem 3 -c preserve_interword_spaces=1"
_CACHED_TESS_LANG: str | None = None


class UnreadableImage(ValueError):
    """An image could not be processed or OCR could not read it."""


class OcrEngineUnavailable(UnreadableImage):
    """Tesseract is missing or crashed. The image itself may be fine, so AI/Cloud Vision can still read it."""



@dataclass
class OcrLine:
    text: str
    confidence: float
    words: list[tuple[str, float]] = field(default_factory=list)
    block_num: int = 0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    word_boxes: list[tuple[str, float, int, int, int, int]] = field(default_factory=list)


@dataclass
class OcrResult:
    lines: list[OcrLine]
    mean_confidence: float
    best_variant: str
    ocr_calls: int
    has_visual_content: bool
    image_size: tuple[int, int]
    quality_warnings: list[str] = field(default_factory=list)
    tess_lang: str = "eng"


def _configure_tesseract() -> None:
    cmd = find_tesseract_cmd()
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd


def _detect_tess_lang() -> str:
    """Use installed Tesseract languages (preferring eng+hin+mar when available)."""
    global _CACHED_TESS_LANG
    if _CACHED_TESS_LANG is not None:
        return _CACHED_TESS_LANG
    _configure_tesseract()
    try:
        avail = set(pytesseract.get_languages(config=""))
    except Exception:
        _CACHED_TESS_LANG = "eng"
        return _CACHED_TESS_LANG
    preferred = [lang for lang in ("eng", "hin", "mar", "ben", "guj", "tam", "tel", "kan", "mal", "pan", "urd") if lang in avail]
    _CACHED_TESS_LANG = "+".join(preferred[:4]) if preferred else "eng"
    return _CACHED_TESS_LANG


def _check_tesseract() -> None:
    _configure_tesseract()
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.pytesseract.TesseractNotFoundError as exc:
        raise OcrEngineUnavailable(
            "Tesseract OCR is not installed or not on PATH. Install Tesseract, "
            "set TESSERACT_CMD in .env or add its folder to PATH, then restart."
        ) from exc
    except pytesseract.TesseractError as exc:
        raise OcrEngineUnavailable(f"Tesseract could not start: {exc}") from exc


def load_image(data: bytes) -> Image.Image:
    if not data:
        raise UnreadableImage("The uploaded file is empty.")
    if len(data) > MAX_BYTES:
        raise UnreadableImage("Image is larger than 10 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        fmt = (image.format or "").upper()
        if fmt and fmt not in SUPPORTED_FORMATS:
            raise UnreadableImage(
                f"Unsupported image format '{fmt}'. Upload JPG, JPEG, PNG, or WebP."
            )
        if image.width * image.height > MAX_PIXELS:
            raise UnreadableImage("Image resolution is too large (maximum 40 megapixels).")
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")
    except UnreadableImage:
        raise
    except (OSError, Image.DecompressionBombError, UnidentifiedImageError) as exc:
        raise UnreadableImage(
            "This file is not a readable image. Upload JPG, JPEG, PNG, or WebP."
        ) from exc


def _pil_to_bgr(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def assess_image_quality(bgr: np.ndarray) -> list[str]:
    """Detect lighting, blur, overexposure, and low-resolution issues without blocking recoverable shots."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    warnings: list[str] = []

    if min(h, w) < 160 or max(h, w) < 280:
        warnings.append("Low image resolution — move camera closer for small text.")

    median_lum = float(np.median(gray))
    if median_lum < 48:
        warnings.append("Image is very dark — improve lighting for higher accuracy.")
    elif float(np.mean(gray >= 248)) > 0.72 and median_lum > 240 and float(np.std(gray)) < 28:
        warnings.append("Image appears overexposed/washed out — avoid flash glare.")

    scale = min(1.0, 900.0 / max(h, w))
    sample = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale)))) if scale < 1.0 else gray
    lap_var = float(cv2.Laplacian(sample, cv2.CV_64F).var())
    if lap_var < 35.0:
        warnings.append("Image appears blurry — hold the camera steady and refocus.")

    return warnings


def _resize_for_ocr(
    gray: np.ndarray,
    min_height: int = 800,
    max_side: int = 2200,
    max_scale: float = 3.0,
) -> np.ndarray:
    h, w = gray.shape[:2]
    longest = max(h, w)
    shortest = min(h, w)
    scale = 1.0
    if shortest < min_height or longest < 1400:
        scale = min(max_scale, max(min_height / max(shortest, 1), 1500 / max(longest, 1)))
        scale = max(scale, 1.5)
    if longest * scale > max_side:
        scale = max_side / longest
    if abs(scale - 1.0) < 0.08:
        return gray
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=interp)


def _deskew_small_angle(bgr: np.ndarray) -> np.ndarray:
    """Correct small camera tilt (-25 to +25 deg) using detected text line geometry."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(gray, (int(w * scale), int(h * scale))) if scale < 1.0 else gray

    grad = cv2.morphologyEx(small, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, thresh = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    connected = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((3, 19), np.uint8))
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles: list[float] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 120:
            continue
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        v0 = box[1] - box[0]
        v1 = box[2] - box[1]
        edge = v0 if np.hypot(v0[0], v0[1]) >= np.hypot(v1[0], v1[1]) else v1
        angle = math.degrees(math.atan2(edge[1], edge[0]))
        if angle > 90:
            angle -= 180
        elif angle <= -90:
            angle += 180
        if abs(angle) <= 25:
            angles.append(angle)

    if len(angles) < 2:
        return bgr
    median_angle = float(np.median(angles))
    spread = float(np.median(np.abs(np.array(angles) - median_angle)))
    if not (0.8 <= abs(median_angle) <= 25.0) or spread > 6.0:
        return bgr

    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        bgr, matrix, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def _clean_table_crop(gray_crop: np.ndarray) -> np.ndarray:
    """Upscale a bordered table region, remove grid lines, and lightly smooth."""
    up = _resize_for_ocr(gray_crop, min_height=1300, max_side=2500, max_scale=4.0)
    h, w = up.shape
    _, inv = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 14), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(35, h // 14)))
    hl = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk)
    vl = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk)
    grid = cv2.dilate(cv2.bitwise_or(hl, vl), np.ones((5, 5), np.uint8))
    cleaned = up.copy()
    cleaned[grid > 0] = 255
    return cv2.GaussianBlur(cleaned, (0, 0), 0.75)


def _detect_table_regions(bgr: np.ndarray) -> list[np.ndarray]:
    """Detect bordered table(s) and split two-column side-by-side tables when present."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 10), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // 12)))
    h_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk)
    v_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk)
    if cv2.countNonZero(h_lines) < w * 0.45 or cv2.countNonZero(v_lines) < h * 0.35:
        return []

    grid = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    best = max(cnts, key=cv2.contourArea)
    x, y, cw, ch = cv2.boundingRect(best)
    if cw < w * 0.55 or ch < h * 0.25:
        return []

    crop = gray if (cw > 0.85 * w and ch > 0.78 * h) else gray[y : y + ch, x : x + cw]
    ch_c, cw_c = crop.shape
    mid = cw_c // 2
    band_start = max(0, mid - cw_c // 12)
    band_end = min(cw_c, mid + cw_c // 12)
    band = crop[:, band_start:band_end]
    _, binv = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    v_proj = np.sum(binv > 0, axis=0)
    if v_proj.size > 0 and float(np.max(v_proj)) > 0.72 * ch_c:
        split_x = band_start + int(np.argmax(v_proj))
        return [_clean_table_crop(crop[:, : split_x + 2]), _clean_table_crop(crop[:, split_x:])]
    return [_clean_table_crop(crop)]


def _preprocess_clahe_sharp(bgr: np.ndarray, min_height: int = 800) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = _resize_for_ocr(gray, min_height=min_height, max_side=2200, max_scale=2.8)
    denoised = cv2.bilateralFilter(gray, 5, 35, 35)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    blurred = cv2.GaussianBlur(contrast, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(contrast, 1.5, blurred, -0.5, 0)


def _preprocess_adaptive_binary(bgr: np.ndarray, min_height: int = 800) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = _resize_for_ocr(gray, min_height=min_height, max_side=2200, max_scale=2.8)
    if float(np.median(gray)) < 105:
        gray = cv2.bitwise_not(gray)
    denoised = cv2.bilateralFilter(gray, 5, 35, 35)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    background = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, bg_kernel)
    normalized = cv2.divide(denoised, np.maximum(background, 1), scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(normalized)
    return cv2.adaptiveThreshold(
        clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )


def _perspective_correct_page(bgr: np.ndarray) -> np.ndarray:
    """Apply 4-corner perspective warp only when a clear tilted page/sheet quad is found."""
    h, w = bgr.shape[:2]
    if min(h, w) < 250:
        return bgr
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = h * w
    for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
        area = cv2.contourArea(cnt)
        if area < 0.35 * img_area or area > 0.96 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4:
            continue
        pts = approx.reshape(4, 2).astype(np.float32)
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)
        tl = pts[np.argmin(s)]
        br = pts[np.argmax(s)]
        tr = pts[np.argmin(diff)]
        bl = pts[np.argmax(diff)]
        max_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        max_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        if max_w < w * 0.4 or max_h < h * 0.4:
            continue
        if (
            abs(tl[1] - tr[1]) < 10 and abs(bl[1] - br[1]) < 10
            and abs(tl[0] - bl[0]) < 10 and abs(tr[0] - br[0]) < 10
        ):
            return bgr
        dst = np.array([[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]], dtype=np.float32)
        mat = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
        return cv2.warpPerspective(bgr, mat, (max_w, max_h), flags=cv2.INTER_CUBIC)
    return bgr


def _preprocess_faint_ink_notebook(bgr: np.ndarray, min_height: int = 900) -> np.ndarray:
    """Gentle illumination normalization for faint pen/handwritten notes without destroying thin strokes."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = _resize_for_ocr(gray, min_height=min_height, max_side=2400, max_scale=2.8)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=6, templateWindowSize=7, searchWindowSize=21)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    background = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, bg_kernel)
    normalized = cv2.divide(denoised, np.maximum(background, 1), scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(normalized)
    blur = cv2.GaussianBlur(clahe, (0, 0), 1.0)
    return cv2.addWeighted(clahe, 1.35, blur, -0.35, 0)


def _tesseract_data(image: np.ndarray, config: str) -> dict:
    lang = _detect_tess_lang()
    try:
        return pytesseract.image_to_data(
            image, lang=lang, config=config, output_type=pytesseract.Output.DICT
        )
    except pytesseract.pytesseract.TesseractNotFoundError as exc:
        raise OcrEngineUnavailable(
            "Tesseract OCR is missing. Install it and add its installation folder to PATH."
        ) from exc
    except pytesseract.TesseractError as exc:
        raise OcrEngineUnavailable(f"Tesseract OCR failed: {exc}") from exc


def _read_lines_from_image(image: np.ndarray, psm: int = 6) -> list[OcrLine]:
    config = f"--psm {psm} {TESS_BASE_CFG}"
    data = _tesseract_data(image, config)
    grouped: dict[tuple[int, int, int], list[tuple[str, float, int, int, int, int]]] = {}

    for idx, raw_word in enumerate(data["text"]):
        try:
            conf = float(data["conf"][idx])
        except (TypeError, ValueError):
            continue
        word = raw_word.strip()
        if not word or conf < 0:
            continue
        key = (
            int(data["block_num"][idx]),
            int(data["par_num"][idx]),
            int(data["line_num"][idx]),
        )
        grouped.setdefault(key, []).append((
            word,
            conf,
            int(data["left"][idx]),
            int(data["top"][idx]),
            int(data["width"][idx]),
            int(data["height"][idx]),
        ))

    result: list[OcrLine] = []
    for (block_num, _par, _line), entries in grouped.items():
        text = " ".join(w for w, *_ in entries)
        mean_conf = sum(c for _, c, *_ in entries) / len(entries)
        words = [(w, c) for w, c, *_ in entries]
        left = min(e[2] for e in entries)
        top = min(e[3] for e in entries)
        right = max(e[2] + e[4] for e in entries)
        bottom = max(e[3] + e[5] for e in entries)
        result.append(OcrLine(
            text=text,
            confidence=mean_conf,
            words=words,
            block_num=block_num,
            bbox=(left, top, right - left, bottom - top),
            word_boxes=list(entries),
        ))
    return result


def _recheck_uncertain_word_crops(image: np.ndarray, lines: list[OcrLine], max_rechecks: int = 3) -> int:
    """Re-OCR low-confidence alphanumeric tokens at higher zoom (--psm 7) to flag discrepancies."""
    calls = 0
    h, w = image.shape[:2]
    checked = 0
    for line in lines:
        if checked >= max_rechecks or len(line.word_boxes) == 0:
            continue
        for idx, (word, wconf, x, y, cw, ch) in enumerate(line.word_boxes):
            if checked >= max_rechecks:
                break
            if wconf >= 75 or cw < 12 or ch < 8:
                continue
            if not re.search(r"(?=[A-Za-z0-9]*\d)[A-Za-z0-9\-/]{3,}", word):
                continue
            pad_x = max(8, cw // 3)
            pad_y = max(6, ch // 2)
            x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
            x1, y1 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)
            crop = image[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            zoom = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            re_lines = _read_lines_from_image(zoom, psm=7)
            calls += 1
            checked += 1
            if re_lines:
                new_word = re_lines[0].text.strip()
                new_conf = re_lines[0].confidence
                if (
                    new_word
                    and new_conf >= wconf + 15
                    and re.search(r"[A-Za-z0-9]{3,}", new_word)
                    and len(new_word) <= len(word) + 4
                ):
                    line.words[idx] = (new_word, new_conf)
                    if new_word.upper() != word.upper():
                        line.words[idx] = (word, min(wconf, 68.0))
                        line.confidence = min(line.confidence, 68.0)
                    else:
                        line.words[idx] = (new_word, new_conf)
    return calls


def score(lines: list[OcrLine] | list[tuple[str, float]]) -> float:
    """Prefer confident readings containing useful alphanumeric tokens."""
    total = 0.0
    for item in lines:
        text = item.text if isinstance(item, OcrLine) else item[0]
        conf = item.confidence if isinstance(item, OcrLine) else item[1]
        if conf < 45:
            continue
        for word in re.findall(r"[A-Za-z0-9]{2,}", text):
            total += len(word) * conf
    return total


def looks_useful(lines: list[OcrLine] | list[tuple[str, float]]) -> bool:
    for item in lines:
        text = item.text if isinstance(item, OcrLine) else item[0]
        conf = item.confidence if isinstance(item, OcrLine) else item[1]
        if conf >= 45 and re.search(r"(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{3,}", text):
            return True
    return False


def _is_strong_reading(lines: list[OcrLine]) -> bool:
    if not lines or not looks_useful(lines):
        return False
    confs = [line.confidence for line in lines]
    mean_conf = sum(confs) / len(confs)
    alnum_count = sum(len(re.findall(r"[A-Za-z0-9]", line.text)) for line in lines)
    return mean_conf >= 78 and alnum_count >= 6


def _detect_text_rois(bgr: np.ndarray, max_rois: int = 3) -> list[np.ndarray]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if min(h, w) < 120:
        return []

    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, binary = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kx = max(15, min(45, w // 25))
    ky = max(5, min(15, h // 60))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((ky, kx), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[tuple[float, int, int, int, int]] = []
    img_area = h * w
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if cw < 40 or ch < 14:
            continue
        if area > 0.78 * img_area or area < 0.002 * img_area:
            continue
        aspect = cw / max(ch, 1)
        if aspect < 0.4 or aspect > 25:
            continue
        density = cv2.countNonZero(binary[y : y + ch, x : x + cw]) / max(area, 1)
        candidates.append((area * density, x, y, cw, ch))

    candidates.sort(reverse=True)
    crops: list[np.ndarray] = []
    pad_x = max(10, int(w * 0.015))
    pad_y = max(8, int(h * 0.015))
    for _, x, y, cw, ch in candidates[:max_rois]:
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(w, x + cw + pad_x)
        y1 = min(h, y + ch + pad_y)
        crops.append(bgr[y0:y1, x0:x1])
    return crops


def _try_osd_rotate(bgr: np.ndarray) -> np.ndarray | None:
    try:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        osd = pytesseract.image_to_osd(rgb, output_type=pytesseract.Output.DICT)
        rot = int(osd.get("rotate") or 0)
        conf = float(osd.get("orientation_conf") or 0)
        if rot in (90, 180, 270) and conf >= 2.0:
            code = {
                90: cv2.ROTATE_90_CLOCKWISE,
                180: cv2.ROTATE_180,
                270: cv2.ROTATE_90_COUNTERCLOCKWISE,
            }[rot]
            return cv2.rotate(bgr, code)
    except pytesseract.TesseractError:
        pass
    return None


def _run_best_on_orientation(bgr: np.ndarray) -> tuple[list[OcrLine], str, int]:
    """Run selective preprocessing + PSM passes with early stopping."""
    calls = 0
    best_lines: list[OcrLine] = []
    best_name = "none"
    best_score = -1.0

    table_regions = _detect_table_regions(bgr)
    if table_regions:
        tbl_lines: list[OcrLine] = []
        for idx, tbl in enumerate(table_regions):
            lines_t = _read_lines_from_image(tbl, psm=6)
            calls += 1
            for line in lines_t:
                line.block_num += idx * 100
            tbl_lines.extend(lines_t)
        tbl_score = score(tbl_lines)
        if tbl_score > best_score:
            best_lines, best_name, best_score = tbl_lines, "table_clean_psm6", tbl_score
        if _is_strong_reading(best_lines):
            return best_lines, best_name, calls

    clahe_img = _preprocess_clahe_sharp(bgr)
    lines_6 = _read_lines_from_image(clahe_img, psm=6)
    calls += 1
    if score(lines_6) > best_score:
        best_lines, best_name, best_score = lines_6, "clahe_psm6", score(lines_6)
        calls += _recheck_uncertain_word_crops(clahe_img, best_lines)
    if _is_strong_reading(best_lines):
        return best_lines, best_name, calls

    bin_img = _preprocess_adaptive_binary(bgr)
    lines_bin = _read_lines_from_image(bin_img, psm=6)
    calls += 1
    if score(lines_bin) > best_score:
        best_lines, best_name, best_score = lines_bin, "adaptive_bin_psm6", score(lines_bin)
        calls += _recheck_uncertain_word_crops(bin_img, best_lines)
    if _is_strong_reading(best_lines):
        return best_lines, best_name, calls

    lines_11 = _read_lines_from_image(clahe_img, psm=11)
    calls += 1
    if score(lines_11) > best_score:
        best_lines, best_name, best_score = lines_11, "clahe_psm11", score(lines_11)

    return best_lines, best_name, calls


def _merge_unique_lines(primary: list[OcrLine], extra: list[OcrLine]) -> list[OcrLine]:
    seen = {re.sub(r"\s+", " ", l.text).strip().upper() for l in primary}
    merged = list(primary)
    for line in extra:
        norm = re.sub(r"\s+", " ", line.text).strip().upper()
        if norm and norm not in seen and line.confidence >= 45:
            seen.add(norm)
            merged.append(line)
    return merged


def extract_ocr_result(data: bytes, allow_empty: bool = False) -> OcrResult:
    """Extract structured OCR lines using adaptive preprocessing and selective passes.

    If Tesseract is missing or crashes and `allow_empty` is True (an AI provider or Cloud Vision
    is configured), return an empty result so the caller can hand the original image to them.
    """
    try:
        return _extract_with_tesseract(data, allow_empty)
    except OcrEngineUnavailable as exc:
        if not allow_empty:
            raise UnreadableImage(
                f"{exc} No AI provider is configured to take over either: "
                "set NVIDIA_API_KEY (or GEMINI_API_KEY) in the server environment, or install Tesseract."
            ) from exc
        logger.warning("Local OCR unavailable (%s). Falling back to AI / Cloud Vision.", exc)
        return _image_only_result(data)


def _image_only_result(data: bytes) -> OcrResult:
    """Basic image checks without Tesseract: no text lines, so the caller uses AI / Cloud Vision."""
    pil_img = load_image(data)
    bgr = _pil_to_bgr(pil_img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    has_visual_content = float(np.std(gray)) >= 2.5
    return OcrResult(
        lines=[],
        mean_confidence=0.0,
        best_variant="tesseract_unavailable",
        ocr_calls=0,
        has_visual_content=has_visual_content,
        image_size=pil_img.size,
        quality_warnings=assess_image_quality(bgr) if has_visual_content else [],
    )


def _extract_with_tesseract(data: bytes, allow_empty: bool = False) -> OcrResult:
    _check_tesseract()
    pil_img = load_image(data)
    orig_size = pil_img.size
    bgr = _pil_to_bgr(pil_img)

    gray_check = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    has_visual_content = float(np.std(gray_check)) >= 2.5
    if not has_visual_content:
        if allow_empty:
            return OcrResult([], 0.0, "blank", 0, False, orig_size)
        raise UnreadableImage(
            "No readable text found. Take a closer, sharper photo with good light."
        )

    quality_warnings = assess_image_quality(bgr)

    h, w = bgr.shape[:2]
    work = bgr
    if max(h, w) > 2000:
        s = 1800.0 / max(h, w)
        work = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

    work = _perspective_correct_page(work)
    work = _deskew_small_angle(work)
    best_lines, best_variant, ocr_calls = _run_best_on_orientation(work)

    if not _is_strong_reading(best_lines):
        faint_img = _preprocess_faint_ink_notebook(work)
        faint_lines = _read_lines_from_image(faint_img, psm=6)
        ocr_calls += 1
        if score(faint_lines) > score(best_lines):
            best_lines, best_variant = faint_lines, "faint_ink_psm6"

    if not _is_strong_reading(best_lines) and len(best_lines) < 8:
        roi_lines: list[OcrLine] = []
        for crop in _detect_text_rois(bgr, max_rois=3):
            crop = _deskew_small_angle(crop)
            ch, cw = crop.shape[:2]
            proc_crop = _preprocess_clahe_sharp(crop, min_height=180)
            psm = 7 if (cw / max(ch, 1) > 4.5 and ch < 90) else 6
            found = _read_lines_from_image(proc_crop, psm=psm)
            ocr_calls += 1
            if not looks_useful(found):
                found_bin = _read_lines_from_image(
                    _preprocess_adaptive_binary(crop, min_height=180), psm=psm
                )
                ocr_calls += 1
                if score(found_bin) > score(found):
                    found = found_bin
            roi_lines = _merge_unique_lines(roi_lines, found)
        if score(roi_lines) > score(best_lines):
            best_lines = _merge_unique_lines(roi_lines, best_lines)
            best_variant = f"{best_variant}+roi"
        elif roi_lines and not looks_useful(best_lines):
            best_lines = _merge_unique_lines(best_lines, roi_lines)

    if not looks_useful(best_lines):
        osd_rot = _try_osd_rotate(work)
        if osd_rot is not None:
            rot_lines = _read_lines_from_image(_preprocess_clahe_sharp(osd_rot), psm=6)
            ocr_calls += 1
            if score(rot_lines) > score(best_lines):
                best_lines = rot_lines
                best_variant = "osd_rotated"

    if not looks_useful(best_lines):
        best_score = score(best_lines)
        for angle, cv_code in (
            (90, cv2.ROTATE_90_CLOCKWISE),
            (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
            (180, cv2.ROTATE_180),
        ):
            rotated = cv2.rotate(work, cv_code)
            rot_lines = _read_lines_from_image(_preprocess_clahe_sharp(rotated), psm=6)
            ocr_calls += 1
            rot_score = score(rot_lines)
            if rot_score > best_score:
                best_lines = rot_lines
                best_score = rot_score
                best_variant = f"rot_{angle}"
            if _is_strong_reading(rot_lines):
                break

    credible_lines = [l for l in best_lines if l.confidence >= 20]
    if not credible_lines:
        if allow_empty:
            return OcrResult([], 0.0, best_variant, ocr_calls, has_visual_content, orig_size)
        raise UnreadableImage(
            "No readable text found. Take a closer, sharper photo with good light."
        )

    mean_conf = sum(l.confidence for l in credible_lines) / len(credible_lines)
    return OcrResult(
        lines=credible_lines,
        mean_confidence=round(mean_conf, 1),
        best_variant=best_variant,
        ocr_calls=ocr_calls,
        has_visual_content=has_visual_content,
        image_size=orig_size,
        quality_warnings=quality_warnings,
        tess_lang=_detect_tess_lang(),
    )


def extract_lines(data: bytes) -> list[tuple[str, float]]:
    """Backward-compatible wrapper returning [(text, confidence)] for each OCR line."""
    result = extract_ocr_result(data, allow_empty=False)
    return [(line.text, line.confidence) for line in result.lines]
