"""OCR text parsing, multilingual note handling, table extraction, and catalog validation."""

from dataclasses import dataclass, field
import re
from difflib import get_close_matches
from typing import Iterable

from .catalog import CatalogMatchResult, match_catalog
from .terms import (
    BEARING_BRANDS,
    BEARING_SUFFIXES,
    BRANDS,
    CONTEXT_TERMS,
    DEVANAGARI_DIGITS,
    MULTILINGUAL_TERM_MAP,
    PRODUCTS,
    PROSE_STOPWORDS,
)

QUANTITY = re.compile(
    r"\b(?:[qo0]ty|quantity|stock)\b\s*[:=\-]?\s*(\d{1,6})\b"
    r"|\b(\d{1,6})\s*(?:pcs?|pc|nos?|units?|unit|pieces|ea|@a|each|bx|box(?:es)?|pkgs?|sets?|set|pairs?|lengths?|length|rolls?|नग|पीस|अदद)\b",
    re.I,
)
BARE_TRAILING_QTY = re.compile(r"^\s*(.+?)\s+(\d{1,4})\s*$")
SUFFIX_PATTERN = "|".join(sorted(BEARING_SUFFIXES, key=len, reverse=True))
BEARING = re.compile(
    rf"\b(\d{{4,5}})((?:[\s\-/]*(?:{SUFFIX_PATTERN})\b)*)",
    re.I,
)
LABELED_PART = re.compile(
    r"\b(?:p/?n|part\s*(?:no\.?|number|#)?|model(?:\s*no\.?)?|mod\.?|cat\.?\s*no\.?|mpn|sku|ref)\b"
    r"\s*[:=\-#]?\s*([A-Z0-9][A-Z0-9\-/\.]{2,28})",
    re.I,
)
PN_PREFIXED = re.compile(r"\b(?:PN|P/N|MPN)\s*[:=\-#]?\s*([A-Z0-9][A-Z0-9\-/\.]{2,24})", re.I)
SPEC_MEASUREMENT = re.compile(r"^\d+(?:\.\d+)?(?:HP|RPM|KV|KW|VAC|VDC|HZ|AMP|IN|MM|CM|PSI|BAR|SS)$", re.I)
HEADER_LINE = re.compile(
    r"^\s*(?:simple parts list|mechanical spare parts list|spare parts list|spare parts pricelist|"
    r"item list for spare part sales|bill of materials|australian dollars|page \d+ of \d+|"
    r"cat\.?\s*no\.?\s+description\b)"
    r"|\beq\s*loc(?:\s*no\.?)?\b",
    re.I,
)
PART = re.compile(r"\b(?=[A-Z0-9\-/]*\d)[A-Z0-9]+(?:[\-/][A-Z0-9]+)*\b", re.I)
DATE_LIKE = re.compile(r"^\d{1,4}[/\-]\d{1,2}[/\-]\d{1,4}$")
LOOKALIKE = str.maketrans("OIlSBZG", "0115826")
CATALOG_CODE_RE = re.compile(r"\b(?:BLT|NUT|SCR|WSH|BRG|BEL)[\-\s]?\d{3}\b", re.I)
METRIC_SPEC_RE = re.compile(r"\b(M\d{1,2}(?:\s*[x×\*]\s*\d{1,3})?|[AB]\d{2})\b", re.I)
STRIKETHROUGH_RE = re.compile(r"~~(.+?)~~|\[(?:crossed\s*out|strike)\s*:?\s*(.+?)\]", re.I)

_BRAND_BY_UPPER = {b.upper(): b for b in BRANDS}
_BRAND_BY_LOOKALIKE = {b.upper().translate(LOOKALIKE): b for b in BRANDS}

_TBL_COL_PATTERNS = [
    re.compile(r"\b(?:part\s*no|partno|cat\.?\s*no|stock\s*code|order\s*no)\b", re.I),
    re.compile(r"\b(?:description|osccription|part\s*name|label)\b", re.I),
    re.compile(r"\b(?:qty|qoh|anz\.?|quantity)\b", re.I),
    re.compile(r"\b(?:m\.?r\.?p\.?|rrp|gst|location|remarks|unit)\b", re.I),
]


@dataclass
class ValidationSummary:
    classification: str
    reason: str
    items: list[dict] = field(default_factory=list)
    needs_ai: bool = False
    is_prose_or_document: bool = False
    context_hits: list[str] = field(default_factory=list)
    expected_rows: int = 0
    detected_languages: list[str] = field(default_factory=lambda: ["en"])


def normalise_part(part: str) -> str:
    return re.sub(r"[\s\-]", "", part).upper()


def detect_script_language(text: str) -> str:
    has_deva = bool(re.search(r"[\u0900-\u097F]", text))
    has_latin = bool(re.search(r"[A-Za-z]", text))
    if has_deva and has_latin:
        return "hi-en"
    if has_deva:
        return "hi"
    if re.search(r"[\u0980-\u09FF]", text):
        return "bn"
    if re.search(r"[\u0A80-\u0AFF]", text):
        return "gu"
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "ta"
    if re.search(r"[\u0600-\u06FF]", text):
        return "ur"
    return "en"


def normalise_multilingual_text(text: str) -> str:
    """Convert Devanagari digits and map known Hindi/Marathi terms to English equivalents."""
    out = (text or "").translate(DEVANAGARI_DIGITS)
    for src, dst in MULTILINGUAL_TERM_MAP.items():
        out = out.replace(src, f" {dst} ")
    return re.sub(r"\s+", " ", out).strip()


def _has_lookalike_ambiguity(part: str) -> bool:
    if not part:
        return False
    if re.search(r"(?:\d[OI]|[OI]\d)", part, re.I):
        return True
    if re.search(r"(?:\d{2,}[ZG]|[ZG]\d{2,})", part, re.I):
        return True
    if re.search(r"\b\d{4,5}[\s\-/]*2R5", part, re.I):
        return True
    return False


def _suggest_part_correction(token: str) -> str:
    upper = token.upper()
    fixed = upper.translate(LOOKALIKE)
    if fixed != upper and fixed.isdigit():
        return fixed
    parts = re.split(r"([\s\-/]+)", upper)
    changed = False
    new_parts = []
    for idx, seg in enumerate(parts):
        if idx == 0 and any(c.isdigit() for c in seg):
            seg_fixed = seg.translate(LOOKALIKE)
            if seg_fixed != seg and seg_fixed.isdigit():
                new_parts.append(seg_fixed)
                changed = True
                continue
        if idx > 0 and re.fullmatch(r"2R5(1|H)?", seg):
            new_parts.append(seg.replace("5", "S"))
            changed = True
            continue
        new_parts.append(seg)
    if changed:
        return "".join(new_parts)
    return ""


def find_brand(text: str) -> tuple[str, bool]:
    upper = text.upper()
    for b_upper, brand in sorted(_BRAND_BY_UPPER.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(rf"\b{re.escape(b_upper)}\b", upper):
            return brand, True

    words = re.findall(r"[A-Za-z0-9\-&]+", upper)
    for word in words:
        if len(word) >= 3:
            look = word.translate(LOOKALIKE)
            if look in _BRAND_BY_LOOKALIKE and word != look:
                return _BRAND_BY_LOOKALIKE[look], False
    for word in words:
        if len(word) > 3 and word.isalpha():
            close = get_close_matches(word, _BRAND_BY_UPPER, n=1, cutoff=0.8)
            if close:
                return _BRAND_BY_UPPER[close[0]], False
    return "", True


def find_product(text: str) -> str:
    norm = normalise_multilingual_text(text)
    subject = re.split(r"\bfor\b", norm, maxsplit=1, flags=re.I)[0]
    subject_matches = [
        (len(alias), name)
        for name, aliases in PRODUCTS.items()
        for alias in aliases
        if re.search(rf"(?<!\w){re.escape(alias)}s?(?!\w)", subject, re.I)
    ]
    if subject_matches:
        return max(subject_matches)[1]
    matches = [
        (len(alias), name)
        for name, aliases in PRODUCTS.items()
        for alias in aliases
        if re.search(rf"(?<!\w){re.escape(alias)}s?(?!\w)", norm, re.I)
    ]
    return max(matches)[1] if matches else ""


def _is_non_part_number(token: str, has_label_prefix: bool, has_context: bool) -> bool:
    if DATE_LIKE.match(token):
        return True
    if token.isdigit():
        num = int(token)
        if 1900 <= num <= 2099 and not (has_label_prefix or has_context):
            return True
        if len(token) >= 8 and not has_label_prefix:
            return True
    return False


def find_part(text: str, has_context: bool = False) -> tuple[str, str]:
    pn_pref = PN_PREFIXED.search(text)
    if pn_pref:
        full_pn = pn_pref.group(0).strip(".,;:")
        cand = pn_pref.group(1).strip(".,;:")
        val = full_pn.upper() if re.match(r"^(?:PN)\d", full_pn, re.I) else cand.upper()
        if any(c.isdigit() for c in val) and not DATE_LIKE.match(val):
            return val, _suggest_part_correction(val)

    labeled = LABELED_PART.search(text)
    if labeled:
        candidate = labeled.group(1).strip(".,;:")
        if any(c.isdigit() for c in candidate) and not DATE_LIKE.match(candidate):
            suggestion = _suggest_part_correction(candidate)
            return candidate.upper(), suggestion

    bearing = BEARING.search(text)
    if bearing:
        base = bearing[1]
        suffixes = re.findall(SUFFIX_PATTERN, bearing[2], re.I)
        if suffixes or has_context or not (1900 <= int(base) <= 2099):
            part_str = " ".join([base, *suffixes]).upper()
            for token in PART.findall(text):
                if token.upper().startswith(base) and len(token) > len(part_str):
                    part_str = token.upper()
                    break
            return part_str, _suggest_part_correction(part_str)

    for token in PART.findall(text):
        if len(token) < 4 or SPEC_MEASUREMENT.match(token):
            continue
        if _is_non_part_number(token, has_label_prefix=bool(labeled), has_context=has_context):
            continue
        suggestion = _suggest_part_correction(token)
        return token.upper(), suggestion

    return "", ""


def _line_context_hits(text: str) -> list[str]:
    lower = normalise_multilingual_text(text).lower()
    hits = []
    for term in CONTEXT_TERMS:
        if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lower):
            hits.append(term)
    return hits


def _analyze_prose(lines: list[tuple[str, float]]) -> tuple[bool, int, int]:
    all_text = " ".join(t for t, _ in lines)
    words = re.findall(r"[A-Za-z']+", all_text.lower())
    prose_hits = sum(1 for w in words if w in PROSE_STOPWORDS)
    avg_words = len(words) / max(len(lines), 1)
    is_prose = (
        (prose_hits >= 4 and len(words) >= 11)
        or (prose_hits >= 3 and avg_words >= 5 and len(lines) >= 2)
    )
    return is_prose, prose_hits, len(words)


def _normalise_input_lines(lines: Iterable) -> list[tuple[str, float, int, list[tuple[str, float]], tuple[int, int, int, int] | None]]:
    out = []
    for entry in lines:
        if isinstance(entry, tuple):
            if len(entry) >= 4:
                bbox = entry[4] if len(entry) >= 5 else None
                out.append((str(entry[0]), float(entry[1]), int(entry[2]), list(entry[3]), bbox))
            else:
                text, conf = entry[0], entry[1]
                out.append((str(text), float(conf), 0, [], None))
        else:
            bbox = entry.bbox if getattr(entry, "bbox", (0, 0, 0, 0)) != (0, 0, 0, 0) else None
            out.append((entry.text, float(entry.confidence), int(entry.block_num), list(entry.words), bbox))
    return out


def _enrich_with_catalog(item: dict) -> dict:
    """Compare parsed item against SpareLink.Products.json without silently altering part_number."""
    part = item.get("part_number", "")
    has_doubt = (
        bool(item.get("suggestion"))
        or _has_lookalike_ambiguity(part)
        or (item.get("confidence") is not None and item.get("confidence", 100.0) < 72)
    )
    query_text = " ".join(
        p for p in (
            item.get("normalized_name", ""),
            item.get("raw_text", ""),
            item.get("size", ""),
        ) if p
    )
    cat_res: CatalogMatchResult = match_catalog(
        query_text,
        part_number=part,
        product_name=item.get("name", ""),
        has_lookalike_doubt=has_doubt,
    )

    reasons = dict(item.get("uncertain_reasons") or {})
    uncertain = list(item.get("uncertain") or [])

    item["catalog_code"] = ""
    item["category"] = item.get("category") or ""
    item["size"] = item.get("size") or ""
    item["length_mm"] = item.get("length_mm")
    item["catalog_status"] = cat_res.status
    item["catalog_match_type"] = cat_res.match_type
    item["candidates"] = [c.to_candidate() for c in cat_res.candidates]
    item["alternatives"] = list(item["candidates"])

    if cat_res.status == "exact" and cat_res.best is not None:
        best = cat_res.best
        item["catalog_code"] = best.code
        item["category"] = best.category
        item["size"] = best.size
        item["length_mm"] = best.length_mm
        if not item.get("name"):
            item["name"] = best.name
            if "name" in uncertain:
                uncertain.remove("name")
                reasons.pop("name", None)
        if not item.get("part_number") and cat_res.match_type in ("code", "spec", "name", "alias"):
            item["part_number"] = best.code if cat_res.match_type == "code" else (best.size or best.code)
            if "part_number" in uncertain and (item.get("confidence") or 0) >= 80:
                uncertain.remove("part_number")
                reasons.pop("part_number", None)
        item["verification_status"] = "uncertain" if uncertain else "verified"

    elif cat_res.status == "possible" and cat_res.best is not None:
        best = cat_res.best
        item["catalog_code"] = best.code
        item["category"] = best.category
        item["size"] = best.size
        item["length_mm"] = best.length_mm
        if not item.get("name"):
            item["name"] = best.name
        if "name" not in uncertain:
            uncertain.append("name")
        reasons.setdefault("name", cat_res.reason)
        if has_doubt and "part_number" not in uncertain:
            uncertain.append("part_number")
        item["verification_status"] = "uncertain"

    elif cat_res.status == "ambiguous":
        if "name" not in uncertain:
            uncertain.append("name")
        reasons["name"] = cat_res.reason
        item["verification_status"] = "uncertain"

    else:
        item["verification_status"] = "uncertain" if uncertain else "unmatched"

    ordered_fields = ["name", "brand", "part_number", "quantity"]
    item["uncertain"] = [f for f in ordered_fields if f in uncertain]
    item["uncertain_reasons"] = reasons
    return item


def _build_item(cluster: dict) -> dict:
    confs = cluster["confs"]
    avg_conf = round(sum(confs) / len(confs), 1) if confs else 0.0
    part = cluster["part"]
    product = cluster["product"][:100].strip()
    brand = cluster["brand"][:60].strip()
    exact_brand = cluster["exact_brand"]
    suggestion = cluster["suggestion"]
    quantity = cluster["quantity"]
    raw_joined = " | ".join(cluster["raw_lines"])
    norm_joined = normalise_multilingual_text(raw_joined)

    part_tokens = set(re.findall(r"[A-Z0-9]+", part.upper()))
    min_part_conf = avg_conf
    for word, wconf in cluster["words"]:
        w_clean = re.sub(r"[^A-Z0-9]", "", word.upper())
        if w_clean and w_clean in part_tokens:
            min_part_conf = min(min_part_conf, wconf)

    lookalike_doubt = _has_lookalike_ambiguity(part)
    uncertain_reasons: dict[str, str] = {}
    if not product:
        uncertain_reasons["name"] = "Product type not recognised from label"
    if not brand:
        uncertain_reasons["brand"] = "Brand not detected on label"
    elif not exact_brand:
        uncertain_reasons["brand"] = "Fuzzy brand match — verify spelling"

    if not part:
        uncertain_reasons["part_number"] = "Part number not detected"
    elif suggestion:
        uncertain_reasons["part_number"] = (
            f"Possible character confusion (O/0, I/1, S/5, B/8, Z/2, G/6 — did you mean {suggestion}?)"
        )
    elif lookalike_doubt:
        uncertain_reasons["part_number"] = "Contains lookalike characters — verify carefully"
    elif min_part_conf < 80:
        uncertain_reasons["part_number"] = f"Low OCR confidence ({min_part_conf:.0f}%)"

    if quantity is None:
        uncertain_reasons["quantity"] = "Quantity not visible on label"
    elif avg_conf < 80:
        uncertain_reasons["quantity"] = f"Low OCR confidence ({avg_conf:.0f}%)"

    if cluster.get("crossed_out"):
        uncertain_reasons["name"] = "Entry appears crossed out — excluded unless restored"

    ordered_fields = ["name", "brand", "part_number", "quantity"]
    uncertain = [f for f in ordered_fields if f in uncertain_reasons]

    bbox = cluster.get("bbox")
    source_region = list(bbox) if bbox else None

    item = {
        "sequence": int(cluster.get("sequence", 1)),
        "page": int(cluster.get("page", 1)),
        "name": product,
        "normalized_name": product or norm_joined[:100],
        "original_text": raw_joined,
        "brand": brand,
        "part_number": part,
        "manufacturer_part_number": part or None,
        "suggestion": suggestion,
        "quantity": quantity,
        "language": detect_script_language(raw_joined),
        "crossed_out": bool(cluster.get("crossed_out", False)),
        "corrected_text": cluster.get("corrected_text"),
        "source_region": source_region,
        "uncertain": uncertain,
        "uncertain_reasons": uncertain_reasons,
        "confidence": round(min(avg_conf, min_part_conf) if part else avg_conf, 1),
        "raw_text": raw_joined,
        "_has_label_prefix": cluster.get("has_label_prefix", False),
        "_context_hits": list(cluster.get("context_hits", [])),
    }
    return _enrich_with_catalog(item)


def assign_sequences(items: list[dict], page: int = 1) -> list[dict]:
    """Preserve exact visual extraction sequence without reordering."""
    for idx, item in enumerate(items, start=1):
        item["sequence"] = idx
        item["page"] = page
    return items


def _split_unstructured_segments(text: str) -> list[str]:
    coarse = [seg.strip() for seg in re.split(r"[;\n]+", text) if seg.strip()]
    out: list[str] = []
    for seg in coarse:
        comma_parts = [p.strip() for p in seg.split(",") if p.strip()]
        if len(comma_parts) > 1 and all(
            find_product(normalise_multilingual_text(p)) or CATALOG_CODE_RE.search(p)
            for p in comma_parts
        ):
            pieces = comma_parts
        else:
            pieces = [seg]

        for piece in pieces:
            norm = normalise_multilingual_text(piece)
            marked = re.sub(
                r"\b(\d{1,6}\s*(?:pcs?|pc|nos?|units?|unit|pieces|ea|each|bx|sets?|pairs?))\s+(?=[A-Za-z0-9\u0900-\u097F])",
                r"\1\n",
                norm,
                flags=re.I,
            )
            sub = [s.strip() for s in marked.splitlines() if s.strip()]
            if len(sub) > 1 and all(
                find_product(s) or CATALOG_CODE_RE.search(s) for s in sub
            ):
                out.extend(sub)
            else:
                out.append(piece)
    return out


def _is_table_header(text: str) -> dict | None:
    hits = sum(1 for pat in _TBL_COL_PATTERNS if pat.search(text))
    if hits < 2:
        return None
    return {
        "has_qty": bool(re.search(r"\b(?:qty|qoh|anz\.?|quantity)\b", text, re.I)),
        "has_mrp": bool(re.search(r"\b(?:m\.?r\.?p\.?|rrp|gst)\b", text, re.I)),
        "has_loc": bool(re.search(r"\blocation\b", text, re.I)),
        "has_order": bool(re.search(r"\border\s*no\b", text, re.I)),
        "has_pricelist": bool(re.search(r"\b(?:stock\s*code|rrp|per)\b", text, re.I)),
    }


def _clean_desc_name(raw_desc: str, remove_tokens: list[str]) -> str:
    text = raw_desc
    for tok in remove_tokens:
        if tok:
            text = re.sub(re.escape(tok), " ", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip(" ,.;:-")
    return text[:100]


def _parse_table_mode(norm_lines: list[tuple[str, float, int, list[tuple[str, float]], tuple[int, int, int, int] | None]]) -> tuple[list[dict], int, bool]:
    active_hdr: dict | None = None
    items: list[dict] = []
    data_lines_seen = 0

    for text, conf, _block_num, words, bbox in norm_lines:
        clean = re.sub(r"[|_\[\]]+", " ", text)
        clean = re.sub(r"\s+", " ", clean).strip()
        if not clean:
            continue
        hdr = _is_table_header(clean)
        if hdr:
            active_hdr = hdr
            continue
        if HEADER_LINE.match(clean):
            continue
        if active_hdr is None:
            continue

        if (
            items
            and len(clean.split()) <= 3
            and not re.search(r"\d", clean)
            and re.fullmatch(r"[A-Za-z,\.\-\s\+]{2,25}", clean)
        ):
            prev = items[-1]
            if len(prev["name"]) + len(clean) + 1 <= 100:
                prev["name"] = f"{prev['name']} {clean}".strip()
                prev["raw_text"] += f" | {text}"
                prev["original_text"] = prev["raw_text"]
            continue

        data_lines_seen += 1
        brand, exact_brand = find_brand(clean)
        product_kw = find_product(clean)

        if active_hdr["has_order"]:
            m_ord = re.match(
                r"^(?:(\d{1,2}[a-z]?|\d{1,2}-\d{1,2})[.\s=]+)?(\d{3}\s*\d{3}\s*\d{3})\s+(\d{1,4})\s+(.+)$",
                clean,
                re.I,
            )
            if m_ord:
                part = re.sub(r"\s+", " ", m_ord.group(2)).strip()
                qty = int(m_ord.group(3))
                name = m_ord.group(4).strip(" ,.-")
                items.append(_build_item({
                    "brand": brand,
                    "exact_brand": exact_brand,
                    "product": name or product_kw,
                    "part": part,
                    "suggestion": "",
                    "quantity": qty,
                    "confs": [conf],
                    "raw_lines": [text],
                    "words": list(words),
                    "bbox": bbox,
                    "has_label_prefix": True,
                    "context_hits": ["order no", "anz"],
                }))
                continue
            m_no_ord = re.match(r"^(\d{1,2}[a-z]?)[.\s=]+(\d{1,4})\s+([A-Za-z].+)$", clean)
            if m_no_ord:
                idx_tok, qty_tok, name = m_no_ord.groups()
                items.append(_build_item({
                    "brand": brand,
                    "exact_brand": exact_brand,
                    "product": name.strip(" ,.-"),
                    "part": f"ITEM-{idx_tok}",
                    "suggestion": "",
                    "quantity": int(qty_tok),
                    "confs": [min(conf, 72.0)],
                    "raw_lines": [text],
                    "words": list(words),
                    "bbox": bbox,
                    "has_label_prefix": False,
                    "context_hits": ["anz"],
                }))
                continue

        if active_hdr["has_mrp"] and active_hdr["has_qty"]:
            m_mrp = re.match(
                r"^(?:\d{1,3}[a-zS]?[.\s]+)?([A-Z0-9]{5,16})\s+(.+?)\s+(\d{1,6})\s+(\d{1,4})\s+([A-Z0-9\-\s\.]{2,20})$",
                clean,
                re.I,
            )
            if m_mrp:
                part, desc, _mrp, qty_s, _loc = m_mrp.groups()
                items.append(_build_item({
                    "brand": brand,
                    "exact_brand": exact_brand,
                    "product": desc.strip(" ,.-"),
                    "part": part.upper(),
                    "suggestion": "",
                    "quantity": int(qty_s),
                    "confs": [conf],
                    "raw_lines": [text],
                    "words": list(words),
                    "bbox": bbox,
                    "has_label_prefix": True,
                    "context_hits": ["part no", "qty"],
                }))
                continue

        if active_hdr["has_pricelist"] and not active_hdr["has_qty"]:
            m_pl = re.match(
                r"^([A-Z]{2,5}[\-][A-Z0-9\-\./]{4,22})\s+(.+?)(?:\s+(?:EACH|EA|PCS|SET)\s+[\d,\.]+)?$",
                clean,
                re.I,
            )
            if m_pl:
                part, desc = m_pl.groups()
                items.append(_build_item({
                    "brand": brand,
                    "exact_brand": exact_brand,
                    "product": desc.strip(" ,.-"),
                    "part": part.upper(),
                    "suggestion": "",
                    "quantity": None,
                    "confs": [conf],
                    "raw_lines": [text],
                    "words": list(words),
                    "bbox": bbox,
                    "has_label_prefix": True,
                    "context_hits": ["stock code"],
                }))
                continue

        q_match = QUANTITY.search(clean)
        qty = int(q_match[1] or q_match[2]) if q_match else None
        rest = QUANTITY.sub(" ", clean).strip()
        part, suggestion = find_part(rest, has_context=True)

        if not part:
            spec_m = CATALOG_CODE_RE.search(rest) or METRIC_SPEC_RE.search(rest)
            if spec_m:
                part = spec_m.group(0).upper()

        desc_work = re.sub(r"\s+[0-9][A-Z0-9]{4,7}$", "", rest, flags=re.I)
        desc_clean = _clean_desc_name(desc_work, [part])
        if product_kw and len(desc_clean) < 3:
            desc_clean = product_kw
        if part or (product_kw and qty is not None):
            items.append(_build_item({
                "brand": brand,
                "exact_brand": exact_brand,
                "product": product_kw or desc_clean,
                "part": part,
                "suggestion": suggestion,
                "quantity": qty,
                "confs": [conf],
                "raw_lines": [text],
                "words": list(words),
                "bbox": bbox,
                "has_label_prefix": True,
                "context_hits": ["table"],
            }))

    if active_hdr and len(items) >= 4:
        b_pref = sum(1 for it in items if re.match(r"^B\d{5,}$", it["part_number"]))
        d8_pref = sum(1 for it in items if re.match(r"^8\d{5,}$", it["part_number"]))
        if b_pref >= 2 and d8_pref >= 1:
            for it in items:
                pn = it["part_number"]
                if re.match(r"^8\d{5,}$", pn):
                    it["suggestion"] = "B" + pn[1:]
                    if "part_number" not in it["uncertain"]:
                        it["uncertain"].append("part_number")
                    it["uncertain_reasons"]["part_number"] = (
                        f"Possible B/8 confusion (did you mean {it['suggestion']}?)"
                    )

    for it in items:
        it.pop("_has_label_prefix", None)
        it.pop("_context_hits", None)

    return assign_sequences(items), data_lines_seen, active_hdr is not None


def parse_line(text: str, confidence: float) -> dict | None:
    items = parse([(text, confidence)])
    return items[0] if items else None


def parse(lines: Iterable) -> list[dict]:
    norm_lines = _normalise_input_lines(lines)
    if not norm_lines:
        return []

    table_items, _, is_table = _parse_table_mode(norm_lines)
    if is_table and table_items:
        return table_items

    is_prose, _, _ = _analyze_prose([(t, c) for t, c, _, _, _ in norm_lines])

    signals = []
    for raw_line, conf, block_num, words, bbox in norm_lines:
        raw_clean = re.sub(r"[|_\[\]]+", " ", raw_line).strip()
        if HEADER_LINE.search(raw_clean):
            continue
        for text in _split_unstructured_segments(raw_line):
            crossed_out = False
            strike_m = STRIKETHROUGH_RE.search(text)
            clean_src = text
            if strike_m:
                crossed_out = True
                clean_src = (strike_m.group(1) or strike_m.group(2) or text).strip()

            norm_text = normalise_multilingual_text(clean_src)
            clean_text = re.sub(r"[|_\[\]]+", " ", norm_text).strip()
            if HEADER_LINE.match(clean_text):
                continue
            match = QUANTITY.search(clean_text)
            quantity = int(match[1] or match[2]) if match else None
            rest = QUANTITY.sub(" ", clean_text).strip()

            if quantity is None and find_product(rest) and not CATALOG_CODE_RE.search(rest) and not BEARING.search(rest):
                m_bare = BARE_TRAILING_QTY.match(rest)
                if m_bare and int(m_bare.group(2)) <= 999:
                    rest = m_bare.group(1).strip()
                    quantity = int(m_bare.group(2))

            brand, exact_brand = find_brand(rest)
            product = find_product(rest)
            ctx_hits = _line_context_hits(clean_text)
            has_prefix = bool(LABELED_PART.search(rest) or PN_PREFIXED.search(rest) or CATALOG_CODE_RE.search(rest))
            part, suggestion = find_part(rest, has_context=bool(brand or product or ctx_hits))
            if not part:
                spec_m = CATALOG_CODE_RE.search(rest) or METRIC_SPEC_RE.search(rest)
                if spec_m:
                    part = spec_m.group(0).upper()
            if not product and part and BEARING.search(rest):
                if brand.upper() in BEARING_BRANDS or re.search(rf"\b(?:{SUFFIX_PATTERN})\b", part, re.I):
                    product = "Bearing"
            if any((brand, product, part, quantity is not None)):
                signals.append({
                    "text": text,
                    "conf": conf,
                    "block_num": block_num,
                    "words": words,
                    "bbox": bbox,
                    "brand": brand,
                    "exact_brand": exact_brand,
                    "product": product,
                    "part": part,
                    "suggestion": suggestion,
                    "quantity": quantity,
                    "crossed_out": crossed_out,
                    "has_prefix": has_prefix,
                    "ctx_hits": ctx_hits,
                })

    if not signals:
        return []

    clusters: list[dict] = []
    current: dict | None = None

    def _new_cluster(sig: dict) -> dict:
        return {
            "brand": sig["brand"],
            "exact_brand": sig["exact_brand"],
            "product": sig["product"],
            "part": sig["part"],
            "suggestion": sig["suggestion"],
            "quantity": sig["quantity"],
            "confs": [sig["conf"]],
            "raw_lines": [sig["text"]],
            "words": list(sig["words"]),
            "bbox": sig["bbox"],
            "block_num": sig["block_num"],
            "crossed_out": sig["crossed_out"],
            "has_label_prefix": sig["has_prefix"],
            "context_hits": set(sig["ctx_hits"]),
        }

    for sig in signals:
        if current is None:
            current = _new_cluster(sig)
            continue

        conflict = (
            (sig["part"] and current["part"] and sig["part"] != current["part"])
            or (sig["brand"] and current["brand"] and sig["brand"] != current["brand"])
            or (sig["product"] and current["product"] and sig["product"] != current["product"])
            or (
                sig["quantity"] is not None
                and current["quantity"] is not None
                and (sig["part"] or sig["product"])
            )
            or sig["crossed_out"] != current["crossed_out"]
        )
        if conflict:
            if current["product"] or current["part"]:
                clusters.append(current)
            current = _new_cluster(sig)
            continue

        if sig["brand"] and not current["brand"]:
            current["brand"] = sig["brand"]
            current["exact_brand"] = sig["exact_brand"]
        if sig["product"] and not current["product"]:
            current["product"] = sig["product"]
        if sig["part"] and not current["part"]:
            current["part"] = sig["part"]
            current["suggestion"] = sig["suggestion"]
        if sig["quantity"] is not None and current["quantity"] is None:
            current["quantity"] = sig["quantity"]
        current["confs"].append(sig["conf"])
        current["raw_lines"].append(sig["text"])
        current["words"].extend(sig["words"])
        current["has_label_prefix"] = current["has_label_prefix"] or sig["has_prefix"]
        current["context_hits"].update(sig["ctx_hits"])

        if not current["product"] and current["part"] and current["brand"].upper() in BEARING_BRANDS:
            if BEARING.search(current["part"]):
                current["product"] = "Bearing"

    if current and (current["product"] or current["part"]):
        clusters.append(current)

    built = [_build_item(c) for c in clusters]

    credible: list[dict] = []
    for item in built:
        has_brand = bool(item["brand"])
        has_product = bool(item["name"])
        has_prefix = bool(item.pop("_has_label_prefix", False))
        ctx_hits = item.pop("_context_hits", [])
        part = item["part_number"]
        has_alnum_part = bool(part and any(c.isalpha() for c in part) and any(c.isdigit() for c in part))
        has_catalog_evidence = item.get("catalog_status") in ("exact", "possible", "ambiguous")

        if is_prose and not (has_brand or has_prefix or (has_product and (has_alnum_part or has_catalog_evidence))):
            continue

        is_credible = (
            has_product
            or has_catalog_evidence
            or (has_brand and bool(part))
            or (has_prefix and bool(part))
            or (has_alnum_part and bool(ctx_hits) and len(part) >= 4)
        )
        if is_credible:
            credible.append(item)

    return assign_sequences(credible)


def validate_ocr_extraction(lines: Iterable, mean_confidence: float = 0.0) -> ValidationSummary:
    norm_lines = _normalise_input_lines(lines)
    raw_pairs = [(t, c) for t, c, _, _, _ in norm_lines]
    is_prose, _, _ = _analyze_prose(raw_pairs)
    all_text = " ".join(t for t, _ in raw_pairs)
    langs = sorted({detect_script_language(t) for t, _ in raw_pairs if t.strip()}) or ["en"]
    ctx_hits = _line_context_hits(all_text)

    table_items, expected_rows, is_table = _parse_table_mode(norm_lines)
    if is_table and table_items:
        coverage_ok = expected_rows == 0 or len(table_items) >= expected_rows * 0.85
        high_conf = (
            coverage_ok
            and mean_confidence >= 78
            and all(
                it["confidence"] >= 75
                and "name" not in it["uncertain"]
                and "part_number" not in it["uncertain"]
                for it in table_items
            )
        )
        return ValidationSummary(
            classification="spare_part",
            reason="Structured spare-parts table extracted.",
            items=table_items,
            needs_ai=not high_conf,
            is_prose_or_document=False,
            context_hits=ctx_hits,
            expected_rows=expected_rows,
            detected_languages=langs,
        )

    items = parse(norm_lines)
    if items:
        non_hdr_lines = sum(1 for t, _ in raw_pairs if not HEADER_LINE.match(t.strip()) and len(t.strip()) > 3)
        missed_many = non_hdr_lines >= 6 and len(items) < non_hdr_lines * 0.5
        non_en = any(l != "en" for l in langs)
        high_conf = (
            not missed_many
            and not non_en
            and all(
                it["confidence"] >= 78
                and "name" not in it["uncertain"]
                and "part_number" not in it["uncertain"]
                for it in items
            )
        )
        return ValidationSummary(
            classification="spare_part",
            reason="Credible industrial spare-part context and identifiers extracted.",
            items=items,
            needs_ai=not high_conf,
            is_prose_or_document=is_prose,
            context_hits=ctx_hits,
            expected_rows=non_hdr_lines,
            detected_languages=langs,
        )

    if not is_prose:
        cat_direct = match_catalog(normalise_multilingual_text(all_text))
        if cat_direct.status in ("exact", "possible", "ambiguous"):
            q_match = QUANTITY.search(normalise_multilingual_text(all_text))
            qty = int(q_match[1] or q_match[2]) if q_match else None
            brand, exact_brand = find_brand(all_text)
            item = _build_item({
                "brand": brand,
                "exact_brand": exact_brand,
                "product": cat_direct.best.name if cat_direct.best else "",
                "part": (
                    cat_direct.best.code
                    if cat_direct.best and cat_direct.match_type == "code"
                    else (cat_direct.best.size if cat_direct.best and cat_direct.best.size else "")
                ),
                "suggestion": "",
                "quantity": qty,
                "confs": [mean_confidence or 75.0],
                "raw_lines": [t for t, _ in raw_pairs],
                "words": [],
                "has_label_prefix": cat_direct.match_type == "code",
                "context_hits": ["catalog"],
            })
            item.pop("_has_label_prefix", None)
            item.pop("_context_hits", None)
            assign_sequences([item])
            return ValidationSummary(
                classification="spare_part",
                reason=cat_direct.reason or "Matched against SpareLink catalog.",
                items=[item],
                needs_ai=cat_direct.status != "exact" or mean_confidence < 78,
                is_prose_or_document=False,
                context_hits=ctx_hits,
                detected_languages=langs,
            )

    if is_prose:
        return ValidationSummary(
            classification="unrelated",
            reason=(
                "Uploaded image appears to contain ordinary text, prose, or a document "
                "rather than an industrial spare part."
            ),
            items=[],
            needs_ai=False,
            is_prose_or_document=True,
            context_hits=ctx_hits,
            detected_languages=langs,
        )

    has_brand = bool(find_brand(all_text)[0])
    has_prod = bool(find_product(all_text))
    meaningful_tokens = re.findall(r"[A-Za-z0-9]{3,}", all_text)
    if meaningful_tokens and mean_confidence >= 70 and not ctx_hits and not has_brand and not has_prod and langs == ["en"]:
        return ValidationSummary(
            classification="unrelated",
            reason=(
                "Unable to identify a spare part — no industrial terminology, "
                "catalog entry, or spare-part context detected."
            ),
            items=[],
            needs_ai=False,
            is_prose_or_document=False,
            context_hits=ctx_hits,
            detected_languages=langs,
        )

    return ValidationSummary(
        classification="uncertain",
        reason="No clear spare-part label could be verified locally.",
        items=[],
        needs_ai=True,
        is_prose_or_document=False,
        context_hits=ctx_hits,
        detected_languages=langs,
    )
