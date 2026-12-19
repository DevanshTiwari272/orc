"""Authoritative JSON catalog loader and matcher for SpareLink."""

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
import json
import os
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "SpareLink.Products.json"
LOOKALIKE = str.maketrans("OIlSBZG", "0115826")


class CatalogError(ValueError):
    """Raised when the JSON catalog is missing or malformed."""


@dataclass(frozen=True)
class CatalogItem:
    oid: str
    code: str
    name: str
    category: str
    size: str
    length_mm: int | None
    aliases: tuple[str, ...] = ()

    def to_candidate(self) -> dict:
        return {
            "catalog_code": self.code,
            "name": self.name,
            "category": self.category,
            "size": self.size,
            "length_mm": self.length_mm,
        }


@dataclass
class CatalogMatchResult:
    status: str  # "exact" | "possible" | "ambiguous" | "unmatched"
    match_type: str  # "code" | "name" | "alias" | "spec" | "fuzzy" | "none"
    best: CatalogItem | None = None
    candidates: list[CatalogItem] = field(default_factory=list)
    reason: str = ""


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _norm_compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _parse_entry(raw: object, idx: int) -> CatalogItem:
    if not isinstance(raw, dict):
        raise CatalogError(f"Catalog entry #{idx} must be a JSON object.")
    code = str(raw.get("code") or "").strip().upper()
    name = str(raw.get("name") or "").strip()
    if not code or not name:
        raise CatalogError(f"Catalog entry #{idx} is missing required 'code' or 'name'.")

    oid = ""
    raw_id = raw.get("_id")
    if isinstance(raw_id, dict):
        oid = str(raw_id.get("$oid") or "").strip()
    elif raw_id is not None:
        oid = str(raw_id).strip()

    category = str(raw.get("category") or "").strip().lower()
    size = str(raw.get("size") or "").strip().upper()

    raw_len = raw.get("lengthMm")
    length_mm: int | None = None
    if raw_len is not None and raw_len != "":
        try:
            length_mm = int(raw_len)
        except (TypeError, ValueError) as exc:
            raise CatalogError(f"Catalog entry '{code}' has invalid lengthMm: {raw_len!r}") from exc

    raw_aliases = raw.get("aliases") or []
    if not isinstance(raw_aliases, list):
        raise CatalogError(f"Catalog entry '{code}' has non-list aliases.")
    aliases = tuple(str(a).strip() for a in raw_aliases if str(a).strip())

    return CatalogItem(
        oid=oid,
        code=code,
        name=name,
        category=category,
        size=size,
        length_mm=length_mm,
        aliases=aliases,
    )


def load_catalog_from_path(path: Path) -> tuple[CatalogItem, ...]:
    if not path.is_file():
        raise CatalogError(f"Catalog JSON file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CatalogError(f"Invalid catalog JSON in {path}: {exc}") from exc

    if not isinstance(data, list):
        raise CatalogError("Catalog JSON root must be a list of product objects.")
    if not data:
        raise CatalogError("Catalog JSON contains no entries.")

    items: list[CatalogItem] = []
    seen_codes: set[str] = set()
    for idx, entry in enumerate(data):
        item = _parse_entry(entry, idx)
        if item.code in seen_codes:
            raise CatalogError(f"Duplicate catalog code '{item.code}'.")
        seen_codes.add(item.code)
        items.append(item)
    return tuple(items)


@lru_cache(maxsize=4)
def _cached_load(path_str: str) -> tuple[CatalogItem, ...]:
    return load_catalog_from_path(Path(path_str))


def get_catalog() -> tuple[CatalogItem, ...]:
    configured = os.getenv("SPARELINK_CATALOG", "").strip()
    path = Path(configured) if configured else DEFAULT_CATALOG_PATH
    return _cached_load(str(path.resolve()))


def reload_catalog() -> tuple[CatalogItem, ...]:
    _cached_load.cache_clear()
    return get_catalog()


def _extract_specs(text: str) -> dict:
    upper = (text or "").upper()
    lower = upper.lower()

    m_sizes = set(re.findall(r"\b(M\d{1,2})\b", upper))
    for mm_val in re.findall(r"\b(\d{1,2})\s*MM\b", upper):
        if re.search(r"\b(?:bolt|nut|washer|screw|hex|flat)\b", lower):
            m_sizes.add(f"M{mm_val}")

    other_sizes = set(re.findall(r"\b(6\d{3}|[AB]\d{2})\b", upper))
    all_sizes = m_sizes | other_sizes

    lengths: set[int] = set()
    for m in re.finditer(r"\bM\d{1,2}\s*[X×\*]\s*(\d{1,3})\b", upper):
        lengths.add(int(m.group(1)))
    for m in re.finditer(r"\b(\d{1,3})\s*MM\s*(?:LONG|LENGTH|L)\b", upper):
        lengths.add(int(m.group(1)))

    categories: set[str] = set()
    cat_keywords = {
        "bolt": ("bolt", "bolts", "blt"),
        "nut": ("hex nut", "nut", "nuts"),
        "screw": ("screw", "screws", "scr"),
        "washer": ("flat washer", "washer", "washers", "wsh"),
        "bearing": ("ball bearing", "bearing", "bearings", "brg"),
        "belt": ("v-belt", "v belt", "belt", "belts", "bel"),
    }
    for cat, words in cat_keywords.items():
        if any(re.search(rf"\b{re.escape(w)}\b", lower) for w in words):
            categories.add(cat)

    return {
        "sizes": all_sizes,
        "lengths": lengths,
        "categories": categories,
    }


def _dedupe(items: list[CatalogItem]) -> list[CatalogItem]:
    out: list[CatalogItem] = []
    seen: set[str] = set()
    for it in items:
        if it.code not in seen:
            seen.add(it.code)
            out.append(it)
    return out


def match_catalog(
    text: str,
    *,
    part_number: str = "",
    product_name: str = "",
    has_lookalike_doubt: bool = False,
) -> CatalogMatchResult:
    """Match extracted OCR text against SpareLink.Products.json without silent overwrites."""
    try:
        catalog = get_catalog()
    except CatalogError:
        return CatalogMatchResult(status="unmatched", match_type="none")

    combined = " ".join(p for p in (text, product_name, part_number) if p).strip()
    if not combined:
        return CatalogMatchResult(status="unmatched", match_type="none")

    norm_combined = _norm(combined)
    compact_combined = _norm_compact(combined)
    compact_part = _norm_compact(part_number)

    code_hits: list[CatalogItem] = []
    for item in catalog:
        c_compact = _norm_compact(item.code)
        if compact_part and compact_part == c_compact:
            code_hits.append(item)
        elif re.search(rf"(?<![A-Z0-9]){re.escape(item.code)}(?![A-Z0-9])", combined, re.I):
            code_hits.append(item)
        elif c_compact in compact_combined and len(c_compact) >= 5:
            code_hits.append(item)
    code_hits = _dedupe(code_hits)
    if len(code_hits) == 1:
        status = "possible" if has_lookalike_doubt else "exact"
        return CatalogMatchResult(
            status=status,
            match_type="code",
            best=code_hits[0],
            candidates=code_hits,
            reason=(
                f"Catalog code {code_hits[0].code} matched, but OCR has character ambiguity."
                if has_lookalike_doubt
                else f"Exact catalog code match: {code_hits[0].code}."
            ),
        )
    if len(code_hits) > 1:
        return CatalogMatchResult(
            status="ambiguous",
            match_type="code",
            candidates=code_hits,
            reason="Multiple catalog codes detected.",
        )

    name_hits: list[CatalogItem] = []
    for item in catalog:
        n_norm = _norm(item.name)
        n_compact = _norm_compact(item.name)
        if n_norm and (
            re.search(rf"\b{re.escape(n_norm)}\b", norm_combined)
            or (len(n_compact) >= 6 and n_compact in compact_combined)
        ):
            name_hits.append(item)
    name_hits = _dedupe(name_hits)
    if len(name_hits) == 1:
        status = "possible" if has_lookalike_doubt else "exact"
        return CatalogMatchResult(
            status=status,
            match_type="name",
            best=name_hits[0],
            candidates=name_hits,
            reason=f"Matched catalog name: {name_hits[0].name}.",
        )
    if len(name_hits) > 1:
        return CatalogMatchResult(
            status="ambiguous",
            match_type="name",
            candidates=name_hits,
            reason="Multiple catalog names matched.",
        )

    alias_hits: list[CatalogItem] = []
    for item in catalog:
        for alias in item.aliases:
            a_norm = _norm(alias)
            if a_norm and re.search(rf"\b{re.escape(a_norm)}\b", norm_combined):
                alias_hits.append(item)
                break
    alias_hits = _dedupe(alias_hits)
    if len(alias_hits) == 1:
        return CatalogMatchResult(
            status="possible" if has_lookalike_doubt else "exact",
            match_type="alias",
            best=alias_hits[0],
            candidates=alias_hits,
            reason=f"Matched catalog alias for {alias_hits[0].code} ({alias_hits[0].name}).",
        )
    if len(alias_hits) > 1:
        return CatalogMatchResult(
            status="ambiguous",
            match_type="alias",
            candidates=alias_hits,
            reason="Multiple catalog aliases matched.",
        )

    specs = _extract_specs(combined)
    cats = specs["categories"]
    sizes = specs["sizes"]
    lengths = specs["lengths"]

    spec_hits: list[CatalogItem] = []
    if cats or sizes or lengths:
        for item in catalog:
            if cats and item.category not in cats:
                continue
            if sizes and item.size not in sizes:
                continue
            if lengths and (item.length_mm is None or item.length_mm not in lengths):
                continue
            if sizes or (cats and lengths):
                spec_hits.append(item)

        if not spec_hits and cats and sizes and lengths:
            partial = [it for it in catalog if it.category in cats and it.size in sizes]
            if partial:
                return CatalogMatchResult(
                    status="ambiguous",
                    match_type="spec",
                    candidates=partial,
                    reason="Category and size matched, but length differs — select manually.",
                )

        spec_hits = _dedupe(spec_hits)
        if len(spec_hits) == 1:
            status = "possible" if has_lookalike_doubt else "exact"
            return CatalogMatchResult(
                status=status,
                match_type="spec",
                best=spec_hits[0],
                candidates=spec_hits,
                reason=f"Matched specification: {spec_hits[0].code} ({spec_hits[0].name}).",
            )
        if len(spec_hits) > 1:
            return CatalogMatchResult(
                status="ambiguous",
                match_type="spec",
                candidates=spec_hits,
                reason="Multiple catalog items match this specification — select one.",
            )

    if compact_part:
        look_part = compact_part.upper().translate(LOOKALIKE)
        if look_part != compact_part.upper():
            look_hits = [
                it for it in catalog
                if (it.code.replace("-", "") == look_part or it.size == look_part)
                and (not cats or it.category in cats)
            ]
            if len(look_hits) == 1:
                return CatalogMatchResult(
                    status="possible",
                    match_type="fuzzy",
                    best=look_hits[0],
                    candidates=look_hits,
                    reason=f"Possible catalog match (verify OCR): {look_hits[0].code} — {look_hits[0].name}.",
                )

    if cats and not sizes:
        cat_candidates = [it for it in catalog if it.category in cats]
        if cat_candidates:
            return CatalogMatchResult(
                status="ambiguous",
                match_type="spec",
                candidates=cat_candidates[:6],
                reason=f"Category '{next(iter(cats))}' matches multiple sizes — specify size.",
            )

    fuzzy_scored: list[tuple[float, CatalogItem]] = []
    if len(norm_combined) >= 5 and re.search(r"[a-z]{3,}", norm_combined):
        for item in catalog:
            targets = [item.name, *item.aliases]
            best_ratio = max(
                SequenceMatcher(None, norm_combined, _norm(t)).ratio()
                for t in targets
            )
            if best_ratio < 0.85 and len(norm_combined) > len(_norm(item.name)):
                words = norm_combined.split()
                n_len = len(_norm(item.name).split())
                for i in range(max(1, len(words) - n_len + 1)):
                    win = " ".join(words[i : i + n_len])
                    best_ratio = max(best_ratio, SequenceMatcher(None, win, _norm(item.name)).ratio())
            if best_ratio >= 0.85:
                fuzzy_scored.append((best_ratio, item))

    if fuzzy_scored:
        fuzzy_scored.sort(key=lambda pair: pair[0], reverse=True)
        top_score = fuzzy_scored[0][0]
        close_items = _dedupe([it for sc, it in fuzzy_scored if top_score - sc <= 0.04])
        if len(close_items) == 1:
            return CatalogMatchResult(
                status="possible",
                match_type="fuzzy",
                best=close_items[0],
                candidates=close_items,
                reason=f"Possible catalog match (verify OCR): {close_items[0].code} — {close_items[0].name}.",
            )
        return CatalogMatchResult(
            status="ambiguous",
            match_type="fuzzy",
            candidates=close_items[:5],
            reason="Multiple possible catalog matches — select manually.",
        )

    return CatalogMatchResult(status="unmatched", match_type="none")
