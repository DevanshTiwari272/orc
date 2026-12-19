import logging
import os
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, UploadFile, Header
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from . import ai_verifier, auth, catalog, cloud_vision, db, ocr
from .config import get_ai_settings, get_cloud_vision_settings
from .parser import assign_sequences, validate_ocr_extraction

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sparelink")

app = FastAPI(title="SpareLink")

try:
    _loaded_catalog = catalog.get_catalog()
    logger.info("Loaded SpareLink catalog: %d products", len(_loaded_catalog))
except catalog.CatalogError as exc:
    logger.warning("SpareLink catalog could not be preloaded: %s", exc)


class Text(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")


class Credentials(Text):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)


class Quantity(Text):
    quantity: int = Field(ge=0, le=1_000_000)


class Item(Quantity):
    name: str = Field(min_length=1, max_length=100)
    brand: str = Field(default="", max_length=60)
    part_number: str = Field(min_length=1, max_length=100, pattern=r".*[A-Za-z0-9].*")
    catalog_code: str = Field(default="", max_length=40)
    category: str = Field(default="", max_length=40)
    size: str = Field(default="", max_length=40)
    length_mm: int | None = Field(default=None, ge=0, le=100_000)
    on_existing: str = Field(default="", pattern=r"^(|add|replace)$")


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    confirmed: bool
    items: list[Item] = Field(min_length=1, max_length=100)


def _format_entries(items: list[dict]) -> list[dict]:
    entries = []
    for idx, it in enumerate(items, start=1):
        entries.append({
            "sequence": it.get("sequence", idx),
            "page": it.get("page", 1),
            "original_text": it.get("original_text") or it.get("raw_text", ""),
            "normalized_name": it.get("normalized_name") or it.get("name", ""),
            "catalog_code": it.get("catalog_code") or "UNMATCHED",
            "quantity": it.get("quantity"),
            "size": it.get("size") or None,
            "manufacturer_part_number": it.get("manufacturer_part_number") or it.get("part_number") or None,
            "language": it.get("language", "en"),
            "crossed_out": bool(it.get("crossed_out", False)),
            "corrected_text": it.get("corrected_text"),
            "confidence": it.get("confidence"),
            "verification_status": it.get("verification_status", "uncertain"),
            "source_region": it.get("source_region"),
            "uncertainty_reasons": list((it.get("uncertain_reasons") or {}).values()),
            "alternatives": it.get("alternatives") or it.get("candidates") or [],
        })
    return entries


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent.parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/extract-internal")
def extract_internal(
    file: UploadFile,
    x_ocr_internal_key: str = Header(default=""),
):
    """Internal bridge for the authenticated Dheele Purze Node API."""
    expected = os.getenv("OCR_INTERNAL_KEY", "")
    if not expected or x_ocr_internal_key != expected:
        raise HTTPException(403, "Internal OCR access denied.")
    # Node has already authenticated the retailer. Do not expose this route publicly.
    return extract(file, user=0)



@app.get("/catalog")
def list_catalog(user: int = Depends(auth.current_user)):
    return [c.to_candidate() for c in catalog.get_catalog()]


@app.post("/register")
def register(credentials: Credentials):
    auth.register(credentials.email, credentials.password)
    return {"token": auth.login(credentials.email, credentials.password)}


@app.post("/login")
def login(credentials: Credentials):
    return {"token": auth.login(credentials.email, credentials.password)}


@app.post("/extract")
def extract(file: UploadFile, user: int = Depends(auth.current_user)):
    """Read, validate, and parse a photo/note. Nothing is saved until the user confirms."""
    try:
        image_bytes = file.file.read(10_000_001)
        logger.info(
            "Photo upload: filename=%r content_type=%r bytes=%d user_id=%s",
            file.filename, file.content_type, len(image_bytes), user,
        )
        if len(image_bytes) > 10_000_000:
            raise HTTPException(413, "Image is larger than 10 MB.")

        ai_settings = get_ai_settings()
        ai_enabled = ai_settings["enabled"]
        cv_enabled = get_cloud_vision_settings()["enabled"]
        ocr_res = ocr.extract_ocr_result(image_bytes, allow_empty=(ai_enabled or cv_enabled))
        if not ocr_res.has_visual_content:
            raise ocr.UnreadableImage(
                "No readable text found. Take a closer, sharper photo with good light."
            )

        active_lines = list(ocr_res.lines)
        mean_conf = ocr_res.mean_confidence
        detected_langs: list[str] = []

        if cv_enabled and (not active_lines or mean_conf < 72):
            cv_res = cloud_vision.detect_document_text(image_bytes)
            if cv_res["status"] == "ok" and cv_res["lines"]:
                active_lines = cv_res["lines"]
                mean_conf = round(
                    sum(l.confidence for l in active_lines) / len(active_lines), 1
                )
                detected_langs = cv_res.get("languages") or []
                logger.info("Cloud Vision OCR recovered %d text blocks", len(active_lines))

        logger.info(
            "========== SPARELINK RAW OCR (variant=%s calls=%d mean=%.1f%% lang=%s) ==========",
            ocr_res.best_variant, ocr_res.ocr_calls, mean_conf, ocr_res.tess_lang,
        )
        for line in active_lines:
            logger.info("OCR %.1f%% | %s", line.confidence, line.text)

        document_type = "printed_parts_list" if len(active_lines) >= 6 else "industrial_label"
        reading_direction = "ltr"
        ai_status = "skipped"

        if not active_lines:
            if not ai_enabled:
                raise HTTPException(
                    422,
                    "Unable to identify this part — please take another clearer photograph.",
                )
            ai_res = ai_verifier.verify_with_ai(image_bytes, [], [], ocr_res.image_size)
            ai_status = ai_res.get("status", "error")
            if ai_status == "auth_error":
                raise HTTPException(401, ai_res["reason"])
            if ai_status == "quota_exhausted":
                raise HTTPException(429, ai_res["reason"])
            if ai_status == "error":
                raise HTTPException(502, ai_res["reason"])
            accepted, message, items = ai_verifier.apply_ai_verification([], ai_res)
            if not accepted:
                raise HTTPException(422, message)
            document_type = ai_res.get("document_type") or "handwritten_vendor_note"
            detected_langs = ai_res.get("detected_languages") or ["en"]
            reading_direction = ai_res.get("reading_direction") or "ltr"
            items = assign_sequences(items)
            return {
                "document_type": document_type,
                "detected_languages": detected_langs,
                "reading_direction": reading_direction,
                "items": items,
                "entries": _format_entries(items),
                "quality_warnings": ocr_res.quality_warnings,
                "ai_status": ai_status,
                "verification": {
                    "classification": ai_res["classification"],
                    "source": "ai",
                    "confidence": ai_res.get("confidence"),
                    "reason": message,
                },
            }

        summary = validate_ocr_extraction(active_lines, mean_conf)
        if not detected_langs:
            detected_langs = summary.detected_languages

        if summary.classification == "unrelated" and not ai_enabled:
            logger.info("Rejected locally as unrelated: %s", summary.reason)
            raise HTTPException(422, summary.reason)

        items = summary.items
        verification_source = "local"
        verification_reason = summary.reason

        # When AI is enabled, always send the original image to the configured vision model
        # rather than letting garbled local OCR (e.g. Hindi read as lang=eng) skip AI.
        if ai_enabled:
            logger.info(
                "Triggering multimodal AI verification (provider=%s local=%s)",
                ai_settings["provider"], summary.classification,
            )
            ai_res = ai_verifier.verify_with_ai(
                image_bytes,
                [l.text for l in active_lines],
                summary.items,
                ocr_res.image_size,
            )
            ai_status = ai_res.get("status", "error")
            if ai_status == "ok":
                accepted, message, items = ai_verifier.apply_ai_verification(summary.items, ai_res)
                if not accepted:
                    logger.info("Rejected by AI verification: %s", message)
                    raise HTTPException(422, message)
                document_type = ai_res.get("document_type") or document_type
                detected_langs = ai_res.get("detected_languages") or detected_langs
                reading_direction = ai_res.get("reading_direction") or reading_direction
                verification_source = "local+ai"
                verification_reason = message
            elif ai_status in ("auth_error", "quota_exhausted", "error"):
                verification_reason = f"{summary.reason} ({ai_res['reason']})"
                if not items:
                    status_code = 401 if ai_status == "auth_error" else (429 if ai_status == "quota_exhausted" else 502)
                    raise HTTPException(status_code, ai_res["reason"])

        items = assign_sequences(items)
        logger.info("========== SPARELINK PARSED ITEMS ==========")
        for index, item in enumerate(items, start=1):
            logger.info("Item %d: %s", index, item)

        if not items:
            raise HTTPException(
                422,
                "Unable to identify this part — please take another clearer photograph or enter details manually.",
            )
        return {
            "document_type": document_type,
            "detected_languages": detected_langs,
            "reading_direction": reading_direction,
            "items": items,
            "entries": _format_entries(items),
            "quality_warnings": ocr_res.quality_warnings,
            "ai_status": ai_status,
            "verification": {
                "classification": "spare_part",
                "source": verification_source,
                "confidence": round(mean_conf / 100.0, 2),
                "reason": verification_reason,
            },
        }

    except ocr.UnreadableImage as error:
        logger.warning("Photo could not be read: %s", error)
        raise HTTPException(422, str(error)) from error
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Unexpected SpareLink photo extraction failure")
        raise HTTPException(
            500, "Photo extraction failed. Check the backend terminal for details."
        ) from error
    finally:
        file.file.close()


@app.get("/inventory")
def inventory(user: int = Depends(auth.current_user)):
    return db.list_inventory(user)


@app.post("/inventory")
def save(body: Confirmation, user: int = Depends(auth.current_user)):
    if not body.confirmed:
        raise HTTPException(400, "Confirm the items before saving.")
    try:
        db.save_items(user, [item.model_dump() for item in body.items])
    except db.Conflict as conflict:
        raise HTTPException(409, detail=conflict.args[0]) from conflict
    return {"saved": len(body.items)}


@app.patch("/inventory/{listing_id}")
def update(listing_id: int, body: Quantity, user: int = Depends(auth.current_user)):
    if not db.update_quantity(user, listing_id, body.quantity):
        raise HTTPException(404, "Item not found.")
    return {"ok": True}


@app.delete("/inventory/{listing_id}")
def delete(listing_id: int, user: int = Depends(auth.current_user)):
    if not db.delete_listing(user, listing_id):
        raise HTTPException(404, "Item not found.")
    return {"ok": True}
