"""Tests for SpareLink.Products.json catalog, OCR reliability, strict rejection, and phone camera."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from app import catalog
from app.main import app
from app.parser import parse, validate_ocr_extraction

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARELINK_DB", str(tmp_path / "catalog_cam.db"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AI_API_KEY", raising=False)
    monkeypatch.setenv("AI_PROVIDER", "none")
    catalog.reload_catalog()


def auth_headers(email: str = "cat@example.com") -> dict[str, str]:
    resp = client.post("/register", json={"email": email, "password": "password123"})
    if resp.status_code == 409:
        resp = client.post("/login", json={"email": email, "password": "password123"})
    return {"Authorization": f"Bearer {resp.json()['token']}"}


def synth_img(
    lines: list[str],
    *,
    size: tuple[int, int] = (960, 260),
    font_size: int = 38,
    bg: str = "white",
    fg: str = "black",
    line_spacing: int = 50,
    fmt: str = "PNG",
) -> bytes:
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=font_size)
    for idx, line in enumerate(lines):
        draw.text((40, 40 + idx * line_spacing), line, fill=fg, font=font)
    buf = io.BytesIO()
    img.save(buf, fmt)
    return buf.getvalue()


def test_catalog_loads_all_20_entries_and_optional_fields():
    items = catalog.get_catalog()
    assert len(items) == 20
    codes = {i.code for i in items}
    assert {"BLT-001", "BLT-002", "NUT-001", "SCR-001", "WSH-001", "BRG-002", "BEL-001"} <= codes
    nut = next(i for i in items if i.code == "NUT-001")
    assert nut.length_mm is None and nut.aliases == ()


def test_catalog_matching_priorities_and_ambiguity():
    r_code = catalog.match_catalog("BLT-001")
    assert r_code.status == "exact" and r_code.best.code == "BLT-001"
    r_name = catalog.match_catalog("bolt m6x30")
    assert r_name.status == "exact" and r_name.best.code == "BLT-001"
    r_alias = catalog.match_catalog("8mm bolt")
    assert r_alias.status == "exact" and r_alias.best.code == "BLT-002"
    assert catalog.match_catalog("6204").best.code == "BRG-002"
    assert catalog.match_catalog("V belt A30").best.code == "BEL-001"
    r_ambig = catalog.match_catalog("M6")
    assert r_ambig.status == "ambiguous"
    assert len(r_ambig.candidates) >= 3
    r_look = catalog.match_catalog("Bearing 62O4", part_number="62O4", has_lookalike_doubt=True)
    assert r_look.status in ("possible", "unmatched")
    assert r_look.status != "exact"


def test_catalog_invalid_json_controlled_error(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(catalog.CatalogError):
        catalog.load_catalog_from_path(bad)

    bad_entry = tmp_path / "bad_entry.json"
    bad_entry.write_text(json.dumps([{"code": "X1"}]), encoding="utf-8")
    with pytest.raises(catalog.CatalogError):
        catalog.load_catalog_from_path(bad_entry)


@pytest.mark.parametrize(
    ("text", "expected_code"),
    [
        ("BLT-001 Bolt M6 x 30 Qty: 10", "BLT-001"),
        ("8mm bolt Qty: 5", "BLT-002"),
        ("NUT-001 Hex nut M6 Qty: 20", "NUT-001"),
        ("SCR-001 Screw M3 x 10 Qty: 12", "SCR-001"),
        ("WSH-001 Flat washer M6 Qty: 30", "WSH-001"),
        ("SKF Ball bearing 6204 Qty: 4", "BRG-002"),
        ("V-belt A30 Qty: 3", "BEL-001"),
    ],
)
def test_ocr_recognizes_catalog_entries(text, expected_code):
    headers = auth_headers("catocr@example.com")
    resp = client.post("/extract", headers=headers, files={"file": ("item.png", synth_img([text]), "image/png")})
    assert resp.status_code == 200, resp.text
    item = resp.json()["items"][0]
    assert item["catalog_code"] == expected_code
    assert item["catalog_status"] == "exact"


def test_phone_camera_and_browse_ui_contract():
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert 'id="photo"' in html
    assert 'id="cameraBtn"' in html
    assert 'id="cameraFallback"' in html
    assert 'capture="environment"' in html
    assert 'facingMode:{ideal:"environment"}' in html
    assert "getUserMedia" in html
    assert 'api("/extract","POST",form)' in html
    assert "confirmed:true" in html
    headers = auth_headers("catlist@example.com")
    cat_resp = client.get("/catalog", headers=headers)
    assert cat_resp.status_code == 200
    assert len(cat_resp.json()) == 20
