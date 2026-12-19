"""Comprehensive reliability, validation, AI verification, and format tests for SpareLink."""

import io
import json
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.main import app
from app.parser import parse, validate_ocr_extraction

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARELINK_DB", str(tmp_path / "upgrade_test.db"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AI_API_KEY", raising=False)
    monkeypatch.setenv("AI_PROVIDER", "none")


def auth_headers(email: str = "seller@example.com") -> dict[str, str]:
    resp = client.post("/register", json={"email": email, "password": "password123"})
    if resp.status_code == 409:
        resp = client.post("/login", json={"email": email, "password": "password123"})
    return {"Authorization": f"Bearer {resp.json()['token']}"}


def make_label_image(lines: list[str], *, size=(1000, 500), font_size=38, bg="white", fg="black", text_pos=(50, 60), line_spacing=52, fmt="PNG") -> bytes:
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=font_size)
    x, y = text_pos
    for idx, line in enumerate(lines):
        draw.text((x, y + idx * line_spacing), line, fill=fg, font=font)
    buf = io.BytesIO()
    img.save(buf, fmt)
    return buf.getvalue()


def test_lookalike_characters_not_silently_replaced_and_flagged():
    items = parse([
        ("NSK Bearing 62O5", 92),
        ("SKF Bearing 6305-2R5 Qty: 4", 90),
        ("FAG Bearing 32I0", 72),
    ])
    assert len(items) == 3
    assert items[0]["part_number"] == "62O5"
    assert items[0]["suggestion"] == "6205"
    assert "part_number" in items[0]["uncertain"]
    assert items[1]["part_number"] == "6305-2R5"
    assert items[1]["suggestion"] == "6305-2RS"
    assert items[2]["part_number"] == "32I0"
    assert items[2]["suggestion"] == "3210"


def test_rejects_poetry_and_ordinary_documents_without_ai():
    poem_img = make_label_image(
        [
            "Roses are red, violets are blue,",
            "The summer wind whispers softly to you.",
            "Under the quiet night and silver sky,",
            "Our dreams will never fade or die.",
        ],
        size=(1100, 420),
        font_size=34,
        line_spacing=65,
    )
    resp = client.post("/extract", headers=auth_headers("poem@example.com"), files={"file": ("poem.png", poem_img, "image/png")})
    assert resp.status_code == 422, resp.text
    assert "spare part" in resp.json()["detail"].lower()


def test_rejects_random_numbers_without_spare_part_context():
    summary = validate_ocr_extraction([("123456 2026", 94), ("98765", 91)], 92.5)
    assert summary.classification == "unrelated"
    assert summary.items == []
    assert summary.needs_ai is False


def test_frontend_html_browse_contract():
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert 'id="photo"' in html
    assert ".webp" in html and ".jpeg" in html
    assert '"/extract"' in html
    assert 'confirmed:true' in html
