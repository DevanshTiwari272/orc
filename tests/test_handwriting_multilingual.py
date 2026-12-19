"""Tests for handwriting interpretation, multilingual Hindi-English notes, reading order, and quotas."""

import io
import json
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app import catalog, cloud_vision
from app.ai_verifier import reset_model_cache
from app.main import app
from app.parser import parse

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARELINK_DB", str(tmp_path / "hw_test.db"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AI_API_KEY", raising=False)
    monkeypatch.setenv("AI_PROVIDER", "none")
    monkeypatch.setenv("GOOGLE_CLOUD_VISION_ENABLED", "false")
    monkeypatch.delenv("GOOGLE_CLOUD_VISION_API_KEY", raising=False)
    cloud_vision.reset_usage_counter()
    reset_model_cache()
    catalog.reload_catalog()


def test_unstructured_and_multi_entry_line_preserves_original_order():
    items = parse([
        ("V-belt A30 3 pcs", 88),
        ("8mm bolt 10 pcs, 6204 bearing 2 pcs", 88),
        ("बोल्ट M6 x 30 5 नग", 85),
        ("Clutch plate 2", 86),
        ("8mm bolt 4 pcs", 88),
    ])
    assert [it["sequence"] for it in items] == [1, 2, 3, 4, 5, 6]
    assert items[0]["catalog_code"] == "BEL-001" and items[0]["quantity"] == 3
    assert items[1]["catalog_code"] == "BLT-002" and items[1]["quantity"] == 10
    assert items[2]["catalog_code"] == "BRG-002" and items[2]["quantity"] == 2
    assert items[3]["catalog_code"] == "BLT-001" and items[3]["quantity"] == 5
    assert items[3]["language"] in ("hi", "hi-en")
    assert items[4]["name"] == "Clutch" and items[4]["catalog_code"] == "" and items[4]["quantity"] == 2
    assert items[5]["catalog_code"] == "BLT-002" and items[5]["quantity"] == 4


def test_crossed_out_entry_retained_at_sequence_but_flagged():
    items = parse([
        ("Bolt M6 x 30 5 pcs", 90),
        ("~~Hex nut M6 10 pcs~~", 90),
        ("V-belt A30 2 pcs", 90),
    ])
    assert len(items) == 3
    assert [it["sequence"] for it in items] == [1, 2, 3]
    assert items[1]["crossed_out"] is True
    assert "name" in items[1]["uncertain"]


def test_hindi_marathi_terms_normalized_while_preserving_original_script():
    items = parse([
        ("बोल्ट M8 १० नग", 86),
        ("नट M10 4 नग", 86),
        ("बेयरिंग 6205 1 पीस", 86),
    ])
    assert len(items) == 3
    assert items[0]["original_text"] == "बोल्ट M8 १० नग"
    assert items[0]["catalog_code"] == "BLT-002"
    assert items[0]["quantity"] == 10
    assert items[1]["catalog_code"] == "NUT-003"
    assert items[1]["quantity"] == 4
    assert items[2]["catalog_code"] == "BRG-003"
    assert items[2]["quantity"] == 1


def test_review_ui_supports_sequence_crossed_out_and_region_crop():
    html = client.get("/").text
    assert 'id="origPhotoImg"' in html
    assert 'id="regionCanvas"' in html
    assert "showRegionCrop" in html
    assert "_keep_crossed" in html
    assert "UNMATCHED" in html
