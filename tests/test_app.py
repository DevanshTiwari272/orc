import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageEnhance
from app.main import app
from app.parser import parse

client = TestClient(app)
ITEM = {"name": "Bearing", "brand": "SKF", "part_number": "6205 ZZ", "quantity": 4}

@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARELINK_DB", str(tmp_path / "test.db"))

def user(email):
    token = client.post("/register", json={"email": email, "password": "password123"}).json()["token"]
    return {"Authorization": f"Bearer {token}"}

def save(who, *items, confirmed=True):
    return client.post("/inventory", headers=who, json={"confirmed": confirmed, "items": list(items)})

def stock(who):
    return client.get("/inventory", headers=who).json()

def photo(change=lambda i: i, text="SKF Bearing 6205 ZZ Qty: 12"):
    image = Image.new("RGB", (1100, 300), "white")
    ImageDraw.Draw(image).text((40, 110), text, fill="black", font=ImageFont.load_default(size=56))
    out = io.BytesIO()
    change(image).save(out, "PNG")
    return out.getvalue()

@pytest.mark.parametrize("change", [
    lambda i: i, lambda i: i.filter(ImageFilter.GaussianBlur(1.2)),
    lambda i: ImageEnhance.Brightness(i).enhance(0.3), lambda i: i.rotate(90, expand=True),
], ids=["clear", "blurry", "dark", "rotated"])
def test_reads_photo(change):
    response = client.post("/extract", headers=user("a@x.com"), files={"file": ("p.png", photo(change))})
    assert response.status_code == 200, response.text
    item = response.json()["items"][0]
    assert (item["part_number"], item["quantity"]) == ("6205 ZZ", 12)

@pytest.mark.parametrize("data", [photo(text=""), b"not an image"])
def test_unreadable(data):
    who = user("a@x.com")
    assert client.post("/extract", headers=who, files={"file": ("p.png", data)}).status_code == 422

def test_parsing_doubts_and_distinct_suffixes():
    a, b, c = parse([("SKF 6305 2RS", 95), ("SKF 6305 ZZ 3 pcs", 95), ("NSK bearing 62O5", 95)])
    assert a["quantity"] is None and "quantity" in a["uncertain"]
    assert (a["part_number"], b["part_number"], b["quantity"]) == ("6305 2RS", "6305 ZZ", 3)
    assert (c["part_number"], c["suggestion"]) == ("62O5", "6205")

def test_no_silent_overwrite_and_atomic_batch():
    who = user("a@x.com")
    assert save(who, ITEM).status_code == 200
    new = {**ITEM, "part_number": "6204"}
    assert save(who, new, {**ITEM, "quantity": 9}).status_code == 409
    assert [(i["quantity"], i["verified"]) for i in stock(who)] == [(4, 0)]
    assert save(who, {**ITEM, "quantity": 1, "on_existing": "add"}).status_code == 200
    assert stock(who)[0]["quantity"] == 5

@pytest.mark.parametrize("bad", [None, -1, ""])
def test_bad_quantity_rejected(bad):
    who = user("a@x.com")
    assert save(who, {**ITEM, "quantity": bad}).status_code == 422
    assert save(who, ITEM, confirmed=False).status_code == 400
    assert stock(who) == []

def test_duplicates_in_one_batch():
    who = user("a@x.com")
    assert save(who, ITEM, ITEM).status_code == 409
    assert stock(who) == []
    assert save(who, ITEM, {**ITEM, "part_number": "6205-zz", "on_existing": "add"}).status_code == 200
    assert [i["quantity"] for i in stock(who)] == [8]

def test_ownership_and_auth():
    a, b = user("a@x.com"), user("b@x.com")
    save(a, ITEM), save(b, ITEM)
    listing = stock(a)[0]["id"]
    assert client.get("/inventory").status_code == 401
    assert client.patch(f"/inventory/{listing}", headers=b, json={"quantity": 0}).status_code == 404
    assert client.delete(f"/inventory/{listing}", headers=b).status_code == 404
    assert client.delete(f"/inventory/{listing}", headers=a).status_code == 200
    assert stock(b)[0]["part_number"] == "6205 ZZ"
