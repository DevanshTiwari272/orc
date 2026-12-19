import os
import sqlite3
from contextlib import contextmanager
from .parser import normalise_part

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, email TEXT UNIQUE, password BLOB, salt BLOB);
CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user_id INTEGER, expires REAL);
CREATE TABLE IF NOT EXISTS products(id INTEGER PRIMARY KEY, name TEXT, brand TEXT, part_number TEXT,
  brand_key TEXT, part_key TEXT, catalog_code TEXT DEFAULT '', category TEXT DEFAULT '',
  size TEXT DEFAULT '', length_mm INTEGER, UNIQUE(brand_key, part_key));
CREATE TABLE IF NOT EXISTS listings(id INTEGER PRIMARY KEY, user_id INTEGER, product_id INTEGER,
  quantity INTEGER NOT NULL CHECK(quantity >= 0), verified INTEGER NOT NULL DEFAULT 0,
  UNIQUE(user_id, product_id));
"""


class Conflict(Exception):
    pass


def _ensure_product_columns(db: sqlite3.Connection) -> None:
    cols = {row["name"] for row in db.execute("PRAGMA table_info(products)").fetchall()}
    migrations = {
        "catalog_code": "ALTER TABLE products ADD COLUMN catalog_code TEXT DEFAULT ''",
        "category": "ALTER TABLE products ADD COLUMN category TEXT DEFAULT ''",
        "size": "ALTER TABLE products ADD COLUMN size TEXT DEFAULT ''",
        "length_mm": "ALTER TABLE products ADD COLUMN length_mm INTEGER",
    }
    for col, sql in migrations.items():
        if col not in cols:
            db.execute(sql)


@contextmanager
def connect():
    """One transaction: commits on success, rolls back on any error."""
    db = sqlite3.connect(os.getenv("SPARELINK_DB", "sparelink.db"), timeout=10)
    db.row_factory = sqlite3.Row
    try:
        db.executescript(SCHEMA)
        _ensure_product_columns(db)
        with db:
            yield db
    finally:
        db.close()


def list_inventory(user_id):
    with connect() as db:
        return [
            dict(r)
            for r in db.execute(
                "SELECT l.id, name, brand, part_number, catalog_code, category, size, length_mm, "
                "quantity, verified FROM listings l "
                "JOIN products p ON p.id = l.product_id WHERE user_id = ? ORDER BY name",
                (user_id,),
            )
        ]


def save_items(user_id, items):
    """All or nothing. An existing listing changes only when on_existing is 'add' or 'replace'."""
    with connect() as db:
        db.execute("BEGIN IMMEDIATE")
        conflicts = []
        for index, item in enumerate(items):
            keys = (item["brand"].strip().upper(), normalise_part(item["part_number"]))
            catalog_code = (item.get("catalog_code") or "").strip().upper()
            category = (item.get("category") or "").strip().lower()
            size = (item.get("size") or "").strip().upper()
            length_mm = item.get("length_mm")
            db.execute(
                "INSERT OR IGNORE INTO products(name, brand, part_number, brand_key, part_key, "
                "catalog_code, category, size, length_mm) VALUES(?,?,?,?,?,?,?,?,?)",
                (item["name"], item["brand"], item["part_number"], *keys,
                 catalog_code, category, size, length_mm),
            )
            product_row = db.execute(
                "SELECT id, catalog_code FROM products WHERE brand_key=? AND part_key=?", keys
            ).fetchone()
            product = product_row[0]
            if catalog_code and not product_row["catalog_code"]:
                db.execute(
                    "UPDATE products SET catalog_code=?, category=?, size=?, length_mm=? WHERE id=?",
                    (catalog_code, category, size, length_mm, product),
                )
            old = db.execute(
                "SELECT id, quantity FROM listings WHERE user_id=? AND product_id=?",
                (user_id, product),
            ).fetchone()
            if not old:
                db.execute(
                    "INSERT INTO listings(user_id, product_id, quantity) VALUES(?,?,?)",
                    (user_id, product, item["quantity"]),
                )
            elif item.get("on_existing") in ("add", "replace"):
                extra = old["quantity"] if item["on_existing"] == "add" else 0
                db.execute(
                    "UPDATE listings SET quantity=?, verified=0 WHERE id=?",
                    (item["quantity"] + extra, old["id"]),
                )
            else:
                conflicts.append({"index": index, "current_quantity": old["quantity"]})
        if conflicts:
            raise Conflict(conflicts)


def update_quantity(user_id, listing_id, quantity):
    with connect() as db:
        return db.execute(
            "UPDATE listings SET quantity=?, verified=0 WHERE id=? AND user_id=?",
            (quantity, listing_id, user_id),
        ).rowcount


def delete_listing(user_id, listing_id):
    with connect() as db:
        return db.execute(
            "DELETE FROM listings WHERE id=? AND user_id=?", (listing_id, user_id)
        ).rowcount
