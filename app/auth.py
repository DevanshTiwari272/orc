import hashlib, hmac, secrets, sqlite3, time
from fastapi import Header, HTTPException
from .db import connect

def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600_000)

def register(email, password):
    salt = secrets.token_bytes(16)
    try:
        with connect() as db:
            db.execute("INSERT INTO users(email, password, salt) VALUES(?,?,?)",
                       (email.lower(), _hash(password, salt), salt))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "That email is already registered.")

def login(email, password):
    with connect() as db:
        user = db.execute("SELECT * FROM users WHERE email=?", (email.lower(),)).fetchone()
        if not user or not hmac.compare_digest(user["password"], _hash(password, user["salt"])):
            raise HTTPException(401, "Wrong email or password.")
        token = secrets.token_urlsafe(32)
        db.execute("INSERT INTO sessions VALUES(?,?,?)", (token, user["id"], time.time() + 86400))
        return token

def current_user(authorization: str = Header("")):
    """One account is one business; its id scopes every inventory query."""
    with connect() as db:
        row = db.execute("SELECT user_id FROM sessions WHERE token=? AND expires>?",
                         (authorization.removeprefix("Bearer "), time.time())).fetchone()
    if not row:
        raise HTTPException(401, "Please sign in.")
    return row["user_id"]
