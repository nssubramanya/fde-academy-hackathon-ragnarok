"""Who the web UI is talking to. Sessions are signed tokens; the role always comes from LaneSure's database.

Staff sign in with a password set in STAFF_PASSWORDS ("ST-003:password,ST-031:password"). Customers need no
account: a claim number and the last four digits of the registered mobile open a session as that customer.
"""
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time

STAFF_ROLES = ("claims_executive", "claims_manager")
PUBLIC = {"id": "PUBLIC", "role": "customer", "name": "Guest"}  # matches no policy, so sees no one's records
LIFETIME = {"staff": 8 * 3600, "customer": 30 * 60}
MAX_FAILURES, WINDOW = 5, 15 * 60
_random = secrets.token_bytes(32)
_failures = {}  # key -> times of recent failures (per server process)


def _secret():
    # set SESSION_SECRET when more than one process serves the app, or sessions will not carry across them
    return os.environ.get("SESSION_SECRET", "").encode() or _random


def _sign(body):
    return hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()


def issue(user, kind):
    body = base64.urlsafe_b64encode(json.dumps(dict(user, exp=time.time() + LIFETIME[kind])).encode()).decode()
    return f"{body}.{_sign(body)}"


def read(token):
    """The user in a token, or None if it is forged or expired."""
    body, _, signature = (token or "").partition(".")
    if not body or not hmac.compare_digest(signature.encode(), _sign(body).encode()):
        return None
    user = json.loads(base64.urlsafe_b64decode(body))
    return user if user.pop("exp") > time.time() else None


def locked(*keys):
    now = time.time()
    for key in keys:
        _failures[key] = [t for t in _failures.get(key, []) if now - t < WINDOW]
    return any(len(_failures[key]) >= MAX_FAILURES for key in keys)


def failed(*keys):
    for key in keys:
        _failures.setdefault(key, []).append(time.time())


def staff_login(db, staff_id, password):
    passwords = dict(p.strip().split(":", 1) for p in os.environ.get("STAFF_PASSWORDS", "").split(",") if ":" in p)
    expected = passwords.get(staff_id)
    rows = db.query("SELECT full_name, role FROM staff WHERE staff_id = ?", staff_id)
    if not expected or not hmac.compare_digest(password.encode(), expected.encode()):
        return None
    if not rows or rows[0]["role"] not in STAFF_ROLES:
        return None
    return {"id": staff_id, "role": rows[0]["role"], "name": rows[0]["full_name"]}


def customer_login(db, claim_no, last4):
    rows = db.query("""SELECT u.customer_id, u.full_name, u.phone FROM claims c JOIN policies p USING (policy_no)
                       JOIN customers u USING (customer_id) WHERE c.claim_no = ?""", claim_no)
    if not rows or len(last4) != 4 or re.sub(r"\D", "", rows[0]["phone"])[-4:] != last4:
        return None
    return {"id": rows[0]["customer_id"], "role": "customer", "name": rows[0]["full_name"]}
