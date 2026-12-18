"""Checks sign-in and what each web UI user may see. Run: python eval/test_auth.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))
os.environ.update(LLM_MOCK="1", STAFF_PASSWORDS="ST-003:exec-pw,ST-031:mgr-pw,ST-019:surveyor-pw", REQUIRE_AUTH="")
from fastapi.testclient import TestClient  # noqa: E402

import app  # noqa: E402

web = TestClient(app.app)


def staff(staff_id, password):
    return web.post("/api/login/staff", json={"staff_id": staff_id, "password": password})


def ask(question, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return web.post("/api/ask", json={"question": question}, headers=headers)


assert web.get("/").status_code == 200
assert staff("ST-003", "wrong").status_code == 401
assert staff("ST-019", "surveyor-pw").status_code == 401  # not a UI role
executive = staff("ST-003", "exec-pw").json()
manager = staff("ST-031", "mgr-pw").json()
assert executive["user"]["role"] == "claims_executive" and manager["user"]["role"] == "claims_manager"

phone = "Phone number of the policyholder on claim CL-26-0004577?"
assert ask(phone).json()["refused"]  # a guest
assert ask(phone, executive["token"]).json()["value"] == "XXXXXX8483"
assert not ask(phone, manager["token"]).json()["value"].startswith("X")
assert ask(phone, executive["token"] + "0").status_code == 401  # tampered

status = "What is the status of my claim CL-26-0001184?"
assert web.post("/api/login/customer", json={"claim_no": "CL-26-0001184", "phone_last4": "0000"}).status_code == 401
customer = web.post("/api/login/customer", json={"claim_no": "CL-26-0001184", "phone_last4": "4105"}).json()
assert ask(status, customer["token"]).json()["value"] == "settled"
assert ask(status).json()["refused"]
assert ask("What is the status of claim CL-26-0001847?", customer["token"]).json()["refused"]  # someone else's

out = ask("Work out the payable amount on claim CL-26-0004802", executive["token"]).json()
assert [c["ref"] for c in out["citations"]] == out["sources"]
assert all(c["excerpt"] for c in out["citations"] if not c["ref"].startswith("database"))

for _ in range(5):
    staff("ST-001", "guess")
assert staff("ST-001", "guess").status_code == 429

body = {"question": phone, "user": {"id": "ST-031", "role": "claims_manager"}}
assert not web.post("/ask", json=body).json()["value"].startswith("X")  # the contract's default
os.environ["REQUIRE_AUTH"] = "1"
assert web.post("/ask", json=body).json()["refused"]
print("auth checks passed")
