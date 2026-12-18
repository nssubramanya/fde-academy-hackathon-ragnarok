"""RAGnarök /ask service (hackathon/API.md). Ingestion is in ingest.py, database rules in claims.py and the
answering pipeline in rag.py.

Run (from the repository folder):
       pip install -r app/requirements.txt
       cp app/.env.example app/.env        then paste a free key into app/.env
       python app/app.py
Test:  python tools/runner.py --url http://127.0.0.1:8000/ask --questions scenarios/questions.jsonl --out answers.jsonl
       python tools/score.py --scorecard SCORECARD.md
"""
import os
import re
import time

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from openai import OpenAI
from pydantic import BaseModel

import auth
import ingest
import rag

# Read app/.env if it exists. A variable already set in the environment wins, so the hidden test's DATA_DIR applies.
_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_ENV):
    for _line in open(_ENV, encoding="utf-8-sig"):
        _key, _eq, _val = _line.strip().partition("=")
        if _eq and not _key.startswith("#") and _val.strip():
            os.environ.setdefault(_key.strip(), _val.strip())

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))  # the hidden test points this at a changed folder
MODELS = [m.split("|") for m in os.environ.get("LLM_CHAIN", "").split(",") if m.count("|") == 2]  # base_url|model|KEY_ENV_NAME


app = FastAPI()


class User(BaseModel):
    id: str
    role: str


class Ask(BaseModel):
    question: str
    user: User
    conversation_id: str | None = None


def llm(prompt):
    if os.environ.get("LLM_MOCK"):
        return prompt.split("<evidence>\n", 1)[1][:300]  # offline mode for testing the plumbing only
    errors = []
    for base_url, model, key_env in MODELS:  # try each model in turn when one is rate-limited
        key = os.environ.get(key_env, "")
        if key_env != "NONE" and not key:
            errors.append(f"{model}: {key_env} is empty")
            continue
        try:
            client = OpenAI(base_url=base_url, api_key=key or "none", timeout=40)
            out = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                                 max_tokens=700, temperature=0)
            return out.choices[0].message.content
        except Exception as e:
            errors.append(f"{model}: {type(e).__name__}")
    return None if not errors else "No model answered (" + "; ".join(errors) + "). Check LLM_CHAIN and your keys in app/.env."


HEALTH_TTL = 60  # seconds a result is reused, so frequent probes do not use up the free-tier quota
_health = (0.0, False)  # (expiry time, whether a model answered)


def llm_active():
    """True if at least one configured model answers a tiny request right now."""
    for base_url, model, key_env in MODELS:
        key = os.environ.get(key_env, "")
        if key_env != "NONE" and not key:
            continue
        try:
            client = OpenAI(base_url=base_url, api_key=key or "none", timeout=5, max_retries=0)
            client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Reply OK"}], max_tokens=16)
            return True
        except Exception as e:
            print(f"health: {model}: {type(e).__name__}")
    return False


@app.get("/health")
def health():
    global _health
    if os.environ.get("LLM_MOCK"):  # mock mode means the LLM is not enabled
        return JSONResponse({"status": "ERROR"}, status_code=503)
    expires, ok = _health
    if time.monotonic() >= expires:
        ok = llm_active()
        _health = (time.monotonic() + HEALTH_TTL, ok)
    return JSONResponse({"status": "OK" if ok else "ERROR"}, status_code=200 if ok else 503)


assistant = rag.Assistant(DATA_DIR, llm)


def bearer(authorization):
    """The signed-in user, the public guest when no token is sent, or 401 when the token is bad or expired."""
    if not authorization:
        return auth.PUBLIC
    user = auth.read(authorization.removeprefix("Bearer "))
    if not user:
        raise HTTPException(401, "Your session has expired. Please sign in again.")
    return user


@app.post("/ask")
def ask(req: Ask, authorization: str | None = Header(None)):
    """The contract in hackathon/API.md trusts `user` as sent. REQUIRE_AUTH=1 takes it from the session instead."""
    user = req.user
    if os.environ.get("REQUIRE_AUTH") == "1":
        user = User(**bearer(authorization))
    return assistant.answer(req.question, user.id, user.role, req.conversation_id)


# ---------- the web UI ----------

class StaffLogin(BaseModel):
    staff_id: str
    password: str


class ClaimLogin(BaseModel):
    claim_no: str
    phone_last4: str


class UiAsk(BaseModel):
    question: str
    conversation_id: str | None = None


def sign_in(request, account, find, kind, wrong):
    client = request.headers.get("x-forwarded-for", request.client.host).split(",")[0]
    keys = (f"{kind}:{account}", f"{kind}-ip:{client}")
    if auth.locked(*keys):
        raise HTTPException(429, "Too many failed attempts. Try again in 15 minutes.")
    user = find()
    if not user:
        auth.failed(*keys)
        raise HTTPException(401, wrong)
    return {"token": auth.issue(user, kind), "user": user}


@app.post("/api/login/staff")
def login_staff(req: StaffLogin, request: Request):
    staff_id = req.staff_id.strip().upper()
    return sign_in(request, staff_id, lambda: auth.staff_login(assistant.db, staff_id, req.password), "staff",
                   "Wrong staff ID or password.")


@app.post("/api/login/customer")
def login_customer(req: ClaimLogin, request: Request):
    claim_no = req.claim_no.strip().upper()
    return sign_in(request, claim_no, lambda: auth.customer_login(assistant.db, claim_no, req.phone_last4.strip()),
                   "customer", "Those details do not match our records.")


def citations(sources, role):
    """Each source with the passage it points to, filtered and masked for this role. Database rows are not quoted."""
    passages = {}
    for c in assistant.chunks:
        if role in c["roles"]:
            passages[rag.rules.src(c)] = c
    out = []
    for ref in sources:
        c = passages.get(ref)
        out.append({"ref": ref, "page": c["page"] if c else None, "status": c["status"] if c else None,
                    "excerpt": ingest.mask(c["text"][:1500], role) if c else None})
    return out


@app.post("/api/ask")
def ui_ask(req: UiAsk, authorization: str | None = Header(None)):
    user = bearer(authorization)
    out = assistant.answer(req.question, user["id"], user["role"], req.conversation_id)
    return dict(out, citations=citations(out["sources"], user["role"]))


# Words a general speech model tends to get wrong. Whisper uses this as context.
STT_HINT = ("LaneSure motor insurance claims desk, Indian English. Claim CL-26-0004802, policy LS-PC-26-015836, garage G-114. "
            "Nil Depreciation, Nil Dep, Consumables, Engine Protect, compulsory deductible, IDV, surveyor, intimation, "
            "cashless network garage, SIU, No Claim Bonus, Pune, Kolhapur, Gurugram.")
_heard = {}  # client -> times of recent transcriptions, to protect the free quota on a public page


@app.get("/api/transcribe")
def transcribe_available():
    return {"available": bool(os.environ.get("GROQ_API_KEY"))}


@app.post("/api/transcribe")
async def transcribe(request: Request):
    """The recorded audio as the request body, returned as text for the question box. Nothing is asked here."""
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        raise HTTPException(503, "Server speech-to-text is not configured.")
    client = request.headers.get("x-forwarded-for", request.client.host).split(",")[0]
    now = time.monotonic()
    _heard[client] = [t for t in _heard.get(client, []) if now - t < 300]
    if len(_heard[client]) >= 20:
        raise HTTPException(429, "Too many recordings. Please wait a few minutes or type the question.")
    audio = await request.body()
    if not audio or len(audio) > 2_000_000:
        raise HTTPException(413, "The recording is empty or too long.")
    _heard[client].append(now)
    kind = request.headers.get("content-type", "")
    name = "speech." + ("mp4" if "mp4" in kind else "wav" if "wav" in kind else "webm")
    try:
        stt = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=key, timeout=20, max_retries=0)
        out = await run_in_threadpool(stt.audio.transcriptions.create, model="whisper-large-v3-turbo",
                                      file=(name, audio), language="en", prompt=STT_HINT, temperature=0)
    except Exception as e:
        print(f"transcribe: {type(e).__name__}")
        raise HTTPException(503, "Speech-to-text is unavailable right now.")
    return {"text": out.text.strip()}


@app.get("/")
def ui():
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui.html"))


@app.get("/voice")
def voice():
    return RedirectResponse("/")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
