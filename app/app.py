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

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from openai import OpenAI
from pydantic import BaseModel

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


@app.post("/ask")
def ask(req: Ask):
    return assistant.answer(req.question, req.user.id, req.user.role, req.conversation_id)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
