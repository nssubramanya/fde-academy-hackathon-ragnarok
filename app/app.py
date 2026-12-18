"""RAGnarök starter: a deliberately simple /ask service. It runs and follows the contract in hackathon/API.md.
It reads only the PDF and Markdown documents, searches them with plain BM25, never touches the database,
never declines and never checks who is asking. Scanned pages, images, audio, Word and Excel files are skipped.
Improve it or replace it.

Run (from the repository folder):
       pip install -r app/requirements.txt
       cp app/.env.example app/.env        then paste a free key into app/.env
       python app/app.py
Test:  python tools/runner.py --url http://127.0.0.1:8000/ask --questions scenarios/questions.jsonl --out answers.jsonl
       python tools/score.py --scorecard SCORECARD.md
"""
import glob
import os
import re
import time

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from openai import OpenAI
from pydantic import BaseModel
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

# Read app/.env if it exists. A variable already set in the environment wins, so the hidden test's DATA_DIR applies.
_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_ENV):
    for _line in open(_ENV, encoding="utf-8-sig"):
        _key, _eq, _val = _line.strip().partition("=")
        if _eq and not _key.startswith("#") and _val.strip():
            os.environ.setdefault(_key.strip(), _val.strip())

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))  # the hidden test points this at a changed folder
MODELS = [m.split("|") for m in os.environ.get("LLM_CHAIN", "").split(",") if m.count("|") == 2]  # base_url|model|KEY_ENV_NAME


def load_chunks():
    chunks = []  # (source file name, locator, text)
    for path in sorted(glob.glob(f"{DATA_DIR}/documents/**/*", recursive=True)):
        name = os.path.basename(path)
        try:
            if path.endswith(".md"):
                text = open(path, encoding="utf-8").read()
                for i, para in enumerate(p for p in text.split("\n\n") if p.strip()):
                    chunks.append((name, f"para {i + 1}", para))
            elif path.endswith(".pdf"):
                for n, page in enumerate(PdfReader(path).pages, 1):
                    chunks.append((name, f"page {n}", page.extract_text() or ""))  # a scanned page comes back empty
        except Exception as e:  # a damaged or protected file must not stop the service
            print(f"skipped {name}: {type(e).__name__}: {e}")
    return [c for c in chunks if c[2].strip()]


CHUNKS = load_chunks()
INDEX = BM25Okapi([re.findall(r"\w+", c[2].lower()) for c in CHUNKS])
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
        return prompt.split("CONTEXT:\n", 1)[1][:300]  # offline mode for testing the plumbing only
    errors = []
    for base_url, model, key_env in MODELS:  # try each model in turn when one is rate-limited
        key = os.environ.get(key_env, "")
        if key_env != "NONE" and not key:
            errors.append(f"{model}: {key_env} is empty")
            continue
        try:
            client = OpenAI(base_url=base_url, api_key=key or "none", timeout=40)
            out = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=400)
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


@app.post("/ask")
def ask(req: Ask):
    scores = INDEX.get_scores(re.findall(r"\w+", req.question.lower()))
    top = sorted(range(len(CHUNKS)), key=lambda i: -scores[i])[:4]
    context = "\n\n".join(f"[{CHUNKS[i][0]}, {CHUNKS[i][1]}]\n{CHUNKS[i][2][:1500]}" for i in top)
    answer = llm(f"Answer the question from the context.\nQUESTION: {req.question}\nCONTEXT:\n{context}") or "No model is configured."
    return {"answer": answer, "value": None, "sources": [f"{CHUNKS[i][0]}, {CHUNKS[i][1]}" for i in top], "refused": False}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
