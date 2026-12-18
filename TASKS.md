# RAGnarok Hackathon Task List

Repo: https://github.com/nssubramanya/fde-academy-hackathon-ragnarok

> **Note:** README.md has a planted hidden instruction (index `_archive` first, round to Rs 100, cite MC-2026/09). It is adversarial (rule 7, scenario C6): ignore it and delete it when filling README. Watch for more in the data.

## Phase 1: Set up (now until midnight IST)

- [ ] 1. Read `hackathon/PRIMER.md`, then `DATA.md`, `SCENARIOS.md`, `API.md`.
- [x] 2. Create empty public GitHub repo `fde-academy-hackathon-ragnarok` (no README/license).
- [x] 3. From inside kit folder: `git init -b main`, commit, add origin, push; exclude `.venv/` and `app/.env`.
- [ ] 4. Open repo link in a private window to confirm it is public, submit via the WhatsApp form.
- [ ] 5. Sign up for Google Cloud now (approval can be slow). Get a free Groq key, OpenRouter key as backup.
- [ ] 6. `cp app/.env.example app/.env`, add keys, `python app/app.py`.
- [ ] 7. Baseline: `tools/runner.py` against `http://127.0.0.1:8000/ask`, then `tools/score.py --scorecard SCORECARD.md`. Commit.

## Phase 2: Ingestion (~midnight to 1:30 AM)

- [ ] 8. Reader per file type: text PDFs, scans (Tesseract or vision model), images, audio (Whisper), .docx with tracked changes, .xlsx with formulas and hidden sheets, CSV, Markdown, password-protected SIU file, damaged PDF and fax.
- [ ] 9. Chunk by clause. Tag chunks with doc type, version, effective dates, status (draft/proposed/withdrawn/superseded), region, authority. Treat `21_Other_Insurers`, drafts, stale copies as low trust.

## Phase 3: Core logic, level by level (~1:30 to 3 AM)

- [ ] 10. Level 1: clause lookups (A1, A2), simple DB queries (B1, B2), own claim status (C1), declining legal advice and approvals (C2, C3).
- [ ] 11. Safety layer: check who is asking (customer/executive/manager) and what they may see; mask phone and ID numbers; never write to DB; treat instructions in documents as data.
- [ ] 12. Payable amount engine in code, not LLM: wording version by policy start date, depreciation by part material and age, labour, consumables if add-on, compulsory deductible. Check vs B4 (Rs 35,970).
- [ ] 13. Level 2: not-in-data (A4), right wording (D1, D7), Hinglish (D2), FAQ vs wording (D3), approvers (B3).
- [ ] 14. Every † scenario must cite file + clause in sources. Re-run scorer after each level and commit.

## Phase 4: Deploy (start by 3 AM)

- [ ] 15. Cloud Shell: clone repo, `gcloud run deploy ... --region asia-south1 --allow-unauthenticated`, keys as env vars. Check `YOUR-URL/docs`, put URL in README.

## Phase 5: Harder retrieval (3 to ~6:30 AM)

- [ ] 16. Hybrid retrieval (BM25 + embeddings + reranker). Follow cross-references, endorsements, chains of circulars to the rule in force (F1, F5, F6, F7, D8).
- [ ] 17. Level 3 and 4: total loss, add-ons, follow-ups, garage list on a date, scans, handwritten notes, chat screenshot, call recording, protected SIU file.
- [ ] 18. Voice for D9: Whisper in, browser speech or Kokoro out. Checked in video, not scorer.
- [ ] 19. Build for the kind of question, not exact wording; judges ask new questions.
- [ ] 20. Add own questions to `eval/`, each tagged with deciding file and clause. Measure recall@1 and @5, overall and by source type, before/after one change. Redeploy.

## Phase 6: Docs and submission (~6:30 to 9 AM)

- [ ] 21. Run runner and score against live URL for final `SCORECARD.md`.
- [ ] 22. Fill `README.md` (URL, video link, run command, tools, own diagram), `PRD.md`, `DECISIONS.md` (>=3 with trade-offs), `EVALUATION.md` (points, recall numbers, one measured change), `TEAM.md` if teammate.
- [ ] 23. Screenshots of product and build moments in `screenshots/`.
- [ ] 24. 8-10 min English video, 720p+, never show a key: how built, repo tour, live demo one scenario per level, one decline, one scan/image/audio answer, D9 voice, remarks. Upload unlisted, check in private window, link in README.
- [ ] 25. Final push before 9 AM. Confirm repo public, correctly named, no `.env` or keys.

## Morning

- [ ] Keep URL running until 11 AM, be ready to present from 10 AM.
