"""Checks the ingestion pipeline against facts read by eye from the kit. Run: python eval/test_ingest.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))
import ingest  # noqa: E402

os.environ.pop("SIU_PDF_PASSWORD", None)
CHUNKS, REPORT = ingest.build(os.path.join(HERE, "..", "data"))


def one(file, locator):
    found = [c for c in CHUNKS if file in c["path"] and c["locator"] == locator]
    assert len(found) == 1, (file, locator, len(found))
    return found[0]


def text_of(file):
    return " ".join(c["text"] for c in CHUNKS if file in c["path"] and ingest.searchable(c))


assert "up to ₹5,000 per claim" in one("Car_v5", "clause C4A")["text"]
# the scan's hidden text layer says 1,60,000; the page itself says 1,00,000
assert "1,00,000" in text_of("2026-44") and "1,60,000" not in text_of("2026-44")
assert one("2026-33", "paragraph 1")["status"] == "withdrawn"
assert "[struck out: 98,400] 1,62,400" in text_of("field_note")
assert "11:40" in text_of("chat_screenshot")
assert "9th of December" in text_of("helpline_recording")
assert "35%" in text_of("Rate_Card_Addendum")
assert "3000" in text_of("Labour_Rate")  # a formula: 2400 x 1.25
assert "every 48 hours" in text_of("04_Claims_Desk_SOP") and not text_of("v2.4_under_review")
assert one("Claims_Manual", "section 7.3")["amended_by"][0].endswith("E-07")
assert one("Claims_Manual", "Annexure C, E-09")["status"] == "proposed"
assert not text_of("_archive") and not text_of("21_Other_Insurers")
assert "583290714426" not in str(CHUNKS)
assert "[redacted]" in one("IT_Service", "row 4")["text"]  # the password quoted in that ticket
assert REPORT["23_SIU_Case_Summaries_Nov2026.pdf"]["problems"] == ["locked"]
for broken in ("22_Garage_Audit_G-114_Nov2026.pdf", "27_Fax_Inbox/fax_2026-12-11_0937.pdf"):
    assert REPORT[broken]["problems"] == ["unreadable"], broken
assert "1381" in ingest.mask("02406 91381", "claims_executive") and "02406" not in ingest.mask("02406 91381", "customer")
print("ingestion checks passed:", len(REPORT), "files,", len(CHUNKS), "chunks")
