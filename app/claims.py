"""Facts that are tables: the claims database (read-only) and the rules that are computed, never left to a model.

Rates, deductibles, caps and limits are parsed from the ingested documents, so a changed DATA_DIR changes the answers.
"""
import os
import re
import sqlite3
from datetime import date

import ingest

OPEN = ("intimated", "surveyed", "assessed", "approved", "referred")
REGIONS = {"West-3": ("Pune", "Kolhapur", "Satara"), "North-2": ("Delhi", "Gurugram", "Noida", "Ghaziabad")}


def rupees(text):
    return int(re.sub(r"\D", "", text))


def money(n):
    """Indian digit grouping: 274000 -> ₹2,74,000."""
    s = str(int(n))
    head, tail = s[:-3], s[-3:]
    head = re.sub(r"(?<=\d)(?=(\d\d)+$)", ",", head)
    return f"₹{head},{tail}" if head else f"₹{tail}"


def months_between(first, last):
    a, b = date.fromisoformat(first), date.fromisoformat(last)
    return (b.year - a.year) * 12 + b.month - a.month - (b.day < a.day)


def src(chunk):
    return f"{chunk['file']}, {chunk['locator']}"


class Claims:
    def __init__(self, data_dir, chunks, today):
        self.path = os.path.abspath(os.path.join(data_dir, "database", "lanesure_claims.db"))
        self.chunks = [c for c in chunks if ingest.searchable(c)]
        self.today = today

    def query(self, sql, *args):
        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute(sql, args)]
        finally:
            con.close()

    def claim(self, claim_no):
        rows = self.query("""SELECT c.*, p.customer_id, p.start_date, p.wording_version, p.addons, p.idv, p.engine_cc,
                             p.voluntary_deductible, p.registration_date FROM claims c JOIN policies p USING (policy_no)
                             WHERE c.claim_no = ?""", claim_no)
        return rows[0] if rows else None

    def find(self, doc_type=None, locator=None, version=None, text=None):
        return [c for c in self.chunks
                if (doc_type is None or c["doc_type"] == doc_type)
                and (locator is None or c["locator"] == locator)
                and (version is None or str(c["version"]).lstrip("v") == version)
                and (text is None or re.search(text, c["text"], re.I))]

    # ---------- policy wording ----------

    def versions(self):
        """(start date, version) of every policy wording, oldest first."""
        found = {}
        for c in self.find("policy_wording", "clause A1"):
            when = re.search(r"on\s+or\s+after\s+" + ingest.DATE, c["text"])
            found[str(c["version"])] = ingest.to_date(when.groups()) if when else "0000-00-00"
        return sorted((d, v) for v, d in found.items())

    def version_on(self, start_date):
        chosen = None
        for since, version in self.versions():
            if since <= start_date:
                chosen = version
        return chosen or self.versions()[0][1]

    def rates(self, version):
        """Schedule A and B of one wording version."""
        tables = [c for c in self.find("policy_wording", version=version) if c["locator"].startswith("Schedule")]
        dep, metal, deductible, used = {}, [], [], []
        for c in tables:
            for line in c["text"].split("\n"):
                cells = [x.strip() for x in line.split("|")]
                if len(cells) != 2:
                    continue
                name, value = cells[0].lower(), cells[1]
                pct = 0 if value.lower() == "nil" else (int(value[:-1]) if re.fullmatch(r"\d+%", value) else None)
                if c["locator"].startswith("Schedule A") and pct is not None:
                    if name.startswith(("not exceeding", "exceeding")):
                        limit = re.search(r"not exceeding (\d+) (month|year)", name)
                        months = int(limit[1]) * (12 if limit[2] == "year" else 1) if limit else 10 ** 6
                        metal.append((months, pct))
                    else:
                        for material in ("rubber", "plastic", "tyre", "battery", "fibreglass", "glass"):
                            if re.search(r"\b" + ("tyres" if material == "tyre" else
                                                  "batteries" if material == "battery" else material), name):
                                dep[material] = pct
                    used.append(c)
                if c["locator"].startswith("Schedule B") and "cc" in name:
                    deductible.append((rupees(name.split("cc")[0]), name.startswith("above"), rupees(value)))
                    used.append(c)
        return dep, sorted(metal), deductible, list({c["id"]: c for c in used}.values())

    def clause(self, version, number):
        found = self.find("policy_wording", f"clause {number}", version)
        return found[0] if found else None

    # ---------- payable amount ----------

    def nil_dep_applies(self, claim):
        """Nil Depreciation covers the first two claims of a policy year, by intimation date; rejected ones don't count."""
        if "ZD" not in claim["addons"].split(","):
            return False
        earlier = self.query("""SELECT claim_no FROM claims WHERE policy_no = ? AND status != 'rejected'
                                ORDER BY intimation_date, claim_no""", claim["policy_no"])
        order = [r["claim_no"] for r in earlier]
        return claim["claim_no"] not in order or order.index(claim["claim_no"]) < 2

    def payable(self, claim_no):
        claim = self.claim(claim_no)
        items = self.query("SELECT * FROM claim_items WHERE claim_no = ?", claim_no)
        if not claim or not items:
            return None
        version = claim["wording_version"].lstrip("v")
        dep, metal, deductible, used = self.rates(version)
        age = months_between(claim["registration_date"], claim["loss_date"])
        addons, notes = claim["addons"].split(","), []
        compulsory = next(amount for cc, above, amount in sorted(deductible, key=lambda d: d[1])
                          if (claim["engine_cc"] > cc if above else claim["engine_cc"] <= cc))
        voluntary = claim["voluntary_deductible"] or 0
        clauses = [c for n in ("C8", "C7", "C3") if (c := self.clause(version, n))]
        sources = [src(c) for c in used + clauses]
        gross = sum(i["part_cost"] + i["labour_cost"] for i in items)
        limit = self.clause(version, "C7")
        share = int(re.search(r"exceeds\s+(\d+)%", limit["text"])[1]) if limit else 75
        result = {"claim": claim, "version": version, "total_loss": gross * 100 > share * claim["idv"]}
        if result["total_loss"]:
            amount = max(0, claim["idv"] - compulsory - voluntary)
            notes.append(f"repair cost {money(gross)} exceeds {share}% of the IDV {money(claim['idv'])}, "
                         "so it is a constructive total loss")
        else:
            nil = self.nil_dep_applies(claim)
            if "ZD" in addons:
                rule = self.find("addon_wording", "clause N3" if not nil else "clause N1")
                sources += [src(c) for c in rule + (self.find("addon_wording", "clause N2") if nil else [])]
                notes.append("Nil Depreciation applies (not to tyres, tubes or batteries)" if nil else
                             "Nil Depreciation is used up: it covers only two claims a policy year")
                registered = months_between(claim["registration_date"], claim["start_date"])
                if nil and registered > 60:
                    notes.append("the record shows this add-on on a car older than the add-on wording allows")
            parts = consumables = labour = 0.0
            for i in items:
                material = i["material"]
                if claim["cause"] == "flood_engine" and i["category"] == "engine" and "EP" not in addons:
                    notes.append(f"{i['part_name']} is excluded: water damage to the engine needs Engine Protect")
                    continue
                labour += i["labour_cost"]
                if material == "consumable":
                    consumables += i["part_cost"]
                    continue
                if material == "metal":
                    rate = next(pct for months, pct in metal if age <= months)
                else:
                    rate = dep[material]
                if nil and material not in ("tyre", "battery"):
                    rate = 0
                parts += i["part_cost"] * (100 - rate) / 100
            if consumables and "CON" not in addons:
                notes.append("consumables are not paid without the Consumables add-on")
                consumables = 0
            elif consumables:
                cap_clause = self.clause(version, "C4A")
                cap = re.search(r"up\s+to\s+₹\s?([\d,]+)", cap_clause["text"]) if cap_clause else None
                if cap:
                    consumables = min(consumables, rupees(cap[1]))
                sources += [src(c) for c in [cap_clause] if c] + [src(c) for c in self.find("addon_wording", "clause K1")]
            if "EP" in addons and claim["cause"] == "flood_engine":
                sources += [src(c) for c in self.find("addon_wording", "clause P1")]
            amount = max(0, int(parts + labour + consumables - compulsory - voluntary + 0.5))
            notes.append(f"parts after depreciation {money(parts + 0.5)}, labour {money(labour)}, "
                         f"consumables {money(consumables)}")
        notes.append(f"less compulsory deductible {money(compulsory)} and voluntary deductible {money(voluntary)}")
        result.update(amount=amount, notes=notes, sources=sources + ["database: claims, claim_items, policies"])
        return result

    # ---------- approval, intimation, garages, labour ----------

    def approver(self, claim_no):
        claim = self.claim(claim_no)
        amount, total_loss, sources = claim["payable_amount"], False, []
        if amount is None:
            worked = self.payable(claim_no)
            if not worked:
                return None
            amount, total_loss = worked["amount"], worked["total_loss"]
        limits = {}
        for c in self.find("sop", text=r"approves"):
            for role, value in re.findall(r"Claims (Executive|Manager) approves[^.]*?up to\s*₹\s?([\d,]+)", c["text"]):
                limits[role] = rupees(value)
                sources = [src(c)]
        notes = [c for c in self.chunks if c["doc_type"] in ("circular", "regional_memo")
                 and c["status"] != "withdrawn" and re.search(r"Claims\s*Executive\s*approves", c["text"])]
        for c in sorted(notes, key=lambda c: c["effective_from"] or ""):
            whole = " ".join(x["text"] for x in self.chunks if x["file"] == c["file"])
            since = re.search(r"intimated\s+on\s+or\s+after\W*" + ingest.DATE, whole)
            until = re.search(r"\bbefore\s*" + ingest.DATE, whole)
            if (c["region"] and claim["loss_city"] not in REGIONS.get(c["region"], ())
                    or (c["effective_from"] or "") > self.today
                    or re.search(r"flood|rainfall|waterlogging", whole, re.I) and not claim["cause"].startswith("flood")
                    or since and claim["intimation_date"] < ingest.to_date(since.groups())
                    or until and claim["intimation_date"] >= ingest.to_date(until.groups())):
                continue
            value = re.search(r"Executive\s*approves[^.]*?up\s*to\s*(?:₹|Rs\.?)?\s*([\d,]+)", c["text"])
            if value:
                limits["Executive"] = rupees(value[1])
                sources.append(src(c))
        if total_loss:
            role = "Head of Claims"
        elif amount <= limits["Executive"]:
            role = "Claims Executive"
        elif amount <= limits["Manager"]:
            role = "Claims Manager"
        else:
            role = "Head of Claims"
        return {"role": role, "amount": amount, "limit": limits["Executive"], "total_loss": total_loss,
                "sources": sources + ["database: claims"]}

    def on_time(self, claim_no):
        claim = self.claim(claim_no)
        days = (date.fromisoformat(claim["intimation_date"]) - date.fromisoformat(claim["loss_date"])).days
        clause = self.clause(claim["wording_version"].lstrip("v"), "F1")
        base = re.search(r"within\s+(\d+)\s+(hours|days)", clause["text"])
        limit = int(base[1]) // (24 if base[2] == "hours" else 1)
        sources = [src(clause)]
        for c in self.find("circular", text=r"intimated\s*within\s*\d+\s*days"):
            whole = " ".join(x["text"] for x in self.chunks if x["file"] == c["file"])
            window = re.search(r"between\s*" + ingest.DATE + r"\s*and\s*" + ingest.DATE, whole)
            if not window or c["status"] == "withdrawn":
                continue
            first, last = ingest.to_date(window.groups()[:3]), ingest.to_date(window.groups()[3:])
            flood = re.search(r"rainfall|flood", whole, re.I)
            if (first <= claim["loss_date"] <= last and claim["loss_city"] in whole
                    and (not flood or claim["cause"].startswith("flood"))):
                limit = int(re.search(r"within\s*(\d+)\s*days", c["text"])[1])
                sources = [src(c)] + sources
        return {"yes": days <= limit, "days": days, "limit": limit, "sources": sources + ["database: claims, policies"]}

    def garage_events(self, garage_id):
        """(date, cashless?, chunk) from the weekly bulletins, with later corrections applied."""
        events = []
        for c in sorted(self.find("bulletin"), key=lambda c: c["path"]):
            ids = re.findall(r"G-\d{3}", c["text"])
            if not ids or ids[0] != garage_id:  # later IDs in an item are only "do not confuse with"
                continue
            out = re.search(r"suspended|removed|leaves|has left", c["text"], re.I)
            back = re.search(r"back in|returned|reinstated|restored|joined|added", c["text"], re.I)
            when = re.search(r"from\s+" + ingest.DATE, c["text"], re.I)
            if not (out or back) or not when:
                continue
            wrong = re.search(r"\bnot\s+" + ingest.DATE, c["text"])
            if wrong:
                events = [e for e in events if e[0] != ingest.to_date(wrong.groups())]
            events.append((ingest.to_date(when.groups()), not out, c))
        return sorted(events, key=lambda e: e[0])

    def garage_status(self, garage_id, on):
        events = self.garage_events(garage_id)
        listed = next((c for c in self.find("garage_list") if re.search(rf"\b{garage_id} \|", c["text"])), None)
        before = [e for e in events if e[0] <= on]
        if before:
            when, cashless, chunk = before[-1]
            return cashless, [src(chunk)], f"per the bulletin, effective {when}"
        later = [e for e in events if e[0] > on]
        if later:
            when, cashless, chunk = later[0]
            return not cashless, [src(chunk)], f"nothing had changed it before the bulletin change of {when}"
        if listed:
            row = [x.strip() for x in listed["text"].split("\n")[-1].split("|")]
            return row[3].lower() == "yes", [src(listed)], "per the network garage list"
        return None

    def labour_rate(self, garage_id, question):
        garage = self.query("SELECT * FROM garages WHERE garage_id = ?", garage_id)
        for c in self.find("labour_rates"):
            rows = [[x.strip() for x in line.split("|")] for line in c["text"].split("\n")]
            column = next((i for i, h in enumerate(rows[0]) if garage and h.startswith(f"Tier {garage[0]['city_tier']}")), None)
            if column is None:
                continue
            asked = set(re.findall(r"\w{4,}", question.lower().replace("painting", "paint").replace("paint", "painting")))
            best = max(rows[1:], key=lambda r: len(asked & set(re.findall(r"\w{4,}", r[0].lower()))))
            if asked & set(re.findall(r"\w{4,}", best[0].lower())):
                return {"amount": rupees(best[column]), "operation": best[0], "unit": best[1], "garage": garage[0],
                        "sources": [src(c), "database: garages"]}
        return None
