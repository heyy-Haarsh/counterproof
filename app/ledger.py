"""The case ledger: the agents' shared, persistent memory.

Every write goes through a method that checks it. A model can propose a fact,
but only a fact whose quote exists in the documents is stored. Arithmetic is
done here in code, never by the model.
"""
import re
from copy import deepcopy
from datetime import date
from decimal import Decimal

from .law import LIBRARY, Library
from .textmatch import (closest_line, date_in_text, date_numbers, deadlines, early_bills, find_quote, guard, law_mentions, missing_proof,
                        numbers, quoted_words, reference_numbers, shares, wrong_totals)


class Rejected(Exception):
    """The proposal was invalid. The message goes back to the agent so it can fix it."""


def _plain(value: Decimal) -> str:
    return f"{value:,.2f}".removesuffix(".00")


SAMPLE_LABEL = "FICTIONAL SAMPLE DOCUMENT"  # Our own label on the samples. It is not evidence.


class Ledger:
    def __init__(self, state: dict, docs: list[dict], goal: str = "", today: date | None = None,
                 law: Library | None = None):
        self.state, self.goal = state, goal
        self.docs, self.warnings = {}, []
        for d in docs:  # Agents never see sentences that try to give them orders.
            text, orders = guard(d["text"].replace(SAMPLE_LABEL, " " * len(SAMPLE_LABEL)))
            self.docs[d["label"]] = {**d, "text": text}
            self.warnings += [{"doc": d["label"], **o} for o in orders]
        self.today = today or date.today()
        self.law = LIBRARY if law is None else law

    # lookups
    def active(self) -> list[dict]:
        return [f for f in self.state["facts"] if f["status"] == "active"]

    def get(self, fid: str) -> dict:
        fact = next((f for f in self.state["facts"] if f["id"] == fid), None)
        if not fact:
            raise Rejected(f"There is no fact {fid}.")
        if fact["status"] != "active":
            raise Rejected(f"{fid} was retired: {fact.get('retired_because', '')}")
        return fact

    def doc(self, label: str) -> dict:
        if label not in self.docs:
            raise Rejected(f"There is no document {label}. Available: {', '.join(self.docs)}.")
        return self.docs[label]

    def unread(self) -> list[str]:
        return [d for d in self.docs if d not in self.state["read_docs"]]

    def uncovered_lines(self) -> list[str]:
        """Lines that no recorded fact quotes, so skipped evidence is visible instead of silent."""
        covered = {(f["doc"], n) for f in self.active() if f["kind"] == "quote" for span in (f["span"], f["date_span"])
                   if span for n in range(span["line_start"], span["line_end"] + 1)}
        return [f"{label} line {n}: {line.strip()}" for label, d in self.docs.items()
                for n, line in enumerate(d["text"].split("\n"), 1)
                if (label, n) not in covered and len(line.split()) >= 4]

    def _who_has(self, wanted: set[Decimal]) -> str:
        holders = [f["id"] for f in self.active() if wanted & self.numbers_for([f["id"]])]
        if holders:
            return f"Those numbers are in {', '.join(holders[:6])}. Add the right ones to facts and call this again."
        return "No fact has them yet. Record one first, then call this again."

    def leads(self) -> list[str]:
        """Things code can spot that still need judgement. A lead disappears once an agent has dealt with it."""
        flagged = [self.get(i) for c in self.state["contradictions"] if c["status"] == "active" for i in c["facts"]]
        checked = {i for f in self.active() if f["kind"] == "quotation" for i in f["inputs"]}
        out = []
        for label, d in self.docs.items():
            for t in wrong_totals(d["text"]):
                if not any(f["kind"] == "quote" and f["doc"] == label and find_quote(f["quote"], t["line"].split(":")[-1])
                           for f in flagged):
                    out.append(f"{label}: \"{t['line']}\" does not match the {t['items']} lines above it, which add up to "
                               f"{_plain(t['sum'])}. Record the total and each line if they are not in the ledger, use "
                               "calculate with sum, then flag_contradiction citing the C fact and the total.")
            for words in quoted_words(d["text"]):
                if not any(find_quote(self.get(i)["quote"], words) for i in checked):
                    out.append(f"{label} quotes the words \"{words}\". If they are said to come from another document in "
                               "the case, test them with check_quotation.")
            for cited in self.law.cited_in(d["text"]):
                done = any(f.get("doc") == cited["id"] or f.get("checked_doc") == cited["id"] for f in self.active())
                if not cited["exists"]:
                    out.append(f"{label} cites {cited['name']}, but the library's copy of that Act has no such section.")
                elif not done:
                    out.append(f"{label} cites {cited['name']} (library ID {cited['id']}). If it quotes words from it, test "
                               f"them with check_quotation and doc {cited['id']}. Otherwise read it with search_law and use "
                               "record_law for what it really says.")
            if not self.state["gaps"]:
                out += [f"{label} may mention missing proof: \"{p}\". If it matters to the case, use flag_gap."
                        for p in missing_proof(d["text"])]
            for line in early_bills(d["text"]):
                if not any(f["kind"] == "quote" and f["doc"] == label and find_quote(line, f["quote"]) for f in flagged):
                    out.append(f"{label}: \"{line}\" Compare that date with when the damage, work or purchase could have "
                               "happened. If the order is impossible, use flag_contradiction citing both facts.")
        quotes = [f for f in self.active() if f["kind"] == "quote"]
        done = {f["operation"] for f in self.active() if f["kind"] == "calculation"}
        parts = [f["id"] for f in quotes if shares(f["quote"])]
        if parts and "share" not in done:
            out.append(f"{', '.join(parts[:4])} state a share of an amount. If the user's money depends on it, use calculate "
                       "with share: first the amount, then the fact that states the share. Then use difference to take "
                       "off what was already paid.")
        limits = [f["id"] for f in quotes if deadlines(f["quote"])]
        if limits and not done & {"days_between", "days_since"}:
            out.append(f"{', '.join(limits[:4])} set a deadline. If two dated facts show whether it was met, use calculate "
                       "with days_between on them.")
        return out

    def cross_check(self) -> dict:
        """Everything an investigator should compare before finishing, assembled in code."""
        quotes = [f for f in self.active() if f["kind"] == "quote"]
        return {"leads": self.leads(), "lines_no_fact_uses": self.uncovered_lines()[:40],
                "dates": [f"{f['date']} {f['id']}: {f['statement']}" for f in sorted(
                    (f for f in quotes if f["date"]), key=lambda f: f["date"])],
                "amounts": [f"{_plain(Decimal(f['amount']))} {f['id']}: {f['statement']}" for f in quotes if f["amount"]],
                "calculations_done": [f["statement"] for f in self.active() if f["kind"] == "calculation"],
                "contradictions_flagged": [c["facts"] for c in self.state["contradictions"] if c["status"] == "active"],
                "open_gaps": [g["missing"] for g in self.state["gaps"] if g["status"] == "open"]}

    def payments_to_compare(self) -> list[str]:
        """Payments of different amounts in different documents. Many are fine, so an agent judges them."""
        paid = [f for f in self.active() if f["kind"] == "quote" and f["amount"]
                and re.search(r"\b(?:paid|pays?|payments?|transfer\w*|receiv\w*|refund\w*|sent)\b", f["statement"], re.I)]
        known = [set(c["facts"]) for c in self.state["contradictions"] if c["status"] == "active"]
        return [f"{a['id']} and {b['id']}" for i, a in enumerate(paid) for b in paid[i + 1:]
                if a["doc"] != b["doc"] and a["amount"] != b["amount"]
                and not any({a["id"], b["id"]} <= k for k in known)][:12]

    def disputed_ids(self) -> set[str]:
        return {i for c in self.state["contradictions"] if c["status"] == "active" for i in c["facts"]}

    def _next(self, key: str, prefix: str) -> str:
        used = [int(x["id"][1:]) for x in self.state[key] if x["id"].startswith(prefix)]
        return f"{prefix}{max(used, default=0) + 1}"

    # writes
    def record_fact(self, statement, doc, quote, date=None, date_quote=None, amount=None, currency=None):
        source = self.doc(doc)
        date = _iso(date).isoformat() if date else None
        if len(quote.strip()) < 6:
            raise Rejected("The quote is too short to identify. Quote at least a short phrase.")
        span = find_quote(source["text"], quote)
        if not span:
            near = closest_line(source["text"], quote)
            raise Rejected(f"That quote is not in {doc}. Copy one continuous passage exactly."
                           + (f" The closest line is: {near}" if near else ""))
        for f in self.active():
            if f["kind"] == "quote" and f["doc"] == doc and f["span"] == span and (
                    f["statement"] == statement or (f["date"], f["amount"]) == (
                        date, None if amount is None else str(Decimal(str(amount)).normalize()))):
                return f  # One passage, one fact, however often it is reworded.
        evidence, date_span = quote, None
        if date_quote:
            date_span = find_quote(source["text"], date_quote)
            if not date_span:
                raise Rejected(f"date_quote is not in {doc}. Copy it exactly.")
            evidence += " \n " + date_quote
        allowed = numbers(evidence)
        if date:
            if not date_in_text(date, evidence):
                raise Rejected(f"{date} is not shown in the quote. Pass date_quote with the words that give the date.")
            if Decimal(date[:4]) not in allowed and date[:4] not in source["text"]:
                raise Rejected(f"The year {date[:4]} does not appear in {doc}.")
            allowed |= date_numbers(date)
        if amount is not None:
            amount = Decimal(str(amount)).normalize()
            if amount not in allowed:
                raise Rejected(f"The amount {_plain(amount)} is not in the quote.")
        # "Clause 7" or "invoice 0731" is a label, so it may come from anywhere in the same document.
        labels = reference_numbers(statement) & numbers(source["text"])
        extra = numbers(statement) - allowed - labels
        if extra:
            raise Rejected(f"The statement uses numbers the quote does not contain: "
                           f"{', '.join(_plain(n) for n in sorted(extra))}. "
                           "Leave them out, or quote the line that has them. Then record the fact again.")
        fact = {"id": self._next("facts", "F"), "kind": "quote", "status": "active", "statement": statement,
                "doc": doc, "quote": source["text"][span["start"]:span["end"]], "span": span, "date": date,
                "date_quote": date_quote, "date_span": date_span, "amount": str(amount) if amount is not None else None,
                "currency": currency}
        self.state["facts"].append(fact)
        return fact

    def section(self, sid: str) -> dict:
        if sid not in self.law.sections:
            raise Rejected(f"The law library has no section {sid}. Use search_law to get valid IDs.")
        return self.law.sections[sid]

    def record_law(self, statement, section, quote):
        """Store what an official section says. Like any fact, its quote must exist."""
        source = self.section(section)
        if len(quote.split()) < 4:
            raise Rejected("Quote at least four words of the section.")
        span = find_quote(source["text"], quote)
        if not span:
            raise Rejected(f"That quote is not in the official text of {section}. Copy one continuous passage exactly.")
        full = f"section {source['number']} of the {source['act']}"
        extra = numbers(statement) - numbers(quote) - numbers(full)
        if extra:
            raise Rejected(f"The statement uses numbers that the section does not contain: "
                           f"{', '.join(_plain(n) for n in sorted(extra))}.")
        if full.lower() not in statement.lower():
            statement = f"S{full[1:]}: {statement}"
        for f in self.active():
            if f["kind"] == "law" and f["doc"] == section and f["span"] == span:
                return f
        fact = {"id": self._next("facts", "L"), "kind": "law", "status": "active", "statement": statement,
                "doc": section, "quote": source["text"][span["start"]:span["end"]], "span": span, "date": None,
                "date_quote": None, "date_span": None, "amount": None, "currency": None}
        self.state["facts"].append(fact)
        return fact

    def calculate(self, operation, facts):
        items = [self.get(i) for i in facts]
        if operation in ("days_between", "days_since"):
            need = 2 if operation == "days_between" else 1
            if len(items) != need:
                raise Rejected(f"{operation} needs exactly {need} dated fact(s).")
            if any(not f.get("date") for f in items):
                raise Rejected("Every input needs a date.")
            days = [_iso(f["date"]) for f in items]
            end = days[1] if need == 2 else self.today
            result = (end - days[0]).days
            text = f"{abs(result)} days from {days[0].isoformat()} to {end.isoformat()}"
            if result < 0:
                text = f"{end.isoformat()} is {abs(result)} days before {days[0].isoformat()}"
            value, currency = Decimal(abs(result)), None
        elif operation == "share":
            if len(items) != 2 or items[0].get("amount") is None:
                raise Rejected("share needs two facts: first one with an amount, then the one that states the share.")
            stated = shares(items[1].get("quote") or "")
            if len(stated) != 1:
                raise Rejected(f"The quote of {facts[1]} does not state exactly one share, such as half or 30%.")
            (word, part), = stated.items()
            whole, currency = Decimal(items[0]["amount"]), items[0].get("currency")
            value = (whole * part.numerator / part.denominator).quantize(Decimal("0.01")).normalize()
            text = f"{word[0].upper() + word[1:]} of {_plain(whole)} = {_plain(value)}" + (f" {currency}" if currency else "")
        else:
            if len(items) < 2:
                raise Rejected(f"{operation} needs at least two facts with amounts.")
            if len({f["id"] for f in items}) != len(items):
                raise Rejected("The same fact is listed twice.")
            if any(f.get("amount") is None for f in items):
                raise Rejected("Every input needs an amount.")
            currencies = {f.get("currency") for f in items if f.get("currency")}
            if len(currencies) > 1:
                raise Rejected("The amounts use different currencies.")
            currency = next(iter(currencies), None)
            amounts = [Decimal(f["amount"]) for f in items]
            value = sum(amounts) if operation == "sum" else amounts[0] - sum(amounts[1:])
            sign = " + " if operation == "sum" else " - "
            text = f"{sign.join(_plain(a) for a in amounts)} = {_plain(value)}" + (f" {currency}" if currency else "")
        for f in self.active():
            if f["kind"] == "calculation" and f["statement"] == text and f["inputs"] == facts:
                return f
        fact = {"id": self._next("facts", "C"), "kind": "calculation", "status": "active", "statement": text,
                "operation": operation, "inputs": facts, "date": None, "currency": currency,
                "amount": str(value) if operation in ("sum", "difference", "share") else None, "value": str(value)}
        self.state["facts"].append(fact)
        return fact

    def check_quotation(self, fact, words, doc):
        """Test whether words that one document attributes to another really appear there."""
        source = self.get(fact)
        official = doc in self.law.sections
        target = self.section(doc) if official else self.doc(doc)
        if source["kind"] != "quote":
            raise Rejected("Give the ID of a recorded fact whose quote contains the quoted words.")
        if source["doc"] == doc:
            others = ", ".join(f"{k} ({d['name']})" for k, d in self.docs.items() if k != doc)
            raise Rejected(f"{doc} is where the words are quoted. Set doc to the original document they are said to come "
                           f"from. Choose from: {others}.")
        if len(words.split()) < 3:
            raise Rejected("Give at least three quoted words.")
        if not find_quote(source["quote"], words):
            raise Rejected(f"Those words are not in the quote of {fact}. First use record_fact on the document that quotes "
                           "them, with the whole quoting line as the quote. Then pass that new fact ID here.")
        words = words.strip().strip("\"'\u201c\u201d\u2018\u2019.")
        span = find_quote(target["text"], words)
        origin = self.docs[source["doc"]]["name"]
        text = (f"{origin} quotes the words \"{words}\". They "
                + (f"appear in {target['name']}." if span else
                   f"do not appear in the official text of {target['name']}." if official else
                   f"do not appear in the copy of {target['name']} in this case."))
        for f in self.active():
            if f["kind"] == "quotation" and f["statement"] == text:
                return f
        item = {"id": self._next("facts", "Q"), "kind": "quotation", "status": "active", "statement": text,
                "inputs": [fact], "checked_doc": doc, "found": bool(span), "date": None, "amount": None,
                "currency": None}
        self.state["facts"].append(item)
        return item

    def check_contradiction(self, facts, explanation):
        if len(set(facts)) < 2:
            raise Rejected("A contradiction needs at least two different facts.")
        stray = {n for n in numbers(explanation) - self.numbers_for(facts) if n >= 100 and not 1900 <= n <= 2100}
        if stray:
            raise Rejected(f"The explanation mentions {', '.join(_plain(n) for n in sorted(stray))}, which the cited facts "
                           f"do not contain. {self._who_has(stray)}")

    def flag_contradiction(self, facts, explanation):
        self.check_contradiction(facts, explanation)
        for c in self.state["contradictions"]:
            if c["status"] == "active" and set(c["facts"]) == set(facts):
                return c
        item = {"id": self._next("contradictions", "X"), "facts": facts, "explanation": explanation, "status": "active"}
        self.state["contradictions"].append(item)
        return item

    def flag_gap(self, missing, why_it_matters):
        item = {"id": self._next("gaps", "G"), "missing": missing, "why": why_it_matters, "status": "open"}
        self.state["gaps"].append(item)
        return item

    def close_gap(self, gap, facts):
        item = next((g for g in self.state["gaps"] if g["id"] == gap), None)
        if not item:
            raise Rejected(f"There is no gap {gap}.")
        if not facts:
            raise Rejected("Name the fact that fills this gap.")
        for i in facts:
            self.get(i)
        item.update(status="closed", closed_by=facts)
        return item

    def retire_fact(self, fact, reason):
        """Retire a fact and everything computed from it, so stale values cannot reach the letter."""
        item = self.get(fact)
        item.update(status="retired", retired_because=reason)
        gone = [fact]
        for f in self.active():
            if fact in f.get("inputs", []):
                gone += self.retire_fact(f["id"], f"It used {fact}, which was retired.")["retired"]
        for c in self.state["contradictions"]:
            if set(c["facts"]) & set(gone):
                c["status"] = "retired"
        return {"retired": gone}

    # letter checks
    def numbers_for(self, ids: list[str]) -> set[Decimal]:
        """All numbers a set of cited facts can support, following calculations to their inputs."""
        allowed = set()
        for i in ids:
            f = self.get(i)
            allowed |= numbers(f["statement"])
            if f["kind"] == "calculation":
                allowed.add(Decimal(f["value"]).normalize())
                allowed |= self.numbers_for(f["inputs"])
                allowed.add(Decimal(len(f["inputs"])).normalize())  # "the three items add up to"
                if f["operation"] == "days_since":
                    allowed |= date_numbers(self.today.isoformat())
            elif f["kind"] == "quotation":
                allowed |= self.numbers_for(f["inputs"])
            else:
                allowed |= numbers(f["quote"]) | numbers(f.get("date_quote") or "")
                if f["date"]:
                    allowed |= date_numbers(f["date"])
        return allowed

    def check_sentence(self, sentence: dict) -> str | None:
        """Return why a letter sentence is not allowed, or None when it passes."""
        cites = sentence["cites"]
        try:
            allowed = self.numbers_for(cites)
        except Rejected as e:
            return f"Bad citation. {e}"
        if sentence["role"] == "claim" and not cites:
            return "It states a fact without citing evidence."
        if sentence["role"] == "request":
            allowed |= numbers(self.goal)
            for deadline in re.findall(r"\bwithin (?:the next )?([\w-]+ (?:working |business )?(?:days?|weeks?))\b", sentence["text"], re.I):
                allowed |= numbers(deadline)  # The writer sets this deadline. It says nothing about the past.
        extra = numbers(sentence["text"]) - allowed
        text = " ".join(f"{self.get(i)['statement']} {self.get(i).get('quote', '')}" for i in cites).lower()
        unsourced = [m for m in law_mentions(sentence["text"]) if m.lower() not in " ".join(text.split())]
        if unsourced:
            return f"It mentions {', '.join(unsourced)}, which its citations do not contain."
        if extra:
            return ("It uses numbers that its citations do not contain: "
                    + ", ".join(_plain(n) if n >= 10_000 or not 1900 <= n <= 2100 else str(int(n)) for n in sorted(extra)) + ".")
        return None

    def without(self, doc: str, sentences: list[dict]) -> dict:
        """Take one document away and see which letter sentences still stand. Code only, so it costs nothing.

        Facts quoted from the document go, with everything calculated from them. A sentence falls when all its
        citations are gone, or when those left no longer contain its numbers. It is weaker when some are left.
        """
        rest = Ledger({**self.state, **deepcopy({k: self.state[k] for k in ("facts", "contradictions")})},
                      [d for d in self.docs.values() if d["label"] != doc], self.goal, self.today, self.law)
        for f in self.active():
            if doc in (f.get("doc"), f.get("checked_doc")) and rest._alive(f["id"]):
                rest.retire_fact(f["id"], f"{doc} was taken away.")
        falls, weaker = [], []
        for i, s in enumerate(sentences):
            left = [c for c in s["cites"] if rest._alive(c)]
            if len(left) < sum(self._alive(c) for c in s["cites"]):
                (weaker if left and not rest.check_sentence({**s, "cites": left}) else falls).append(i)
        return {"falls": falls, "weaker": weaker}

    def _alive(self, fid: str) -> bool:
        return any(f["id"] == fid for f in self.active())

    def basis(self, ids: list[str]) -> str:
        """What a letter sentence rests on, for the label shown to the user."""
        kinds = {self.get(i)["kind"] for i in ids}
        if not kinds:
            return "none"
        if "law" in kinds:
            return "law"
        return "code" if kinds & {"calculation", "quotation"} else "quote"

    def summary(self) -> dict:
        """The compact view of memory that agents see."""
        keys = ("id", "statement", "doc", "quote", "date", "amount", "currency", "inputs")
        return {"facts": [{k: f[k] for k in keys if f.get(k) is not None} for f in self.active()],
                "contradictions": [{k: c[k] for k in ("id", "facts", "explanation")}
                                   for c in self.state["contradictions"] if c["status"] == "active"],
                "open_gaps": [{k: g[k] for k in ("id", "missing", "why")}
                              for g in self.state["gaps"] if g["status"] == "open"]}


def _iso(value: str) -> date:
    try:
        return date.fromisoformat(value.strip()[:10])  # Models sometimes append stray characters.
    except ValueError:
        raise Rejected(f"{value!r} is not a valid YYYY-MM-DD date.")
