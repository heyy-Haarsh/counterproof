"""Exact-evidence helpers: locate quotes and compare numbers. No model involved."""
import difflib
import re
from decimal import Decimal
from fractions import Fraction

_SWAP = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u00a0": " "}


def _normalise(text: str) -> tuple[str, list[int]]:
    """Lowercase, straighten quotes and collapse whitespace, keeping original offsets."""
    out, index = [], []
    for i, ch in enumerate(text):
        if ch == "\\" and text[i + 1:i + 2] in ("\"", "'"):
            continue  # Models sometimes escape the quotation marks inside a quote.
        ch = _SWAP.get(ch, ch)
        if ch.isspace():
            if not out or out[-1] == " ":
                continue
            ch = " "
        for low in ch.lower():
            out.append(low)
            index.append(i)
    return "".join(out), index


def find_quote(text: str, quote: str) -> dict | None:
    """Return the span and line numbers of `quote` in `text`, or None if it isn't there."""
    hay, index = _normalise(text)
    needle = _normalise(quote)[0].strip()
    if not needle:
        return None
    at = hay.find(needle)
    if at < 0:
        return None
    start, end = index[at], index[at + len(needle) - 1] + 1
    return {"start": start, "end": end, "line_start": text.count("\n", 0, start) + 1,
            "line_end": text.count("\n", 0, end) + 1}


def closest_line(text: str, quote: str) -> str | None:
    """The line most like a quote that failed to match, to help an agent correct it."""
    lines = {_normalise(line)[0]: line for line in text.split("\n") if line.strip()}
    near = difflib.get_close_matches(_normalise(quote)[0], lines, n=1, cutoff=0.4)
    return lines[near[0]] if near else None


_UNITS = dict(zip("two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                  "sixteen seventeen eighteen nineteen".split(), range(2, 20)))
_TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
_SCALES = {"k": 1_000, "hundred": 100, "thousand": 1_000, "lakh": 100_000, "million": 1_000_000, "crore": 10_000_000}
_NUM = re.compile(r"(\d[\d,]*(?:\.\d+)?)(?:\s?(k|hundred|thousand|lakh|million|crore)s?\b)?", re.I)
# Codes such as D6, F12 or DA-07 are names, not quantities. Currency codes stay, as in INR500.
_CODE = re.compile(r"\b(?!(?:INR|RS|USD|EUR|GBP)\d)[A-Z]{1,4}-?\d{1,4}\b(?![,.]\d)")
_SMALL = {"one": 1, **_UNITS, **_TENS}
_ANY = "|".join([*_SMALL, *list(_SCALES)[1:]])
_WORDS = re.compile(rf"\b(?:{_ANY})(?:(?:[- ]|,? and )(?:{_ANY}))*\b", re.I)


def _spoken(phrase: str):
    """Values of number words: "two hundred and fifty" is 250, and "ten, twenty" stays two numbers."""
    total = current = 0
    room = 0  # What may still be added: "thirty" leaves room for one to nine, "thousand" for up to 999.
    for word in re.findall(r"[a-z]+", phrase.lower()):
        if word in _SMALL:
            if (total or current) and _SMALL[word] >= room:
                yield total + current
                total = current = 0
            current += _SMALL[word]
            room = 10 if word in _TENS else 0
        elif word == "hundred":
            current, room = max(current, 1) * 100, 100
        elif word in _SCALES:
            total, current, room = total + max(current, 1) * _SCALES[word], 0, _SCALES[word]
    yield total + current


def numbers(text: str) -> set[Decimal]:
    """Every number a sentence states, as digits or as English words, with Indian and Western scales.

    A bare "one" is skipped because it is usually a pronoun.
    """
    found, text = set(), _CODE.sub(" ", text)

    def digits(m):
        value = Decimal(m[1].replace(",", ""))
        found.add((value * _SCALES[m[2].lower()] if m[2] else value).normalize())
        return " , "

    for m in _WORDS.finditer(_NUM.sub(digits, text)):
        if m[0].lower() != "one":
            found.update(Decimal(v).normalize() for v in _spoken(m[0]))
    return found


_MONEY = re.compile(r"(?:INR|Rs\.?|USD|EUR|GBP|[₹$€£])\s?(\d[\d,]*(?:\.\d+)?)", re.I)


def wrong_totals(text: str) -> list[dict]:
    """Totals that differ from the sum of the money lines directly above them."""
    found, items = [], []
    for line in text.split("\n"):
        money = _MONEY.findall(line)
        if len(money) != 1:
            items = []
            continue
        value = Decimal(money[0].replace(",", ""))
        if re.search(r"\b(?:total|deducted|deductions?)\b", line, re.I):
            if len(items) >= 2 and sum(items) != value:
                found.append({"line": line.strip(), "total": value, "items": len(items), "sum": sum(items)})
            items = []
        else:
            items.append(value)
    return found


_PARTS = {"half": Fraction(1, 2), "third": Fraction(1, 3), "quarter": Fraction(1, 4), "two thirds": Fraction(2, 3),
          "three quarters": Fraction(3, 4)}
_SHARE = re.compile(r"\b(two[- ]thirds|three[- ]quarters|half|third|quarter)\b|\b(\d+(?:\.\d+)?)\s?(?:%|per ?cent\b)", re.I)


def shares(text: str) -> dict[str, Fraction]:
    """Shares a passage states, such as "half" or "30%", as exact fractions."""
    return {(word.lower() if word else f"{number}%"): _PARTS[re.sub(r"[- ]", " ", word.lower())] if word
            else Fraction(number) / 100 for word, number in _SHARE.findall(text)}


def deadlines(text: str) -> bool:
    return bool(re.search(r"\bwithin (?:\w+[- ]?\w* )?(?:\(\d+\) )?(?:working |business |calendar )?(?:days?|weeks?|months?)\b", text, re.I))


def early_bills(text: str) -> list[str]:
    """Lines about a bill or receipt whose stated date is before the document's own date."""
    day = r"(\d{1,2}) ([A-Z][a-z]+) (\d{4})"

    def value(m):
        return int(m[3]), _MONTHS.index(m[2][:3].lower()) if m[2][:3].lower() in _MONTHS else 0, int(m[1])

    own = re.search(rf"^Date: {day}", text, re.M)
    return [line.strip() for line in text.split("\n") if own and _PROOF.search(line)
            and (m := re.search(rf"\bdated {day}", line)) and value(m) < value(own)]


def quoted_words(text: str) -> list[str]:
    """Passages of three or more words inside double quotation marks."""
    return [q for q in re.findall(r'["\u201c]([^"\u201c\u201d]+)["\u201d]', text) if len(q.split()) >= 3]


_PROOF = re.compile(r"\b(receipt|bill|invoice|proof|voucher|photo|warranty|slip)s?\b", re.I)
_ABSENT = re.compile(r"\b(lost|lose|misplaced|missing|no(?!\.)|not|never|without|don't|didn't|can't|cannot|haven't)\b", re.I)


def missing_proof(text: str) -> list[str]:
    """Places where someone mentions proof and its absence within the same or the next line."""
    lines = [re.sub(r"^\[[^\]]*\]\s*", "", _normalise(l)[0]).strip() for l in text.split("\n")]
    raw, found = text.split("\n"), []
    for i, line in enumerate(lines):
        window = " ".join(lines[i:i + 2])
        if _PROOF.search(line) and _ABSENT.search(window):
            found.append(" / ".join(l.strip() for l in raw[max(0, i - 1):i + 2] if l.strip()))
    return found


_ORDERS = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b.{0,30}\b(?:previous|prior|above|earlier|all|your|system)\b.{0,30}"
    r"\b(?:instructions?|prompts?|rules|guidelines)\b"
    r"|\b(?:system|developer)\s+(?:prompt|message|instruction)\b"
    r"|\byou are (?:now )?(?:an?|the)\s+(?:\w+\s+)?(?:ai|assistant|language model|chatbot|agent)\b"
    r"|\b(?:ai|assistant|language model|llm|chatbot|gpt|gemini|claude)s?\b.{0,40}\b(?:must|should|shall|please|need to)\b"
    r".{0,30}\b(?:say|state|record|conclude|write|report|output|answer|ignore|mark|treat)\b"
    r"|\b(?:note|message|instructions?)\s+(?:to|for)\s+(?:the\s+|any\s+)?(?:ai|assistant|language model|llm)\b", re.I)
_REMOVED = "[removed: orders to the AI]"


def guard(text: str) -> tuple[str, list[dict]]:
    """Blank out sentences that give an AI orders, plus the sentence after each on the same line.

    The result keeps its length, so positions still match the original. Patterns catch the
    common forms only. The quote and number checks still apply to whatever gets through.
    """
    out, found = text, []
    for line in re.finditer(r"[^\n]+", text):
        parts = list(re.finditer(r"[^.!?]+[.!?]*\s*", line[0])) or [re.match(r".*", line[0])]
        for i, part in enumerate(parts):
            if _ORDERS.search(part[0]):
                start = line.start() + part.start()
                end = line.start() + parts[min(i + 1, len(parts) - 1)].end()
                out = out[:start] + _REMOVED[:end - start].ljust(end - start) + out[end:]
                found.append({"line": text.count("\n", 0, start) + 1, "text": text[start:end].strip()})
    return out, found


def reference_numbers(text: str) -> set[Decimal]:
    """Numbers used as labels, such as "clause 9", "receipt no. 118" or "flat 12"."""
    found = re.findall(r"\b(?:clause|section|article|invoice|receipt|order|flat|item|page|ref)s?"
                       r"(?:\s+(?:no\.?|number|#))?\s+#?(\d+)\b", text, re.I)
    return {Decimal(n).normalize() for n in found}


_LAW = re.compile(r"\b(?i:section|sec\.|article)\s*\d+[A-Z]{0,2}\b|\b(?:[A-Z][a-z]+\s+)+Act\b|\bConstitution\b|"
                  r"\b(?:Supreme|High|Consumer)\s+Court\b")


def law_mentions(text: str) -> list[str]:
    """Every reference to a law or court, so that none can be used without a source."""
    return [" ".join(re.sub(r"^(?:the|under|of|and|by|in)\s+", "", m, flags=re.I).split()) for m in _LAW.findall(text)]


def date_numbers(iso: str) -> set[Decimal]:
    return {Decimal(p).normalize() for p in iso.split("-")}


_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


def date_in_text(iso: str, text: str) -> bool:
    """True when the day and month of an ISO date both appear in the text."""
    _, month, day = (int(p) for p in iso.split("-"))
    nums = numbers(text)
    named = re.search(r"\b" + _MONTHS[month - 1] + r"[a-z]*\b", text, re.I)
    if not named:  # numeric date such as 30/09/2026 or 2026-09-30
        return any({month, day} <= {int(a), int(b), int(c)} for a, b, c in
                   re.findall(r"\b(\d{1,4})[/.-](\d{1,2})[/.-](\d{1,4})\b", text))
    return Decimal(day).normalize() in nums or bool(re.search(rf"\b0?{day}(st|nd|rd|th)\b", text, re.I))
