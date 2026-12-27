"""A small library of official Acts: search it, and check quoted words against it.

Agents may only cite a section through this library. Retrieval suggests sections,
but code decides whether quoted words are really in the official text.

Add an Act from its official PDF:
    python -m app.law act.pdf --id ICA --act "Indian Contract Act, 1872" --source https://...
"""
import argparse
import json
import math
import re
from collections import Counter
from datetime import date
from pathlib import Path

FOLDER = Path(__file__).parent.parent / "law"
_STOP = set("the a an of to in on and or for by is are be if any such with shall may not that this it as from which "
            "has have been was who does than under act section party person".split())
_CITED = re.compile(r"\b(?:section|sec\.|s\.)\s*(\d+[A-Z]{0,2})\b", re.I)


def _words(text: str) -> list[str]:
    """Lowercase words with light stemming, so "deposits" finds "deposit" and "breached" finds "breach"."""
    return [re.sub(r"(ing|ed|es|s)$", "", w) if len(w) > 4 else w
            for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOP]


class Library:
    def __init__(self, acts: list[dict]):
        self.acts = acts
        self.sections = {}
        for act in acts:
            for s in act["sections"]:
                sid = f"{act['id']}-{s['number']}"
                self.sections[sid] = {**s, "id": sid, "act": act["act"], "source": act["source"],
                                      "name": f"Section {s['number']}, {act['act']}"}
        self._terms = {k: Counter(_words(s["title"]) * 3 + _words(s["text"])) for k, s in self.sections.items()}
        self._df = Counter(t for terms in self._terms.values() for t in terms)
        self._mean = sum(sum(t.values()) for t in self._terms.values()) / max(len(self._terms), 1)

    @classmethod
    def load(cls, folder: Path = FOLDER) -> "Library":
        return cls([json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))])

    def __bool__(self):
        return bool(self.sections)

    def search(self, query: str, limit=4) -> list[dict]:
        """BM25 ranking over section titles and text."""
        scores = Counter()
        for sid, terms in self._terms.items():
            size = sum(terms.values()) / self._mean
            for t in set(_words(query)):
                if t in terms:
                    idf = math.log(1 + (len(self._terms) - self._df[t] + 0.5) / (self._df[t] + 0.5))
                    scores[sid] += idf * terms[t] * 2.2 / (terms[t] + 1.2 * (0.25 + 0.75 * size))
        return [self.sections[sid] for sid, _ in scores.most_common(limit)]

    def cited_in(self, text: str) -> list[dict]:
        """Sections of a library Act that a document mentions, including numbers that do not exist."""
        found = {}
        for act in self.acts:
            name = act["act"].split(",")[0]
            if name.lower() not in " ".join(text.lower().split()):
                continue
            for number in _CITED.findall(text):
                sid = f"{act['id']}-{number.upper()}"
                found[sid] = {"id": sid, "exists": sid in self.sections, "name": f"section {number} of the {act['act']}"}
        return list(found.values())


# Turning an official PDF into sections
_START = re.compile(r"^\s*(?:\d{0,2}\[)?(\d+)([A-Z]{0,2})\.\s*(?:([^\s\d(\[][^\u2014]{2,260}?)\.?\s*\u2014|(\[[^\n]*))", re.M)
_NOTE = re.compile(r"^\s*\d{1,2}\.\s+(?:(?:Subs|Ins|Added|Rep|Omitted|Inserted)\b[. ]|(?:The words?|The original|For|See|Cf|This)\b)")


def parse_act(pages: list[str]) -> list[dict]:
    """Split an Act into sections. Drops page numbers, amendment footnotes and editorial marks."""
    kept = []
    for page in pages:
        for line in page.split("\n"):
            if _NOTE.match(line) or re.fullmatch(r"\s{40,}", line):
                break  # Footnotes run to the end of the page.
            if line.strip() and not re.fullmatch(r"\s*(?:[\d_* ]+|IndiaCode)\s*", line):
                kept.append(line.rstrip())
    text = "\n".join(kept)
    found = list(_START.finditer(text))
    begin = next((i for i, m in enumerate(found) if int(m[1]) == 1 and m[3]), 0)
    found = found[begin:]  # Skip the contents page.
    # Section numbers run in order, so a numbered list inside a section is not mistaken for a new one.
    # A footnote marker can stick to a number, so "1151." may really be section 151.
    def readings(m):
        return {int(m[1][k:]) for k in range(3) if m[1][k:]}

    starts, last = [], 0
    for i, m in enumerate(found):
        if last + 1 in readings(m):
            n = last + 1
        elif int(m[1]) == last and m[2]:
            n = last
        elif last < int(m[1]) < last + 60 and not any(last + 1 in readings(x) for x in found[i:]):
            n = int(m[1])  # A gap left by repealed sections.
        else:
            continue
        starts.append((n, m))
        last = n
    sections = []
    for (n, m), after in zip(starts, [*(x.start() for _, x in starts[1:]), len(text)]):
        if not m[3]:
            continue  # A repealed section: it only marks where the previous one ends.
        # Amendments made by a single state are left out, because they are not national law.
        body = re.split(r"\n\s*(?:\d{0,2}\[)?(?:CHAPTER\s+[IVXLC]+|STATE AMENDMENTS?)", text[m.end():after])[0].strip().split("\n")
        while len(body) > 1 and not re.search(r"[.;:)\]\u2014*\u201d]\d{0,2}\s*$", body[-1]):
            body.pop()  # A heading that belongs to the next group of sections.
        sections.append({"number": f"{n}{m[2]}", "title": _tidy(m[3]), "text": _paragraphs(_tidy(" ".join(body)))})
    return [s for s in sections if len(s["text"].split()) > 5]


def _tidy(text: str) -> str:
    text = re.sub(r"\d{0,2}\[|\]", "", text)
    text = re.sub(r"(?<=[A-Za-z.])\d{1,2}(?=[\s.,;:]|$)", "", text)  # footnote markers, as in "forbidden by law4"
    return " ".join(text.split())


def _paragraphs(text: str) -> str:
    text = re.sub(r"\s+(?=(?:Explanation|Illustrations?|Exception)\b[^a-z]{0,6})", "\n", text)
    return re.sub(r"\s+(?=\([a-z]\)\s?[A-Z])", "\n", text)


def main():
    from pypdf import PdfReader
    ap = argparse.ArgumentParser(description="Add an official Act to the law library")
    ap.add_argument("pdf")
    ap.add_argument("--id", required=True, help="2 to 4 capital letters, such as ICA")
    ap.add_argument("--act", required=True)
    ap.add_argument("--source", required=True)
    args = ap.parse_args()
    sections = parse_act([p.extract_text() or "" for p in PdfReader(args.pdf).pages])
    FOLDER.mkdir(exist_ok=True)
    out = FOLDER / f"{args.id}.json"
    out.write_text(json.dumps({"id": args.id, "act": args.act, "source": args.source,
                               "added": date.today().isoformat(), "sections": sections},
                              indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(sections)} sections saved to {out}")


LIBRARY = Library.load()

if __name__ == "__main__":
    main()
