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
_START = re.compile(r"^\s*(?:\d{0,2}\[)?(\d+[A-Z]{0,2})\.\s+([^\n]{3,220}?)\.?\s*[\u2014\u2013-]{1,2}\s*(?=\S)", re.M)
_NOTE = re.compile(r"^\s*\d+\.\s+(?:Subs|Ins|Added|Rep|Omitted|The words?|The original|For |See |Cf|Inserted|This )", re.I)


def parse_act(pages: list[str]) -> list[dict]:
    """Split an Act into sections. Drops page numbers, amendment footnotes and editorial brackets."""
    kept = []
    for page in pages:
        for line in page.split("\n"):
            if _NOTE.match(line):
                break  # Footnotes run to the end of the page.
            if line.strip() and not re.fullmatch(r"\s*[\d_* ]+\s*", line):
                kept.append(line.rstrip())
    text = "\n".join(kept)
    starts, sections, last = list(_START.finditer(text)), {}, 0
    for i, m in enumerate(starts):
        number = int(re.match(r"\d+", m[1])[0])
        if not last <= number <= last + 40:  # A numbered list inside a section is not a new section.
            continue
        body = text[m.end():next((n.start() for n in starts[i + 1:]
                                  if number <= int(re.match(r"\d+", n[1])[0]) <= number + 40), len(text))]
        body = re.split(r"\n\s*(?:\d?\[)?CHAPTER\s+[IVXLC]+", body)[0]
        body = re.sub(r"\d{0,2}\[|\]", "", " ".join(body.split()))
        body = re.sub(r"\s+(?=(?:Explanation|Illustrations?|Exception|Proviso)\b[^a-z]{0,6})", "\n", body)
        body = re.sub(r"\s+(?=\([a-z]\)\s?[A-Z])", "\n", body)
        sections[m[1]] = {"number": m[1], "title": " ".join(re.sub(r"\d{0,2}\[|\]", "", m[2]).split()), "text": body.strip()}
        last = number
    return [s for s in sections.values() if len(s["text"].split()) > 5]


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
