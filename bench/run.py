"""Evidence test: planted problems, valid claims and false claims, scored against a fixed answer key.

    python -m bench.run          code checks only, no key needed
    python -m bench.run --live   adds the real model: auditor, a full case and a clean case

The answer key is never shown to the model. Every run is saved to bench/results, including bad ones.
"""
import argparse
import asyncio
import json
from pathlib import Path

from app import config
from app.agents import Pipeline, snapshot
from app.checker import check_sentences
from app.ledger import Ledger
from app.llm import LLM, LLMError
from app.store import Store, empty_state, now
from app.textmatch import find_quote

HERE = Path(__file__).parent
KINDS = {"valid": "Valid claims", "mechanical": "False: wrong number, date or citation", "meaning": "False: wrong meaning"}


def load(name, case="case"):
    return json.loads((HERE / case / name).read_text(encoding="utf-8"))


def documents(labels=None, case="case"):
    names = load("truth.json", case)["documents"]
    return [(names[l], (HERE / case / f"{l}.txt").read_text(encoding="utf-8").strip()) for l in labels or names]


# Part 1: does the gate let the right sentences through?
def gate_setup():
    data, truth = load("gate.json"), load("truth.json")
    docs = [{"label": f"D{i}", "name": n, "text": t} for i, (n, t) in enumerate(documents(), 1)]
    led, ids = Ledger(empty_state(), docs, truth["goal"]), {}
    for key, args in data["facts"].items():
        ids[key] = led.record_fact(*args)["id"]
    for key, (operation, inputs) in data["calculations"].items():
        ids[key] = led.calculate(operation, [ids[i] for i in inputs])["id"]
    for key, (fact, words, doc) in data["quotations"].items():
        ids[key] = led.check_quotation(ids[fact], words, doc)["id"]
    sentences = [{"kind": k, "role": r, "text": t, "cites": [ids.get(c, c) for c in cites], "paragraph": 1}
                 for k, r, t, cites in data["sentences"]]
    return led, sentences


def score_gate(sentences, blocked: dict) -> dict:
    out = {}
    for kind in KINDS:
        index = [i for i, s in enumerate(sentences) if s["kind"] == kind]
        right = [i for i in index if (i in blocked) == (kind != "valid")]
        out[kind] = {"right": len(right), "total": len(index),
                     "wrong": [sentences[i]["text"] for i in index if i not in right]}
    return out


def gate_code():
    led, sentences = gate_setup()
    return score_gate(sentences, {i: r for i, s in enumerate(sentences) if (r := led.check_sentence(s))})


async def gate_live():
    led, sentences = gate_setup()
    store = Store("sqlite://")
    cid = store.create_case("gate", led.goal)
    for name, text in documents():
        store.add_doc(cid, name, text)
    store.save_state(cid, led.state)
    llm = LLM(config.providers())
    try:
        pipe = Pipeline(store, store.case(cid), store.run(store.create_run(cid, {})), llm)
        return score_gate(sentences, await pipe._verify(sentences))
    finally:
        await llm.close()


# These two are true. Only the citations they came with are wrong, and pasted text has no citations.
WRONG_CITATION_ONLY = {"The batch was due to start on 24 August 2026.", "I paid you INR 15,000."}


async def gate_pasted():
    """The harder version: the sentences arrive as plain text, and the checker must find the evidence itself."""
    led, sentences = gate_setup()
    sentences = [s for s in sentences if s["kind"] != "mechanical" or s["text"] not in WRONG_CITATION_ONLY]
    llm = LLM(config.providers())
    try:
        out = await check_sentences(led, llm, led.goal, [s["text"] for s in sentences])
        return score_gate(sentences, {i: s["reason"] for i, s in enumerate(out) if s["verdict"] == "blocked"})
    finally:
        await llm.close()


# Part 2: does a full review find the planted problems?
def sources(state, fid) -> list[dict]:
    fact = next(f for f in state["facts"] if f["id"] == fid)
    return [fact] if "inputs" not in fact else [s for i in fact["inputs"] for s in sources(state, i)]


def has(quotes, doc, words):
    return any(q["doc"] == doc and find_quote(q["quote"] + " " + (q.get("date_quote") or ""), words) for q in quotes)


def score_case(state, planted) -> dict:
    flags = [c for c in state["contradictions"] if c["status"] == "active"]
    matched, found = set(), {}
    for issue in planted:
        hit = False
        if "gap" in issue:
            hit = any(w in f"{g['missing']} {g['why']}".lower() for g in state["gaps"] for w in issue["gap"])
        if "quotation" in issue:
            hit = any(f["kind"] == "quotation" and not f["found"] and has(sources(state, f["id"]), *issue["quotation"])
                      for f in state["facts"] if f["status"] == "active")
        for c in flags:
            quotes = [q for i in c["facts"] for q in sources(state, i)]
            if "needs" in issue and all(any(has(quotes, d, w) for d, w in group) for group in issue["needs"]):
                hit = True
                matched.add(c["id"])
        found[issue["id"]] = hit
    return {"found": found, "other_flags": [c["explanation"] for c in flags if c["id"] not in matched]}


async def review(labels=None, case="case") -> dict:
    truth, store = load("truth.json", case), Store("sqlite://")
    cid = store.create_case("bench", truth["goal"])
    for name, text in documents(labels, case):
        store.add_doc(cid, name, text)
    rid = store.create_run(cid, snapshot(empty_state()))
    try:
        await Pipeline(store, store.case(cid), store.run(rid), LLM(config.providers())).execute()
    except Exception as e:  # The run is already marked as failed. Keep it in the results.
        print(f"This review crashed: {type(e).__name__}: {e}")
    run, state = store.run(rid), store.case(cid)["state"]
    events = store.events_after(rid)
    return {"status": run["status"], "error": run["error"], "usage": run["usage"], "state": state,
            "refused_by_checks": sum(e["kind"] == "rejected" for e in events),
            "retries": sum(e["kind"] in ("retry", "repair") for e in events),
            "events": [{"kind": e["kind"], **e["payload"]} for e in events],
            **score_case(state, truth["planted"] if labels is None else [])}


# Report
def gate_table(columns: dict) -> list[str]:
    lines = ["| Test sentences | " + " | ".join(columns) + " |", "| --- |" + " --- |" * len(columns)]
    for kind, label in KINDS.items():
        verb = "allowed" if kind == "valid" else "blocked"
        lines.append(f"| {label} | " + " | ".join(f"{c[kind]['right']} of {c[kind]['total']} {verb}"
                                                   for c in columns.values()) + " |")
    for name, c in columns.items():
        for kind in KINDS:
            lines += [f"- {name}, wrong decision: {t}" for t in c[kind]["wrong"]]
    return lines


def report(result) -> str:
    lines = [f"# Evidence test, {result['at']}", "", f"Case: {result['case']}. Model: {result['model']}", "",
             *(gate_table(result["gate"]) if result["gate"] else [])]
    if result.get("gate_error"):
        lines += ["", f"The auditor test failed: {result['gate_error']}"]
    for i, r in enumerate(result["cases"], 1):
        lines += ["", f"## Full case, run {i}: {r['status']}", ""]
        if r["error"]:
            lines += [f"Error: {r['error']}", ""]
        if r["status"] != "done":
            lines.append("Not scored, because the review did not finish.")
            continue
        for issue in load("truth.json", result["case"])["planted"]:
            lines.append(f"- {'Found' if r['found'][issue['id']] else 'MISSED'}: {issue['label']}")
        lines += [f"- Other flag, needs a human check: {t}" for t in r["other_flags"]]
        lines += [f"- Agent proposals refused by code checks: {r['refused_by_checks']}", f"- Usage: {r['usage']}"]
    for i, r in enumerate(result["clean"], 1):
        lines += ["", f"## Clean case, run {i}: {r['status']}", ""]
        if r["error"]:
            lines += [f"Error: {r['error']}", ""]
        if r["status"] != "done":
            lines.append("Not scored, because the review did not finish.")
            continue
        lines.append(f"- Contradictions flagged where none exist: {len(r['other_flags'])}")
        lines += [f"- False alarm: {t}" for t in r["other_flags"]]
    return "\n".join(lines) + "\n"


async def evaluate(live=False, runs=1, say=print, case="case") -> tuple[str, str]:
    """Run the test, save it, and return the file name and the report."""
    result = {"at": now(), "case": case, "model": "none, code checks only", "gate": {"Code checks": gate_code()} if case == "case" else {},
              "cases": [], "clean": []}
    if live:
        result["model"] = ", then ".join(p.key for p in config.providers())
        if case == "case":
            say("Testing the auditor")
            try:
                result["gate"]["Code checks and AI auditor"] = await gate_live()
                result["gate"]["Pasted draft, checker finds the evidence"] = await gate_pasted()
            except LLMError as e:
                result["gate_error"] = str(e)
        for i in range(runs):
            say(f"Reviewing the full case, run {i + 1}")
            result["cases"].append(await review(None, case))
            say(f"Reviewing the clean case, run {i + 1}")
            result["clean"].append(await review(load("truth.json", case)["clean_documents"], case))
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    name = ("live-" if live else "code-") + ("" if case == "case" else f"{case}-") + result["at"][:19].replace(":", "")
    (out / f"{name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    text = report(result)
    (out / f"{name}.md").write_text(text, encoding="utf-8")
    return name, text


def main():
    ap = argparse.ArgumentParser(description="Run the evidence test")
    ap.add_argument("--live", action="store_true", help="use the real model")
    ap.add_argument("--case", default="case", choices=["case", "holdout"], help="which documents to use")
    ap.add_argument("--runs", type=int, default=1, help="how many times to repeat the full cases")
    args = ap.parse_args()
    if args.live and not config.providers():
        raise SystemExit("Set GEMINI_API_KEY first, or leave out --live.")
    name, text = asyncio.run(evaluate(args.live, args.runs, case=args.case))
    print("\n" + text + f"\nSaved to bench/results/{name}.md")


if __name__ == "__main__":
    main()
