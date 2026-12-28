"""Review the sample cases end to end on the real model, and save what happened without edits.

    python -m bench.samples            # all three cases
    python -m bench.samples mou        # one case

Each case is reviewed, the other side's reply is added, the case is reviewed again and its
example draft is checked. A finished case is saved to demo/ as a recording, and a readable
report goes to bench/results/. Failed cases are reported too.
"""
import json
import sys
import time

from fastapi.testclient import TestClient

from app import main
from app.store import now

from .dev import app
from .run import HERE

RESULTS = HERE / "results"


def review(web, cid) -> dict:
    reply = web.post(f"/api/cases/{cid}/runs")
    if reply.status_code != 201:
        raise RuntimeError(reply.json()["detail"])
    seen = 0
    while True:
        for e in web.get(f"/api/runs/{reply.json()['id']}/events", params={"after": seen}).json()["events"]:
            seen = e["seq"]
            print(f"    {e['kind']}: {e.get('text') or ''}"[:130], flush=True)
        run = main.store.case_runs(cid)[-1]
        if run["status"] != "running":
            return run
        time.sleep(2)


def report(key, case, runs, check, error) -> str:
    state, out = case["state"], [f"## {main.SAMPLES[key]['title']}", ""]
    if error:
        out += [f"**Did not finish:** {error}", ""]
    for i, r in enumerate(runs, 1):
        out.append(f"Review {i}: {r['status']}. {json.dumps(r['usage'])} {r.get('error') or ''}")
    out += ["", "### Facts"] + [f"- {f['id']} [{f['kind']}, {f['status']}] {f['statement']} "
                                f"({f.get('doc') or ''}: {f.get('quote') or ''})" for f in state["facts"]]
    out += ["", "### Contradictions"] + [f"- {c['facts']}: {c['explanation']}" for c in state["contradictions"]]
    out += ["", "### Missing proof"] + [f"- {json.dumps(g, ensure_ascii=False)}" for g in state["gaps"]]
    out += ["", "### The other side"] + [f"- {json.dumps(c, ensure_ascii=False)}" for c in state["challenges"]]
    out += ["", "### Hidden orders to the AI"] + [f"- {json.dumps(w, ensure_ascii=False)}" for w in case["warnings"]]
    letter = state["letter"]
    if letter:
        out += ["", "### Letter", f"Subject: {letter['subject']}", ""]
        out += [f"- {s['text']} {s['cites']}" for s in letter["sentences"]]
        out += ["", "Blocked:"] + [f"- {json.dumps(b, ensure_ascii=False)}" for b in letter.get("blocked", [])]
    if check:
        out += ["", "### Example draft, checked"]
        out += [f"- {s['verdict']}: {s['text']} {s['cites']} {s['reason'] or ''}" for s in check["sentences"]]
    return "\n".join(out)


def run(keys) -> str:
    parts = []
    with TestClient(app) as web:
        if not main.config.providers():
            sys.exit("Set GEMINI_API_KEY first.")
        for key in keys:
            print(f"\n{main.SAMPLES[key]['title']}", flush=True)
            cid, check, error = web.post("/api/cases/sample", params={"key": key}).json()["id"], None, None
            try:
                for step in ("evidence", "reply"):
                    if step == "reply":
                        web.post(f"/api/cases/{cid}/sample-reply").raise_for_status()
                    done = review(web, cid)
                    if done["status"] != "done":
                        raise RuntimeError(done.get("error") or done["status"])
                web.post(f"/dev/record/{cid}").raise_for_status()
                got = web.post(f"/api/cases/{cid}/check", json={"text": main.SAMPLES[key]["draft"]})
                if got.status_code != 200:
                    raise RuntimeError(f"Draft check: {got.json()['detail']}")
                check = got.json()
            except Exception as e:
                error = str(e)
                print("    Stopped:", error)
            case = web.get(f"/api/cases/{cid}").json()
            parts.append(report(key, case, main.store.case_runs(cid), check, error))
    stamp = now()[:19].replace(":", "")
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"samples-{stamp}.md"
    path.write_text(f"# Sample cases on the real model, {now()[:16]} UTC\n\n" + "\n\n".join(parts) + "\n", encoding="utf-8")
    return str(path)


if __name__ == "__main__":
    chosen = sys.argv[1:] or list(main.SAMPLES)
    if set(chosen) - set(main.SAMPLES):
        sys.exit(f"Choose from: {', '.join(main.SAMPLES)}")
    print("\nSaved", run(chosen))
