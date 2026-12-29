"""HTTP API and static page."""
import asyncio
import io
import json
import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, BeforeValidator, Field
from pypdf import PdfReader
from starlette.routing import Route

from . import config, mcp_server
from .agents import Pipeline, snapshot
from .checker import MAX_CHARS, MAX_SENTENCES, check_sentences, split_sentences
from .law import LIBRARY
from .ledger import Ledger
from .llm import LLM, LLMError
from .store import Store
from .trace import trace

ROOT = Path(__file__).parent
SAMPLE, DEMO = ROOT.parent / "sample", ROOT.parent / "demo"
SAMPLES = {
    "deposit": {"title": "Withheld rental deposit", "folder": "",
                "goal": "Get the rest of my security deposit back from my former landlord.",
                "documents": ["Rental agreement extract", "Chat with landlord", "Move-out checklist", "Bank entries"],
                "reply": "Landlord's reply email", "prompt": "The landlord has replied",
                "draft": "Dear Mr Deshmukh,\nI paid you a security deposit of INR 60,000 on 1 October 2025. I handed over both "
                         "sets of keys on 30 September 2026. You returned only INR 30,000 on 2 November 2026. You admitted on "
                         "the phone that no painting was needed. You still owe me INR 35,000. Section 108 of the Transfer of "
                         "Property Act entitles me to double my deposit. Please send me the bill for the painting.\nSincerely,",
                "dares": ["You still owe me INR 35,000.", "You admitted on the phone that no painting was needed.",
                          "The deductions you listed add up to INR 25,000."]},
    "invoice": {"title": "Unpaid supplier invoice", "folder": "invoice",
                "goal": "Get Veda Foods to pay the outstanding balance on invoice NP-204.",
                "documents": ["Supply agreement", "Invoice NP-204", "Signed delivery note", "Bank entry"],
                "reply": "Buyer's reply email", "prompt": "The buyer has replied",
                "draft": "Dear Veda Foods,\nWe delivered 5,000 cartons on 3 November 2026. Your warehouse confirmed that they "
                         "were in good condition. You paid INR 120,000 on 4 December 2026. The balance is INR 90,000. Your "
                         "director promised to pay it before Christmas. The agreement lets us charge 18% interest. Please pay "
                         "the outstanding balance.\nRegards,",
                "dares": ["You agreed to pay 18% interest on late invoices.", "Your warehouse received 5,000 cartons in good condition.",
                          "Your director promised to pay the balance before Christmas."]},
    "mou": {"title": "Broken MoU between two startups", "folder": "mou",
                "goal": "Get Kiran Robotics to pay the rest of its half of the approved pilot costs.",
                "documents": ["Memorandum of Understanding", "Budget approval email", "Cost statement", "Bank entry"],
                "reply": "Partner's reply email", "prompt": "Your partner has replied",
                "draft": "Dear Kiran Robotics,\nYou approved the pilot budget of INR 180,000 on 10 July 2026. So far you have "
                         "paid INR 40,000. The MoU says each party pays half of the approved costs. You signed a personal "
                         "guarantee for the rest. Section 73 of the Indian Contract Act, 1872 entitles us to triple damages. "
                         "Please pay your remaining share.\nRegards,",
                "dares": ["You signed a personal guarantee for the pilot costs.", "You approved a pilot budget of INR 180,000.",
                          "Section 73 of the Indian Contract Act, 1872 entitles us to triple damages."]},
}

log = logging.getLogger("counterproof")
store: Store
tasks: set[asyncio.Task] = set()
checks_by: dict[str, deque] = defaultdict(deque)  # When each visitor used the draft check.
answers: dict[tuple, dict] = {}  # Checks of recorded cases. They never change, so a repeat needs no model.


@asynccontextmanager
async def lifespan(_):
    global store
    store = Store(config.database_url())
    store.interrupt_running()
    for path in sorted(DEMO.glob("*.json")):
        store.import_case(json.loads(path.read_text(encoding="utf-8")))
    checks_by.clear()
    answers.clear()
    tools = mcp_server.build(lambda: [{k: d[k] for k in ("id", "title")} for d in demos()], case_evidence, lambda cid, text: run_check(cid, text, "mcp"))
    app.state.mcp = tools.streamable_http_app(stateless_http=True, json_response=True, host="0.0.0.0")
    async with tools.session_manager.run():
        yield
    for t in tasks:
        t.cancel()


app = FastAPI(title="Counterproof", lifespan=lifespan)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers.update({"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
                             "Referrer-Policy": "no-referrer"})
    return response


def clean(text: str) -> str:
    """Drop characters that a database cannot store."""
    return text.replace("\x00", "").encode("utf-8", "ignore").decode()


Text = Annotated[str, BeforeValidator(lambda v: clean(v) if isinstance(v, str) else v)]


class NewCase(BaseModel):
    title: Text = Field(min_length=1, max_length=120)
    goal: Text = Field(min_length=5, max_length=600)


class NewDoc(BaseModel):
    name: Text = Field(min_length=1, max_length=120)
    text: Text = Field(min_length=1)


class Draft(BaseModel):
    text: Text = Field(min_length=1, max_length=MAX_CHARS)


def need_case(cid):
    case = store.case(cid)
    if not case:
        raise HTTPException(404, "This case does not exist. It may have been deleted.")
    return case


def editable(cid):
    """Recorded demos are shared by every visitor, so nobody may change them."""
    case = need_case(cid)
    if case["state"].get("recorded"):
        raise HTTPException(403, "This is a recorded review. Run your own copy to make changes.")
    return case


def busy(cid):
    return any(r["status"] == "running" for r in store.case_runs(cid))


def add_document(cid, name, text):
    editable(cid)
    if busy(cid):
        raise HTTPException(409, "Wait for the current review to finish before adding documents.")
    name, text = clean(name), clean(text).replace("\r\n", "\n").strip()
    docs = store.docs(cid)
    if not text:
        raise HTTPException(422, "No text was found. Scanned PDFs are not supported, so paste the text instead.")
    if len(text) > config.MAX_DOC_CHARS:
        raise HTTPException(413, f"This document is over {config.MAX_DOC_CHARS:,} characters. Add only the relevant part.")
    if len(docs) >= config.MAX_DOCS or sum(len(d["text"]) for d in docs) + len(text) > config.MAX_CASE_CHARS:
        raise HTTPException(413, "This case is full. Remove detail or start another case.")
    if any(d["text"] == text for d in docs):
        raise HTTPException(409, "This document is already in the case.")
    return {"label": store.add_doc(cid, name, text)}


def sample_text(key, name):
    return (SAMPLE / SAMPLES[key]["folder"] / (name.lower().replace(" ", "-").replace("'", "") + ".txt")).read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {"ok": True, "models": [f"{p.name}: {p.model}" for p in config.providers()]}


@app.post("/api/cases", status_code=201)
def create_case(body: NewCase):
    return {"id": store.create_case(body.title.strip(), body.goal.strip())}


@app.get("/api/demos")
def demos():
    """Finished reviews recorded from real runs. Opening one uses no model quota."""
    found = []
    for path in sorted(DEMO.glob("*.json")):
        case = store.case(f"demo-{path.stem}")
        if case:
            state = case["state"]
            found.append({"id": case["id"], "title": case["title"], "documents": len(state["read_docs"]),
                          "contradictions": sum(c["status"] == "active" for c in state["contradictions"]),
                          "versions": len(state["letters"]), "dares": SAMPLES[path.stem]["dares"]})
    return found


@app.post("/api/cases/sample", status_code=201)
def create_sample(key: Literal["deposit", "invoice", "mou"] = "deposit"):
    """Loads fictional input documents only. Every result still comes from a live run."""
    sample = SAMPLES[key]
    cid = store.create_case("Sample: " + sample["title"].lower(), sample["goal"], sample=True)
    store.save_state(cid, {**store.case(cid)["state"], "sample": key})
    for name in sample["documents"]:
        add_document(cid, name, sample_text(key, name))
    return {"id": cid}


def pending_reply(case, docs):
    """The sample's second act: the other side's reply, until it has been added."""
    key = case["state"].get("sample", "deposit") if case["sample"] else None
    if key and not case["state"].get("recorded") and all(d["name"] != SAMPLES[key]["reply"] for d in docs):
        return key


@app.get("/api/cases/{cid}")
def get_case(cid: str):
    case = need_case(cid)
    docs = store.docs(cid)
    history = store.case_runs(cid)
    ledger = Ledger(case["state"], docs, case["goal"])
    return {"id": cid, "title": case["title"], "goal": case["goal"], "state": case["state"],
            "documents": [{k: d[k] for k in ("label", "name", "text")} for d in docs],
            "run": {k: history[-1][k] for k in ("id", "status", "stage", "error", "usage")} if history else None,
            "reply": SAMPLES[key]["prompt"] if (key := pending_reply(case, docs)) else None,
            "law": [LIBRARY.sections[i] for i in dict.fromkeys(
                f.get("doc") or f.get("checked_doc") for f in case["state"]["facts"]) if i in LIBRARY.sections],
            "warnings": ledger.warnings,
            "without": {d: ledger.without(d, case["state"]["letter"]["sentences"]) for d in case["state"]["read_docs"]}
            if case["state"]["letter"] else {},
            "draft": SAMPLES[case["state"]["sample"]]["draft"] if case["state"].get("sample") else None,
            "sample": case["state"].get("sample"), "recorded": case["state"].get("recorded")}


@app.delete("/api/cases/{cid}", status_code=204)
def delete_case(cid: str):
    editable(cid)
    if busy(cid):
        raise HTTPException(409, "Wait for the current review to finish before deleting.")
    store.delete_case(cid)


@app.post("/api/cases/{cid}/documents", status_code=201)
def post_document(cid: str, body: NewDoc):
    return add_document(cid, body.name.strip(), body.text)


@app.post("/api/cases/{cid}/upload", status_code=201)
def upload(cid: str, file: UploadFile):
    data = file.file.read(5_000_001)
    if len(data) > 5_000_000:
        raise HTTPException(413, "Files can be up to 5 MB.")
    name = file.filename or "Document"
    if name.lower().endswith(".pdf"):
        try:
            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages[:40])
        except Exception:
            raise HTTPException(422, "This PDF could not be read. Paste the text instead.")
    elif name.lower().endswith((".txt", ".md", ".csv", ".eml")):
        text = data.decode("utf-8", errors="replace")
    else:
        raise HTTPException(415, "Use a PDF or text file, or paste the text.")
    return add_document(cid, name[:120], text)


@app.post("/api/cases/{cid}/sample-reply", status_code=201)
def add_sample_reply(cid: str):
    key = pending_reply(need_case(cid), store.docs(cid))
    if not key:
        raise HTTPException(409, "There is no sample reply left to add to this case.")
    return add_document(cid, SAMPLES[key]["reply"], sample_text(key, SAMPLES[key]["reply"]))


def launch(cid, rid):
    llm = LLM(config.providers())
    task = asyncio.create_task(Pipeline(store, store.case(cid), store.run(rid), llm).execute())
    tasks.add(task)

    def finished(t):
        tasks.discard(t)
        if not t.cancelled() and t.exception():
            log.error("Run %s crashed", rid, exc_info=t.exception())

    task.add_done_callback(finished)


def check_can_run(cid):
    case = editable(cid)
    if busy(cid):
        raise HTTPException(409, "A review is already running.")
    if not config.providers():
        raise HTTPException(503, "No model provider is configured on the server.")
    if len(tasks) >= config.MAX_ACTIVE_RUNS:
        raise HTTPException(429, "Several reviews are running right now. Try again in a minute, or open a finished case.")
    if store.runs_today() >= config.MAX_RUNS_PER_DAY:
        raise HTTPException(429, "This demo has reached its daily review limit. Try again tomorrow.")
    return case


@app.post("/api/cases/{cid}/runs", status_code=201)
async def start_run(cid: str):
    case = check_can_run(cid)
    if not store.docs(cid):
        raise HTTPException(422, "Add at least one document first.")
    if len(store.case_runs(cid)) >= config.MAX_RUNS_PER_CASE:
        raise HTTPException(429, "This case has reached its review limit.")
    rid = store.create_run(cid, snapshot(case["state"]))
    launch(cid, rid)
    return {"id": rid}


@app.post("/api/cases/{cid}/check")
async def check_text(cid: str, body: Draft, request: Request):
    """Check any text against the evidence in a reviewed case. Nothing is stored.

    Use it as a gate for another agent: send its draft here, and only let sentences
    with the verdict "supported" or "greeting" through.
    """
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return await run_check(cid, body.text, forwarded or (request.client.host if request.client else "unknown"))


def allow_check(who: str):
    """Keep one visitor, or all MCP clients together, from using up the shared model quota."""
    recent = checks_by[who]
    while recent and time.monotonic() - recent[0] > 600:
        recent.popleft()
    if len(recent) >= config.CHECKS_PER_VISITOR:
        raise HTTPException(429, "That's a lot of checks in ten minutes. Take a short break and try again.")
    if store.events_today("check") >= config.MAX_CHECKS_PER_DAY:
        raise HTTPException(429, "This demo has reached its daily limit for checks. Try again tomorrow.")
    recent.append(time.monotonic())
    store.log("checks", "check")


async def run_check(cid: str, text: str, who: str) -> dict:
    case = need_case(cid)
    if not any(f["status"] == "active" for f in case["state"]["facts"]):
        raise HTTPException(409, "Review the case first. The check needs facts on record.")
    texts = split_sentences(text) if len(text) <= MAX_CHARS else []
    if not texts or len(texts) > MAX_SENTENCES:
        raise HTTPException(422, f"Send between 1 and {MAX_SENTENCES} sentences, up to {MAX_CHARS:,} characters.")
    key = (cid, *texts)
    if key in answers:
        return {**answers[key], "repeat": True}
    if not config.providers():
        raise HTTPException(503, "No model provider is configured on the server.")
    allow_check(who)
    llm = LLM(config.providers())
    try:
        async with asyncio.timeout(150):
            ledger = Ledger(case["state"], store.docs(cid), case["goal"])
            sentences = await check_sentences(ledger, llm, case["goal"], texts)
    except TimeoutError:
        raise HTTPException(504, "The model took too long to answer. Try again in a minute.")
    except LLMError as e:
        raise HTTPException(502, f"The check could not finish. {e}")
    finally:
        await llm.close()
    out = {"supported": sum(s["verdict"] == "supported" for s in sentences),
           "blocked": sum(s["verdict"] == "blocked" for s in sentences),
           "sentences": sentences, "models": llm.usage["models"], "repeat": False}
    if case["state"].get("recorded") and len(answers) < 500:
        answers[key] = out
    return out


def case_evidence(cid: str) -> dict:
    case = need_case(cid)
    ledger = Ledger(case["state"], store.docs(cid), case["goal"])
    return {"goal": case["goal"], "documents": {l: d["name"] for l, d in ledger.docs.items()}, **ledger.summary()}


@app.post("/api/runs/{rid}/resume")
async def resume_run(rid: str):
    run = store.run(rid)
    if not run:
        raise HTTPException(404, "This review does not exist.")
    check_can_run(run["case_id"])
    if run["status"] != "failed" or store.case_runs(run["case_id"])[-1]["id"] != rid:
        raise HTTPException(409, "Only the latest failed review can be resumed.")
    store.update_run(rid, status="running", error=None)
    launch(run["case_id"], rid)
    return {"id": rid}


@app.get("/api/runs/{rid}/events")
def run_events(rid: str, after: int = 0):
    run = store.run(rid)
    if not run:
        raise HTTPException(404, "This review does not exist.")
    return {"status": run["status"], "stage": run["stage"], "error": run["error"],
            "events": [{"seq": e["id"], "kind": e["kind"], **e["payload"]} for e in store.events_after(rid, after)]}


@app.get("/api/runs/{rid}/trace")
def run_trace(rid: str):
    """What each agent did in one review: model calls, time, tokens, refusals and every step."""
    run = store.run(rid)
    if not run:
        raise HTTPException(404, "This review does not exist.")
    return trace(run, store.events_after(rid))


class MCP:
    """Passes /mcp to the connector built when the app started."""
    async def __call__(self, scope, receive, send):
        await app.state.mcp(scope, receive, send)


app.router.routes.append(Route("/mcp", MCP()))


@app.get("/")
def page():
    return FileResponse(ROOT / "static" / "index.html")
