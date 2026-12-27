"""HTTP API and static page."""
import asyncio
import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader

from . import config
from .agents import Pipeline, snapshot
from .llm import LLM
from .store import Store

ROOT = Path(__file__).parent
SAMPLE = ROOT.parent / "sample"
SAMPLE_TITLE = "Sample: withheld rental deposit"
SAMPLE_GOAL = "Get the rest of my security deposit back from my former landlord."
SAMPLE_DOCS = ["Rental agreement extract", "Chat with landlord", "Move-out checklist", "Bank entries"]
SAMPLE_REPLY = "Landlord's reply email"

log = logging.getLogger("counterproof")
store: Store
tasks: set[asyncio.Task] = set()


@asynccontextmanager
async def lifespan(_):
    global store
    store = Store(config.database_url())
    store.interrupt_running()
    yield
    for t in tasks:
        t.cancel()


app = FastAPI(title="Counterproof", lifespan=lifespan)


class NewCase(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    goal: str = Field(min_length=5, max_length=600)


class NewDoc(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1)


def need_case(cid):
    case = store.case(cid)
    if not case:
        raise HTTPException(404, "This case does not exist. It may have been deleted.")
    return case


def busy(cid):
    return any(r["status"] == "running" for r in store.case_runs(cid))


def add_document(cid, name, text):
    need_case(cid)
    if busy(cid):
        raise HTTPException(409, "Wait for the current review to finish before adding documents.")
    text = text.replace("\r\n", "\n").replace("\x00", "").strip()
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


def sample_text(name):
    return (SAMPLE / (name.lower().replace(" ", "-").replace("'", "") + ".txt")).read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {"ok": True, "models": [f"{p.name}: {p.model}" for p in config.providers()]}


@app.post("/api/cases", status_code=201)
def create_case(body: NewCase):
    return {"id": store.create_case(body.title.strip(), body.goal.strip())}


@app.post("/api/cases/sample", status_code=201)
def create_sample():
    """Loads fictional input documents only. Every result still comes from a live run."""
    cid = store.create_case(SAMPLE_TITLE, SAMPLE_GOAL, sample=True)
    for name in SAMPLE_DOCS:
        add_document(cid, name, sample_text(name))
    return {"id": cid}


@app.get("/api/cases/{cid}")
def get_case(cid: str):
    case = need_case(cid)
    docs = store.docs(cid)
    history = store.case_runs(cid)
    return {"id": cid, "title": case["title"], "goal": case["goal"], "state": case["state"],
            "documents": [{k: d[k] for k in ("label", "name", "text")} for d in docs],
            "run": {k: history[-1][k] for k in ("id", "status", "stage", "error", "usage")} if history else None,
            "sample_reply_available": bool(case["sample"]) and all(d["name"] != SAMPLE_REPLY for d in docs)}


@app.delete("/api/cases/{cid}", status_code=204)
def delete_case(cid: str):
    need_case(cid)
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
    if not need_case(cid)["sample"]:
        raise HTTPException(400, "Only the sample case has a sample reply.")
    return add_document(cid, SAMPLE_REPLY, sample_text(SAMPLE_REPLY))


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
    case = need_case(cid)
    if busy(cid):
        raise HTTPException(409, "A review is already running.")
    if not config.providers():
        raise HTTPException(503, "No model provider is configured on the server.")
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


@app.get("/")
def page():
    return FileResponse(ROOT / "static" / "index.html")
