"""Local development server: the normal app plus a button-free way to run the evidence test.

start.bat uses this. The deployed app runs app.main and has none of these routes.
"""
import asyncio
import json
from typing import Literal

from fastapi import HTTPException

from app import config
from app import main
from app.main import app
from app.store import now

from .run import evaluate

job = {"running": False, "step": None, "name": None, "report": None, "error": None}
_tasks = set()


async def _work(live, runs, case):
    job.update(running=True, step="Starting", name=None, report=None, error=None)
    try:
        job["name"], job["report"] = await evaluate(live, runs, lambda text: job.update(step=text), case)
    except Exception as e:
        job["error"] = f"{type(e).__name__}: {e}"
    finally:
        job["running"] = False


@app.post("/dev/bench")
async def start_bench(live: bool = True, runs: int = 1, case: Literal["case", "holdout"] = "case"):
    if job["running"]:
        raise HTTPException(409, "The test is already running.")
    if live and not config.providers():
        raise HTTPException(503, "No model key is set.")
    task = asyncio.create_task(_work(live, runs, case))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return {"started": True}


@app.get("/dev/bench")
def bench_status():
    return job


@app.post("/dev/record/{cid}")
def record_demo(cid: str):
    """Save a finished sample case to demo/ exactly as the review left it."""
    data = main.store.export_case(main.need_case(cid)["id"])
    case, history = data["case"], data["runs"]
    key = case["state"].get("sample")
    if not key or not history or any(r["status"] != "done" for r in history):
        raise HTTPException(409, "Only a sample case whose reviews all finished can be recorded.")
    demo = f"demo-{key}"
    for i, run in enumerate(history, 1):
        for event in data["events"]:
            if event["run_id"] == run["id"]:
                event["run_id"] = f"{demo}-{i}"
        for item in (*case["state"]["history"], *case["state"]["letters"], case["state"]["letter"]):
            if item["run"] == run["id"]:
                item["run"] = f"{demo}-{i}"
        run.update(id=f"{demo}-{i}", case_id=demo)
    for doc in data["documents"]:
        doc["case_id"] = demo
    case.update(id=demo, title=main.SAMPLES[key]["title"])
    case["state"]["recorded"] = {"at": now(), "models": sorted({m for r in history for m in r["usage"].get("models", [])})}
    main.DEMO.mkdir(exist_ok=True)
    (main.DEMO / f"{key}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    main.store.import_case(data)
    return {"id": demo}
