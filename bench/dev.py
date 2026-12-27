"""Local development server: the normal app plus a button-free way to run the evidence test.

start.bat uses this. The deployed app runs app.main and has none of these routes.
"""
import asyncio
from typing import Literal

from fastapi import HTTPException

from app import config
from app.main import app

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
