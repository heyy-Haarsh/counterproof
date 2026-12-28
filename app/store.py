"""Persistence. SQLite locally, Postgres in production, same code for both."""
import uuid
from datetime import datetime, timezone

from sqlalchemy import (JSON, Column, Integer, MetaData, String, Table, Text,
                        create_engine, delete, func, insert, select, update)
from sqlalchemy.pool import StaticPool

meta = MetaData()
cases = Table("cases", meta,
              Column("id", String(32), primary_key=True), Column("title", Text), Column("goal", Text),
              Column("sample", Integer, default=0), Column("state", JSON), Column("created_at", String(32)))
documents = Table("documents", meta,
                  Column("pk", Integer, primary_key=True), Column("case_id", String(32), index=True),
                  Column("label", String(8)), Column("name", Text), Column("text", Text),
                  Column("created_at", String(32)))
runs = Table("runs", meta,
             Column("id", String(32), primary_key=True), Column("case_id", String(32), index=True),
             Column("status", String(16)), Column("stage", String(16)), Column("error", Text),
             Column("before", JSON), Column("usage", JSON), Column("created_at", String(32)))
events = Table("events", meta,
               Column("id", Integer, primary_key=True), Column("run_id", String(32), index=True),
               Column("kind", String(24)), Column("payload", JSON), Column("at", String(32)))


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def empty_state() -> dict:
    return {"facts": [], "contradictions": [], "gaps": [], "challenges": [],
            "letter": None, "letters": [], "read_docs": [], "history": []}


class Store:
    def __init__(self, url: str):
        kw = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kw = {"connect_args": {"check_same_thread": False}}
            if url in ("sqlite://", "sqlite:///:memory:"):
                kw["poolclass"] = StaticPool
        self.engine = create_engine(url, **kw)
        meta.create_all(self.engine)

    def _all(self, query):
        with self.engine.connect() as c:
            return [dict(r._mapping) for r in c.execute(query)]

    def _one(self, query):
        rows = self._all(query)
        return rows[0] if rows else None

    def _run(self, *statements):
        with self.engine.begin() as c:
            for s in statements:
                c.execute(s)

    # cases
    def create_case(self, title, goal, sample=False) -> str:
        cid = uuid.uuid4().hex
        self._run(insert(cases).values(id=cid, title=title, goal=goal, sample=int(sample),
                                       state=empty_state(), created_at=now()))
        return cid

    # recorded demo cases
    def export_case(self, cid) -> dict:
        """Everything a finished case contains, so a real review can be shown again without a model call."""
        history = self.case_runs(cid)
        return {"case": self.case(cid), "documents": [{k: v for k, v in d.items() if k != "pk"} for d in self.docs(cid)],
                "runs": history, "events": [{k: v for k, v in e.items() if k != "id"}
                                            for r in history for e in self.events_after(r["id"])]}

    def import_case(self, data: dict):
        """Load a recorded case, replacing any earlier copy with the same ID."""
        self.delete_case(data["case"]["id"])
        rows = [(cases, [data["case"]]), (documents, data["documents"]), (runs, data["runs"]), (events, data["events"])]
        self._run(*[insert(table).values(row) for table, group in rows for row in group])

    def case(self, cid):
        return self._one(select(cases).where(cases.c.id == cid))

    def save_state(self, cid, state):
        self._run(update(cases).where(cases.c.id == cid).values(state=state))

    def delete_case(self, cid):
        run_ids = select(runs.c.id).where(runs.c.case_id == cid)
        self._run(delete(events).where(events.c.run_id.in_(run_ids)),
                  delete(runs).where(runs.c.case_id == cid),
                  delete(documents).where(documents.c.case_id == cid),
                  delete(cases).where(cases.c.id == cid))

    # documents
    def docs(self, cid):
        return self._all(select(documents).where(documents.c.case_id == cid).order_by(documents.c.pk))

    def add_doc(self, cid, name, text) -> str:
        label = f"D{len(self.docs(cid)) + 1}"
        self._run(insert(documents).values(case_id=cid, label=label, name=name, text=text, created_at=now()))
        return label

    # runs
    def create_run(self, cid, before) -> str:
        rid = uuid.uuid4().hex
        self._run(insert(runs).values(id=rid, case_id=cid, status="running", stage="investigate",
                                      error=None, before=before, usage={}, created_at=now()))
        return rid

    def run(self, rid):
        return self._one(select(runs).where(runs.c.id == rid))

    def case_runs(self, cid):
        return self._all(select(runs).where(runs.c.case_id == cid).order_by(runs.c.created_at))

    def update_run(self, rid, **values):
        self._run(update(runs).where(runs.c.id == rid).values(**values))

    def runs_today(self) -> int:
        with self.engine.connect() as c:
            return c.execute(select(func.count()).select_from(runs)
                             .where(runs.c.created_at >= now()[:10])).scalar_one()

    def events_today(self, kind) -> int:
        with self.engine.connect() as c:
            return c.execute(select(func.count()).select_from(events)
                             .where(events.c.kind == kind, events.c.at >= now()[:10])).scalar_one()

    def interrupt_running(self):
        """After a restart no worker owns these runs, so make them resumable."""
        self._run(update(runs).where(runs.c.status == "running").values(
            status="failed", error="The server restarted during this review. Resume to continue."))

    # events
    def log(self, rid, kind, **payload):
        self._run(insert(events).values(run_id=rid, kind=kind, payload=payload, at=now()))

    def events_after(self, rid, after=0):
        return self._all(select(events).where(events.c.run_id == rid, events.c.id > after).order_by(events.c.id))
