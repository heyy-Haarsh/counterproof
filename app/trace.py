"""One review as a trace: what each agent did, how long its model calls took and what code refused."""
from datetime import datetime

AGENTS = {"investigate": "Investigator", "examine": "Cross-examiner", "challenge": "The other side", "draft": "Letter writer"}
REFUSED = {"rejected", "blocked"}
QUIET = REFUSED | {"stage", "call", "done", "failed", "note", "finish", "retry", "repair", "fallback", "verified",
                   "letter", "parties", "cross_check", "injection"}


def _agent(stage: str, event: dict) -> str:
    """The letter stage has two agents. The auditor's calls ask for an Audit, and it makes the auditor's refusals."""
    if stage == "draft" and (event.get("output") == "Audit" or event.get("by") == "auditor"):
        return "Auditor"
    return AGENTS[stage]


def trace(run: dict, events: list[dict]) -> dict:
    agents, stage, steps = {}, "investigate", []
    for e in events:
        data = e["payload"]
        if e["kind"] == "stage":
            stage = data["stage"]
        name = _agent(stage, data)
        steps.append({"at": e["at"], "agent": name, "event": e["kind"], **data})
        if e["kind"] in ("stage", "done", "failed"):
            continue
        a = agents.setdefault(name, {"agent": name, "model_calls": 0, "model_seconds": 0.0, "input_tokens": 0,
                                     "output_tokens": 0, "models": [], "actions": {}, "refused": 0})
        if e["kind"] == "call":
            a["model_calls"] += 1
            a["model_seconds"] = round(a["model_seconds"] + data["seconds"], 2)
            a["input_tokens"] += data["input_tokens"]
            a["output_tokens"] += data["output_tokens"]
            if data["model"] not in a["models"]:
                a["models"].append(data["model"])
        elif e["kind"] in REFUSED:
            a["refused"] += 1
        elif e["kind"] not in QUIET:
            a["actions"][e["kind"]] = a["actions"].get(e["kind"], 0) + 1
    count = lambda kind: sum(e["kind"] == kind for e in events)
    seconds = (datetime.fromisoformat(events[-1]["at"]) - datetime.fromisoformat(events[0]["at"])).total_seconds() if events else 0
    return {"run": run["id"], "case": run["case_id"], "status": run["status"], "started": run["created_at"],
            "seconds": seconds, "usage": run["usage"], "agents": list(agents.values()),
            "recovery": {"retries": count("retry"), "invalid_replies_repaired": count("repair"),
                         "model_switches": count("fallback"), "sent_back_to_check": count("cross_check")},
            "steps": steps}
