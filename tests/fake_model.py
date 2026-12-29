"""Test double for the model API. Used only by the tests, never by the app.

It replays a scripted conversation over the real wire format so the pipeline,
checks, retries and persistence can be tested without a key or network.
Nothing it returns is evidence of real model quality.
"""
import json

import httpx


def call(name, **args):
    return {"id": f"c{abs(hash((name, json.dumps(args)))) % 10**8}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
            "extra_content": {"google": {"thought_signature": "opaque"}}}


def tools(*calls):
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def says(obj):
    return {"role": "assistant", "content": obj if isinstance(obj, str) else json.dumps(obj)}


class FakeModel:
    """Each script item is a message, an HTTP status code to fail with, or an exception to raise."""

    def __init__(self, script):
        self.script, self.requests = list(script), []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append({"url": str(request.url), **body})
        assert self.script, "The script ran out of replies"
        item = self.script.pop(0)
        if callable(item):
            item = item(body)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        if isinstance(item, int):
            return httpx.Response(item, json={"error": "scripted"})
        return httpx.Response(200, json={"choices": [{"message": item}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


def approve_all(body):
    """Auditor that supports every sentence it was shown."""
    import re
    shown = re.findall(r"^Sentence (\d+) \[", body["messages"][1]["content"], re.M)
    return says({"verdicts": [{"sentence": int(n), "supported": True, "reason": ""} for n in shown]})


FIRST_REVIEW = [
    tools(*[call("read_document", doc=f"D{i}") for i in range(1, 5)]),
    tools(
        call("record_fact", statement="The security deposit was INR 60,000.", doc="D1",
             quote="interest-free security deposit of INR 60,000", amount=60000, currency="INR"),
        call("record_fact", statement="The deposit must be refunded within 30 days of the keys being returned.",
             doc="D1", quote="refund the deposit within 30 days of the Licensee returning the keys"),
        call("record_fact", statement="Every deduction must be itemised in writing and supported by a bill.",
             doc="D1", quote="Every deduction must be itemised in writing and supported by a bill"),
        call("record_fact", statement="The caretaker recorded receiving 2 sets of keys on 30 September 2026.",
             doc="D3", quote="Keys: 2 sets received", date="2026-09-30", date_quote="Date: 30/09/2026"),
        call("record_fact", statement="The landlord refunded INR 30,000 on 2 November 2026.", doc="D4",
             quote="02/11/2026  Transfer from R DESHMUKH  ref DEPOSIT  Credit INR 30,000.00",
             date="2026-11-02", amount=30000, currency="INR"),
        call("record_fact", statement="The landlord admitted owing INR 45,000.", doc="D2", quote="I owe you 45,000"),
        call("record_fact", statement="The checklist describes the bedroom walls as having only small nail holes.",
             doc="D3", quote="Bedroom walls: small nail holes, no other marks")),
    tools(call("finish", summary="Recorded.")),  # sent back once, because some lines are not covered
    tools(call("finish", summary="Recorded.")),
    tools(call("calculate", operation="difference", facts=["F1", "F5"]),
          call("calculate", operation="days_between", facts=["F4", "F5"]),
          call("flag_gap", missing="A bill for the painting deduction",
               why_it_matters="Clause 9 requires a bill for every deduction.")),
    tools(call("finish", summary="INR 30,000 is still withheld without a bill.", dates="x", amounts="x", descriptions="none", proof="x")),
    says({"disagreements": []}),
    says({"user": "caretaker", "opponent": "landlord"}),
    says({"challenges": [{"title": "Painting was needed", "helps": "my client", "objection": "Our checklist itself records nail holes.",
                          "strength": "weak", "targets": ["F6"], "answer_with": "The wear and tear clause."}]}),
    says({"subject": "Balance of security deposit", "sentences": [
        {"text": "Dear [Recipient],", "role": "courtesy", "cites": [], "paragraph": 1},
        {"text": "Your caretaker recorded receiving both sets of keys on 30 September 2026.", "role": "claim", "cites": ["F4"], "paragraph": 2},
        {"text": "You refunded INR 30,000 on 2 November 2026, which was 33 days later.", "role": "claim", "cites": ["F5", "C2"], "paragraph": 2},
        {"text": "You have ignored me for 90 days.", "role": "claim", "cites": ["C2"], "paragraph": 2},
        {"text": "The agreement requires every deduction to be itemised and supported by a bill.", "role": "claim", "cites": ["F3"], "paragraph": 3},
        {"text": "Please pay the remaining INR 30,000.", "role": "request", "cites": ["C1"], "paragraph": 4}]}),
    approve_all,
    says({"subject": "Balance of security deposit", "sentences": [
        {"text": "Dear [Recipient],", "role": "courtesy", "cites": [], "paragraph": 1},
        {"text": "Your caretaker recorded receiving both sets of keys on 30 September 2026.", "role": "claim", "cites": ["F4"], "paragraph": 2},
        {"text": "You refunded INR 30,000 on 2 November 2026, which was 33 days later.", "role": "claim", "cites": ["F5", "C2"], "paragraph": 2},
        {"text": "The agreement requires every deduction to be itemised and supported by a bill.", "role": "claim", "cites": ["F3"], "paragraph": 3},
        {"text": "Please pay the remaining INR 30,000.", "role": "request", "cites": ["C1"], "paragraph": 4}]}),
    approve_all,
]

SECOND_REVIEW = [
    tools(call("finish", summary="Too early.")),
    tools(call("read_document", doc="D5")),
    tools(call("record_fact", statement="The landlord says the keys were returned on 9 October 2026.", doc="D5",
               quote="You returned the keys only on 9 October 2026", date="2026-10-09"),
          call("record_fact", statement="The painting bill is dated 26 September 2026 and is for INR 18,500.", doc="D5",
               quote="Painting bill from Shree Painters dated 26 September 2026: INR 18,500", date="2026-09-26",
               amount=18500, currency="INR"),
          call("record_fact", statement="The landlord claims INR 6,500 for cleaning and has no bill.", doc="D5",
               quote="Deep cleaning, paid in cash, no bill: INR 6,500", amount=6500, currency="INR"),
          call("record_fact", statement="The landlord says clause 9 lets the deposit be adjusted against repainting.",
               doc="D5", quote='Clause 9 also says "the deposit shall be adjusted against repainting at the end of the term"'),
          call("record_fact", statement="The landlord says he deducted INR 30,000 and owes nothing more.", doc="D5",
               quote="That is why I deducted INR 30,000. Nothing more is payable.", amount=30000, currency="INR")),
    tools(call("finish", summary="Recorded.")),
    tools(call("finish", summary="Recorded.")),
    tools(call("calculate", operation="sum", facts=["F8", "F9"]),
          call("flag_contradiction", facts=["F4", "F7"], explanation="The key return dates differ."),
          call("flag_contradiction", facts=["C3", "F11"], explanation="The items add up to 25,000, not 30,000."),
          call("flag_contradiction", facts=["F4", "F8"], explanation="The painting bill predates the move-out."),
          call("check_quotation", fact="F10", words="the deposit shall be adjusted against repainting at the end of the term", doc="D1"),
          call("close_gap", gap="G1", facts=["F8"])),
    tools(call("finish", summary="The claimed deductions total INR 25,000, not INR 30,000.", dates="x", amounts="x", descriptions="none", proof="x")),
    *[says({"disagreements": [
        {"subject": "keys", "first_id": "F4", "second_id": "F7", "explanation": "Already known.", "both_can_be_true": False},
        {"subject": "clause 9", "first_id": "Every deduction must be itemised in writing and supported by a bill.",
         "second_id": "F10", "explanation": "Text instead of an ID still counts.", "both_can_be_true": False},
        {"subject": "terms", "first_id": "F2", "second_id": "F3", "explanation": "Both hold.", "both_can_be_true": True},
        {"subject": "invalid", "first_id": "F2", "second_id": "F99", "explanation": "Bad ID.", "both_can_be_true": False},
    ]})] * 3,  # never repaired, so only valid items may be kept
    says({"pairs": [{"pair": 1, "both_true_if": "none", "conflict": True}]}),
    says({"challenges": [{"title": "Refund was on time", "helps": "my client", "objection": "We got the keys back on 9 October.",
                          "strength": "moderate", "targets": ["F7"], "answer_with": "The signed checklist."}]}),
    says({"subject": "Balance of security deposit", "sentences": [
        {"text": "The deductions you list add up to INR 25,000.", "role": "claim", "cites": ["C3"], "paragraph": 1},
        {"text": "The painting bill is dated 26 September 2026, while the keys were received on 30 September 2026.", "role": "claim", "cites": ["F4", "F8"], "paragraph": 1},
        {"text": "The words you quote from clause 9 do not appear in my copy of the agreement.", "role": "claim", "cites": ["Q1"], "paragraph": 1},
        {"text": "Please pay the remaining INR 30,000.", "role": "request", "cites": ["C1"], "paragraph": 2}]}),
    approve_all,
]
