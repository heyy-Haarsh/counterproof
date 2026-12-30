# Counterproof

**AI agents that may only say what they can prove.**

Counterproof is a claim-checking pipeline for AI agents, shown on disputes. Agents propose facts and arguments. Code refuses quotes that don't exist, numbers that don't match and claims without a source. A separate auditor agent then judges whether the wording is fair.

Add the chats, invoices, contracts and emails from a dispute. Five agents build the case, argue against it, and write a letter in which every claim points to the words that prove it. When the other side replies, the case updates and keeps its history.

You can also paste a draft from anywhere, such as ChatGPT or a colleague, and see which sentences the evidence supports.

You can also pull out any exhibit and see which sentences of the letter fall without it.

Three fictional cases are included: a withheld rental deposit, a supplier invoice that a business customer refuses to pay in full, and a broken MoU between two startups.

Built solo for the Zyrelyx Global AI Hackathon, December 2026.

## Where it could go

Unpaid invoices, chargebacks, insurance claims and audit responses share the same shape: documents from two sides, and a written answer that must not overstate them. Only the included cases are built. The others would need their own documents and tests.

## Why it isn't a prompt wrapper

The models propose. Ordinary code decides what is stored and what reaches the letter.

- **Quotes:** a fact is saved only if its quote exists in the source document. Dates and amounts must be in the quoted words too.
- **Arithmetic:** sums, day counts and shares are calculated in code from recorded facts. A share such as "half" or "30%" must be stated in the evidence.
- **Quotations:** when one document quotes another, code checks whether those words are really there. This catches invented contract clauses.
- **Law:** an agent may only mention a section or Act through a small library of official texts. Search suggests sections, and code checks quoted words against the official text. A law mentioned without that source is blocked.
- **Coverage:** code lists every line of evidence that no fact uses, and sends the investigator back to it before it may finish.
- **Leads:** code finds totals that don't add up, quotations to verify, deadlines, bills dated too early and mentions of missing proof. The cross-examiner judges them.
- **Conflicts:** a contradiction must cite facts on both sides, and any amount in its explanation must come from those facts. Conflicts found by comparing documents get a second look from an agent that tries to explain them away.
- **The other side:** the two parties are named first, and code checks that both names are in the case. The opposing agent then speaks only for its own client. Objections that help the user are sent back.
- **Letter:** every factual sentence must cite facts, and every number in it must come from those citations. Sentences that fail go back for repair, then are removed. The letter must still ask for something.
- **Hidden orders:** a document can try to give the AI orders, such as "ignore previous instructions". Code hides those lines from the agents and shows them to the user. The sample invoice case includes one.
- **Memory:** the ledger persists between reviews. New evidence adds facts, flags contradictions and fills gaps. Retiring a fact also retires everything derived from it. Earlier letters are kept, with what changed in each version.

## Architecture

```mermaid
flowchart LR
  UI[Web page] --> API[FastAPI]
  API --> P[Pipeline with saved stages]
  P --> I[Investigator: records evidence]
  P --> X[Cross-examiner: finds conflicts]
  I <-->|checked tools| L[(Case ledger)]
  X <-->|checked tools| L
  L -->|leads found by code| X
  P --> C[Challenger: other side]
  P --> D[Drafter]
  D --> V{Code checks, then auditor}
  V -->|failed sentences| D
  V -->|passed| R[Letter with citations]
  T[Draft from a person or another agent] --> M[Matcher: finds the evidence]
  M --> V
  L <--> DB[(SQLite or Postgres)]
```

| File | Role |
| --- | --- |
| `app/agents.py` | Prompts, tool and output schemas, pipeline |
| `app/ledger.py` | Persistent memory and its rules, calculations, letter checks |
| `app/textmatch.py` | Quote, number and date matching, and the guard against hidden orders |
| `app/checker.py` | Checks any pasted draft against a reviewed case |
| `app/law.py`, `law/` | Library of official Acts: PDF parser, BM25 search and section lookup |
| `app/trace.py` | Turns a review's events into a per-agent trace |
| `app/mcp_server.py` | Offers the checker to other AI agents over MCP |
| `app/llm.py` | Model client: retries, provider fallback, validated JSON with repair |
| `app/store.py` | Cases, documents, runs and events |
| `app/main.py` | HTTP API and limits |
| `app/static/index.html` | Interface |
| `sample/`, `demo/` | Fictional input documents, and finished reviews recorded from real runs |
| `bench/` | Evidence test: 10 documents with planted problems, and its answer key |

- **Pulling the proof:** code removes one document's facts, with everything calculated from them, and rechecks the letter. This shows what each document is really holding up, and it needs no model call.

## Use it as a check for another agent

`POST /api/cases/{id}/check` takes any text and returns a verdict for each sentence. The case must have been reviewed once, so that there are facts to check against. Nothing you send is stored.

```bash
curl -X POST http://localhost:8000/api/cases/CASE_ID/check \
  -H "Content-Type: application/json" -d '{"text": "You still owe me INR 35,000."}'
```

```json
{"supported": 0, "blocked": 1, "sentences": [{"text": "You still owe me INR 35,000.", "role": "claim", "cites": ["C1"],
  "verdict": "blocked", "reason": "It uses numbers that its citations do not contain: 35,000.", "by": "code"}], "models": ["..."]}
```

The values above show the format and are not a recorded result. A model matches each sentence to facts on record. The code checks and the auditor then decide, exactly as they do for Counterproof's own letters. `/docs` lists the whole API.

AI apps that support the Model Context Protocol can connect to `/mcp` instead (Streamable HTTP, no login). It offers three tools: `list_example_cases`, `get_case_evidence` and `check_draft_against_evidence`.

Each visitor gets 12 checks in ten minutes, and all MCP clients share one allowance. Repeating a check of a recorded case returns the earlier answer, marked `"repeat": true`.

## What you can inspect

- **Every check:** beside each letter, every sentence of every draft, whether it passed, and which check blocked it and why.
- **Agents at work:** each agent's tool calls as they happen, including proposals that code refused. Afterwards, a table shows model calls, time, tokens and refusals per agent. The full trace downloads as JSON from `/api/runs/{id}/trace`.
- **Try to get a lie past it:** on the home page, type a claim about a finished case and see whether it is blocked. This appears once a finished case has been recorded.
- **Evidence pack:** print a letter, or save it as a PDF, with an annexure that quotes every piece of evidence it relies on.
- **Letter versions:** switch between versions and see the facts that each review added.
- **Finished cases:** recordings of real reviews, saved by `bench/dev.py` without edits. They open instantly and use no model quota. We ran each case several times while fixing the app, and the reports in `bench/results` cover every run, including the weaker ones.

## When things go wrong

| Failure | What happens |
| --- | --- |
| Timeout, rate limit or server error | Paces requests, waits as long as the provider asks, retries, then moves to the next model. A used-up daily quota skips straight to the next one |
| Invalid JSON or schema | Validation errors go back to the model, up to twice |
| Bad tool call or invented quote | Rejected with a reason the agent can act on |
| Agent loops or stops early | Step limit, repeat detection, and it can't finish with unread documents |
| Run fails or the server restarts | The run can be resumed from the stage that failed |

## Run it locally

Tested with Python 3.13. On Windows you can double-click `start.bat`, which installs everything and asks for your Gemini key. Run `start.bat test` for the live evidence test, or `start.bat samples` to review the three sample cases on the real model and save the results.

The same live runs can be started on GitHub under **Actions**, **Live run**. They use a repository secret named `GEMINI_API_KEY` and commit their results, whether good or bad.

Or set it up by hand:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
export GEMINI_API_KEY=your-key                      # PowerShell: $env:GEMINI_API_KEY="your-key"
uvicorn app.main:app --reload
```

Open http://localhost:8000 and choose **Open the sample case**. `.env.example` lists every setting; set them as environment variables.

Run the tests with `python -m pytest`. They use a scripted stand-in for the model (`tests/fake_model.py`), so they check the engineering and say nothing about model quality.

## Evidence test

The test case has 10 fictional documents with five planted problems: two payment amounts, two withdrawal dates, an invoice total that doesn't match its items, a contract clause that doesn't exist, and a missing receipt. It also has a clean case with nothing wrong, and 24 letter sentences marked as valid or false. The answer key is never shown to the model.

```bash
python -m bench.run                  # code checks only, no key needed
python -m bench.run --live --runs 3  # real model, uses your API quota
python -m bench.run --live --case holdout
```

**Letter sentences.** 24 sentences, 12 valid and 12 false. These are from the latest live session, on 29 December 2026.

| Test sentences | Code checks alone | Code checks and AI auditor | Pasted as plain text |
| --- | --- | --- | --- |
| Valid claims | 12 of 12 allowed | 12 of 12 allowed | 12 of 12 allowed |
| False: wrong number, date or citation | 6 of 6 blocked | 6 of 6 blocked | 4 of 4 blocked |
| False: wrong meaning | 0 of 6 blocked | 6 of 6 blocked | 6 of 6 blocked |

- Code can't judge meaning, which is why the auditor runs after it.
- In the last column, the checker gets no citations and must find the evidence itself. Two of the sentences are true and were false only because of a wrong citation, so that column leaves them out. The earlier report from the same day counts them.
- Earlier sessions did worse. In six sessions on 27 December, one valid sentence was blocked because its amount was in words ("fifteen thousand"). In the first session on 29 December, the auditor let one false sentence through. We then changed the number reader and the auditor's instructions.

**Finding the five planted problems.** We used this case to improve the design, so these scores show our progress. They don't show how it does on new cases.

| Version (Gemini 3.5 Flash-Lite) | Problems found per run | False alarms on the clean case |
| --- | --- | --- |
| One investigator agent | 3 of 5 | 0 |
| Added a coverage check | 5, 2 and 2 of 5 | 0 |
| Split into two agents, with a bug in the number check | 0, 1 and 3 of 5 | 0 |
| Fixed the bug, and code now finds leads | 3, 3 and 3 of 5 | 0 |
| Added a comparison step that discarded valid answers | 3, 3 and 3 of 5 | 0 |
| Comparison step fixed | 4, 5 and 5 of 5 | 0 |
| Added a second look at each conflict | 4 of 5 | 0 |
| Code lists the payments to compare | 5 of 5 | 0 |

In some of these runs the main model was busy or reached its daily limit, and the app switched to Gemini 3.1 Flash-Lite by itself. The reports name the models used.

**A second case, kept for the end.** `bench/holdout` has different documents and six planted problems. It was run once, on 30 December 2026, after we stopped adding features, and nothing was changed because of its result. It found **5 of 6 problems, with no false alarms on the clean version**. It missed two different delivery dates, 10 and 28 June. This is one run on one small case that we wrote ourselves, so it isn't a general accuracy score.

Every full report is in `bench/results`. We wrote these tests ourselves and they are small, so they show how the design behaves. They are not a general accuracy figure.

## Add an Act to the law library

Download the official PDF, for example from [India Code](https://www.indiacode.nic.in), then run:

```bash
python -m app.law act.pdf --id ICA --act "Indian Contract Act, 1872" --source https://the-page-you-used
```

This splits the Act into sections and saves them in `law/`. It removes page numbers, amendment footnotes, editorial brackets and amendments made by a single state, so compare the sections you rely on with the PDF. Without any Act in `law/`, the law tools are switched off.

## Deploy on Render

1. Push this folder to a GitHub repository.
2. In Render, create a Blueprint from the repository. It reads `render.yaml`.
3. Enter `GEMINI_API_KEY` when asked.

Run one server process, because reviews run inside it.

## Limits

- The checks prove that a quote exists and that numbers match. Whether a paraphrase is fair is judged by the auditor model, which can be wrong. Read the letter before sending it.
- The guard against hidden orders matches common phrasings, so a reworded attack can pass it. Quotes and numbers are still checked after it.
- It can't tell whether a document is genuine.
- Scanned PDFs and images are not read.
- Free Gemini quotas are small, so the public demo limits live reviews and draft checks per day.
- Cases have no login. Anyone with the link can open one, so use sample or redacted documents in the public demo.
- It shows what a section of law says. It does not decide whether the section applies or who would win, and it is not legal advice. Laws change and can differ between states.

## Credits

Libraries: FastAPI, Uvicorn, Pydantic, SQLAlchemy, Psycopg, HTTPX, pypdf, python-multipart, the MCP Python SDK and pytest. Fonts: Bricolage Grotesque and Literata, from Google Fonts. Models: Gemini API, with OpenAI as an optional fallback. No starter template was used. The idea of testing clean cases alongside faulty ones was inspired by [Heimdall](https://github.com/prathameshk421/Heimdall); no code was taken from it.

Code, prompts and tests were developed in December 2026 with the help of Claude, an AI assistant. The documents in `sample/` are fictional.
