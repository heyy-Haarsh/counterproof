"""A small Chat Completions client with retries, provider fallback and validated JSON output.

Gemini and OpenAI both accept this wire format, so one adapter covers both.
"""
import asyncio
import json
import random
import re
import time

import httpx
from pydantic import BaseModel, ValidationError

from .config import Provider

RETRYABLE = {408, 429, 500, 502, 503, 504}
_next_slot: dict[str, float] = {}  # Shared by all runs in this process, so they pace together.


class LLMError(Exception):
    """A model failure with a message that is safe to show to the user."""


class LLM:
    def __init__(self, providers: list[Provider], on_event=None, transport=None, base_delay=1.5):
        if not providers:
            raise LLMError("No model provider is configured. Set GEMINI_API_KEY on the server.")
        self.providers, self.index = providers, 0
        self.on_event = on_event or (lambda *a, **k: None)
        self.base_delay = base_delay
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "models": []}
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10), transport=transport)

    async def close(self):
        await self.http.aclose()

    async def chat(self, messages: list[dict], **options) -> dict:
        """Return the assistant message. Moves to the next provider when one stays down."""
        while True:
            p = self.providers[self.index]
            try:
                return await self._attempts(p, messages, options)
            except LLMError as e:
                if self.index + 1 >= len(self.providers):
                    raise
                self.index += 1  # Stay on the new provider for the rest of this run.
                self.on_event("fallback", text=f"{p.key} is unavailable, so the review moved to "
                                               f"{self.providers[self.index].key}.", reason=str(e))

    async def _attempts(self, p: Provider, messages, options, tries=3) -> dict:
        body = {"model": p.model, "messages": [self._portable(m, p) for m in messages], **options}
        problem = ""
        for attempt in range(tries):
            delay = self.base_delay * 2 ** attempt + random.random() * self.base_delay
            await self._pace(p)
            began = time.monotonic()
            try:
                r = await self.http.post(f"{p.base_url}/chat/completions", json=body,
                                         headers={"Authorization": f"Bearer {p.api_key}"})
            except httpx.HTTPError as e:
                problem = f"{p.key} could not be reached ({type(e).__name__})."
            else:
                if r.status_code == 200:
                    message = self._read(r, p, options, time.monotonic() - began)
                    if message:
                        if p.model not in self.usage["models"]:
                            self.usage["models"].append(p.model)
                        # Remember who wrote it, because opaque extras only suit their own provider.
                        return {**message, "_provider": p.key}
                    problem = f"{p.key} returned an empty or unreadable reply."
                elif r.status_code == 429 and re.search(r"per_?day", r.text, re.I):
                    raise LLMError(f"{p.key} has used up its daily quota.")
                elif r.status_code in RETRYABLE:
                    problem = f"{p.key} is busy or over its rate limit (HTTP {r.status_code})."
                    delay = max(delay, _asked_to_wait(r))
                elif r.status_code in (401, 403):
                    raise LLMError(f"{p.name} rejected the API key (HTTP {r.status_code}).")
                else:
                    raise LLMError(f"{p.key} rejected the request (HTTP {r.status_code}): {r.text[:300]}")
            if attempt + 1 < tries:
                self.on_event("retry", text=f"{problem} Retrying.")
                await asyncio.sleep(delay)
        raise LLMError(f"{problem} Gave up after {tries} attempts.")

    @staticmethod
    async def _pace(p: Provider):
        """Space requests out so a run stays under the per-minute limit instead of hitting it."""
        if p.rpm:
            now = time.monotonic()
            slot = max(now, _next_slot.get(p.key, 0))
            _next_slot[p.key] = slot + 60 / p.rpm
            await asyncio.sleep(slot - now)

    def _read(self, r: httpx.Response, p: Provider, options: dict, seconds: float) -> dict | None:
        try:
            data = r.json()
            message = data["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            return None
        used = data.get("usage") or {}
        tokens = {"input_tokens": used.get("prompt_tokens") or 0, "output_tokens": used.get("completion_tokens") or 0}
        self.usage["calls"] += 1
        for k, n in tokens.items():
            self.usage[k] += n
        self.on_event("call", model=p.model, seconds=round(seconds, 2), **tokens,
                      output=options.get("response_format", {}).get("json_schema", {}).get("name"),
                      tools=[c["function"]["name"] for c in message.get("tool_calls") or []])
        return message if message.get("content") or message.get("tool_calls") else None

    @staticmethod
    def _portable(message: dict, p: Provider) -> dict:
        """Echo a provider's own messages intact (thought signatures included), strip extras for others."""
        origin = message.get("_provider")
        clean = {k: v for k, v in message.items() if k != "_provider"}
        if origin and origin != p.key:
            clean = {"role": "assistant", "content": clean.get("content")}
            if message.get("tool_calls"):
                clean["tool_calls"] = [{k: c[k] for k in ("id", "type", "function") if k in c}
                                       for c in message["tool_calls"]]
                if p.name == "Gemini":  # Google's documented value for calls made by another model.
                    clean["tool_calls"][0]["extra_content"] = {
                        "google": {"thought_signature": "skip_thought_signature_validator"}}
        return clean

    async def structured(self, system: str, user: str, model: type[BaseModel], check=None, repairs=2):
        """Ask for JSON, validate it, and send validation errors back until it is right."""
        schema = inline_schema(model)
        messages = [{"role": "system", "content": f"{system}\n\nReply with JSON only, matching this schema:\n"
                                                  f"{json.dumps(schema)}"},
                    {"role": "user", "content": user}]
        fmt = {"type": "json_schema", "json_schema": {"name": model.__name__, "schema": schema}}
        for attempt in range(repairs + 1):
            reply = await self.chat(messages, response_format=fmt)
            try:
                parsed = model.model_validate_json(_strip_fence(reply.get("content") or ""))
                if check:
                    check(parsed)
                return parsed
            except (ValidationError, ValueError) as e:
                problem = str(e)[:1200]
                if attempt == repairs:
                    raise LLMError(f"The model could not produce a valid {model.__name__} after {repairs + 1} attempts.")
                self.on_event("repair", text=f"The {model.__name__} reply was invalid. Asking for a correction.",
                              reason=problem[:300])
                messages += [reply, {"role": "user", "content": f"That was invalid:\n{problem}\nReturn corrected JSON only."}]


def _asked_to_wait(r: httpx.Response) -> float:
    """Seconds the provider asked for, from the header or Gemini's error text, up to a minute."""
    found = re.search(r'retry in ([\d.]+)s|retryDelay"?:\s*"([\d.]+)s', r.text)
    raw = r.headers.get("retry-after") or (found and (found[1] or found[2])) or 0
    try:
        return min(float(raw), 60)
    except ValueError:
        return 0


def _strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    return text


def inline_schema(model: type[BaseModel]) -> dict:
    """Pydantic JSON schema with $ref expanded and noisy titles removed, for wider provider support."""
    root = model.model_json_schema()
    defs = root.pop("$defs", {})

    def walk(node, in_properties=False):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            return {k: walk(v, k == "properties") for k, v in node.items()
                    if in_properties or k not in ("title", "default")}
        return [walk(v) for v in node] if isinstance(node, list) else node

    return walk(root)
