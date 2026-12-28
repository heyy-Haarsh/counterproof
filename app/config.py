"""Environment-driven settings. Nothing here is secret by default."""
import os
from dataclasses import dataclass


# Tried in order. Flash-Lite comes first because its free tier allows far more requests
# than the larger Flash models, and one review makes about 10 to 20 calls.
GEMINI_MODELS = "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.6-flash"


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    model: str
    api_key: str
    rpm: int = 0  # Requests per minute to stay under. 0 means no pacing.

    @property
    def key(self) -> str:
        return f"{self.name} {self.model}"


def providers() -> list[Provider]:
    """Configured providers, in the order they are tried."""
    found = []
    if os.getenv("GEMINI_API_KEY"):
        for model in (os.getenv("GEMINI_MODEL") or GEMINI_MODELS).split(","):
            found.append(Provider(
                "Gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
                model.strip(), os.environ["GEMINI_API_KEY"].strip(), int(os.getenv("GEMINI_RPM") or 14)))
    if os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_MODEL"):
        found.append(Provider(
            "OpenAI", "https://api.openai.com/v1",
            os.environ["OPENAI_MODEL"], os.environ["OPENAI_API_KEY"]))
    return found


def database_url() -> str:
    url = os.getenv("DATABASE_URL") or "sqlite:///counterproof.db"
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


MAX_RUNS_PER_DAY = int(os.getenv("MAX_RUNS_PER_DAY", "60"))
MAX_CHECKS_PER_DAY = int(os.getenv("MAX_CHECKS_PER_DAY", "100"))
CHECKS_PER_VISITOR = 12  # In ten minutes, so one visitor cannot use up the daily limit.
MAX_ACTIVE_RUNS = 3
MAX_RUNS_PER_CASE = 12
MAX_DOCS = 12
MAX_DOC_CHARS = 40_000
MAX_CASE_CHARS = 120_000
MAX_AGENT_TURNS = 26
MAX_REPAIR_ROUNDS = 2
