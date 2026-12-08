"""Central configuration. Everything that differs between environments (dev/test/prod) comes from here.

pydantic-settings reads .env and environment variables and validates the types. If GOOGLE_API_KEY
is missing, the program fails at startup instead of in the middle of a call (fail fast).
"""

import os
from datetime import date
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

# LangSmith and the Google SDK read straight from os.environ, so .env is loaded there too.
load_dotenv(ROOT / ".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # SecretStr: printing or logging settings shows '**********', never the key itself.
    google_api_key: SecretStr
    llm_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "models/gemini-embedding-001"
    tavily_api_key: SecretStr = SecretStr("")

    docs_dir: Path = ROOT / "data" / "docs"
    chroma_dir: Path = ROOT / "chroma_db"


def today() -> date:
    """The app's clock. Every date the agent uses (tool date math and the prompt) comes from here.

    TODAY_OVERRIDE=YYYY-MM-DD freezes it, so evals and demos give the same answer on any day.
    Read from os.environ, not Settings, so it works in tests without an API key."""
    override = os.environ.get("TODAY_OVERRIDE")
    return date.fromisoformat(override) if override else date.today()


@lru_cache
def get_settings() -> Settings:
    # pyright cannot see that pydantic-settings fills google_api_key from the environment.
    return Settings()  # pyright: ignore[reportCallIssue]


def get_llm() -> ChatGoogleGenerativeAI:
    """Gemini 3.x has fixed sampling settings (temperature is ignored).
    Answers are therefore not fully deterministic, so evals must tolerate some variation.
    Use `reply.text` rather than `reply.content`: content is a list of blocks."""
    s = get_settings()
    return ChatGoogleGenerativeAI(model=s.llm_model, api_key=s.google_api_key)


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    s = get_settings()
    return GoogleGenerativeAIEmbeddings(model=s.embedding_model, api_key=s.google_api_key)
