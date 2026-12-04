"""Central konfiguration. Alt der varierer mellem miljøer (dev/test/prod) kommer herfra.

pydantic-settings læser .env og miljøvariabler og validerer typerne. Mangler GOOGLE_API_KEY,
fejler programmet ved opstart i stedet for midt i et kald.
"""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

# LangSmith og Google-SDK'et læser direkte fra os.environ, så .env lægges også derind.
load_dotenv(ROOT / ".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    google_api_key: str
    llm_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "models/gemini-embedding-001"
    tavily_api_key: str = ""

    docs_dir: Path = ROOT / "data" / "docs"
    chroma_dir: Path = ROOT / "chroma_db"


@lru_cache
def get_settings() -> Settings:
    return Settings()


def get_llm() -> ChatGoogleGenerativeAI:
    """Gemini 3.x har faste sampling-indstillinger (temperature ignoreres).
    Svar er derfor ikke 100 % deterministiske, så evals skal tåle lidt variation.
    Brug `reply.text` frem for `reply.content`: content er en liste af blokke."""
    s = get_settings()
    return ChatGoogleGenerativeAI(model=s.llm_model, google_api_key=s.google_api_key)


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    s = get_settings()
    return GoogleGenerativeAIEmbeddings(model=s.embedding_model, google_api_key=s.google_api_key)
