import os
from dotenv import load_dotenv

load_dotenv()
GEMINI = os.getenv("PRIVYRAG_PROVIDER", "openai").lower() == "gemini"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/" if GEMINI else os.getenv("OPENAI_BASE_URL")
EMBED_MODEL = "gemini-embedding-001" if GEMINI else "text-embedding-3-large"
CHAT_MODEL = "gemini-flash-lite-latest" if GEMINI else "gpt-4o-mini"
COLLECTION = "privyrag_gemini_embedding_001_v1" if GEMINI else "privyrag_masked_v1"

def api_key() -> str | None:
    return os.getenv("GEMINI_API_KEY" if GEMINI else "OPENAI_API_KEY")
