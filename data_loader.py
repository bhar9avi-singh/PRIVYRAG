import subprocess
import sys
import time
from pathlib import Path
import logging
import os
from uuid import UUID
import json
from llama_index.core.node_parser import SentenceSplitter
from openai import OpenAI

from provider_config import BASE_URL, EMBED_MODEL, api_key
EMBED_DIM = 3072
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)
logging.getLogger("pypdf").setLevel(logging.CRITICAL + 1)
logging.getLogger("presidio-analyzer").setLevel(logging.CRITICAL + 1)

def extract(data: bytes) -> str:
    if len(data) > 10_000_000 or not data.startswith(b"%PDF-"):
        raise ValueError("Unsupported or oversized PDF.")
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("pdf_worker.py"))],
            input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={key: os.environ[key] for key in ("PATH", "HOME", "LANG", "TMPDIR") if key in os.environ},
            timeout=30, check=True,
        )
        return result.stdout.decode("utf-8")
    except (OSError, UnicodeError, subprocess.SubprocessError):
        pass
    raise ValueError("Unsupported, oversized, encrypted, or unreadable PDF.")

def stage(masked: str, source: UUID) -> None:
    folder = Path(".private-chunks")
    folder.mkdir(mode=0o700, exist_ok=True)
    path = folder / str(source)
    with open(path, "x", encoding="utf8", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        json.dump(splitter.split_text(masked), f)

def expire_staged_chunks() -> None:
    """Retire abandoned masked uploads seven days after staging."""
    cutoff = time.time() - 7 * 86400
    for path in Path(".private-chunks").glob("*"):
        try:
            source = UUID(path.name)
        except ValueError:
            continue
        try:
            if str(source) == path.name and path.lstat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
        except FileNotFoundError:
            continue


def load_and_chunk_pdf(source: UUID) -> list[str]:
    return json.loads((Path(".private-chunks") / str(source)).read_text())

def embed_texts(texts: list[str]) -> list[list[float]]:
    client = OpenAI(api_key=api_key(), base_url=BASE_URL)
    vectors = []
    for start in range(0, len(texts), 64):
        response = client.embeddings.create(model=EMBED_MODEL, encoding_format="float", input=texts[start:start+64])
        vectors.extend(item.embedding for item in response.data)
    return vectors
