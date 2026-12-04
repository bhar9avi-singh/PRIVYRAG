"""Private PDF parser process. Input and output travel only over anonymous pipes."""
from io import BytesIO
from pathlib import Path
import logging
import resource
import sys

logging.disable(logging.CRITICAL)
from llama_index.readers.file import PDFReader
from pypdf import PdfReader

class PDFMemoryFile:
    def __init__(self, data: bytes):
        self.data = data

    def open(self, *args, **kwargs) -> BytesIO:
        return BytesIO(self.data)

def extract_local(data: bytes) -> str:
    try:
        if len(data) > 10_000_000 or not data.startswith(b"%PDF-"):
            raise ValueError()
        reader = PdfReader(BytesIO(data), strict=True)
        if reader.is_encrypted or len(reader.pages) > 150:
            raise ValueError()
        docs = PDFReader(return_full_document=True).load_data(
            file=Path("document.pdf"), fs=PDFMemoryFile(data))
        text = "\n".join(d.text for d in docs).strip()
        if not text or len(text) > 500_000:
            raise ValueError()
        return text
    except Exception:
        pass
    raise ValueError("Unsupported, oversized, encrypted, or unreadable PDF.")


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    sys.stdout.buffer.write(extract_local(sys.stdin.buffer.read(10_000_001)).encode("utf-8"))
