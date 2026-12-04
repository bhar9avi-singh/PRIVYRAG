import asyncio
import json
import uuid
from types import SimpleNamespace
import pytest
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
from io import BytesIO
from stdnum.verhoeff import calc_check_digit
from masking import Policy, protect
from data_loader import extract, stage

AADHAAR = "23456789012" + calc_check_digit("23456789012")

@pytest.mark.parametrize("value,label", [
    ("example@gmail.com", "Email"), ("9876543210", "Phone"), (AADHAAR, "Aadhaar"),
    ("ABCPD1234E", "PAN"), ("456789012345678", "Bank account")])
def test_detection(value, label):
    masked, counts, total = protect(f"{label} {value}")
    assert value not in masked and counts and total

@pytest.mark.parametrize("strategy,expected", [
    ("Entity", "[EMAIL]"), ("Full", "[REDACTED]"), ("Partial", "exa****@gmail.com")])
def test_strategies(strategy, expected):
    assert protect("example@gmail.com", Policy(strategy=strategy))[0] == expected

def test_clean():
    text = "The blue folder contains invoice reference 12345."
    assert protect(text) == (text, {}, 0)

def pdf(text):
    writer = PdfWriter()
    page = writer.add_blank_page(500, 500)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"):
        DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 400 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()

def test_roundtrip(tmp_path, monkeypatch):
    import main
    from vector_db import QdrantStorage
    from qdrant_client import QdrantClient
    import vector_db
    monkeypatch.chdir(tmp_path)
    sensitive = ["example@gmail.com", "9876543210"]
    original = "The folder is blue. Contact " + " or ".join(sensitive)
    masked, counts, total = protect(extract(pdf(original)))
    assert total >= 2
    source = uuid.uuid4()
    stage(masked, source)
    def check(value):
        assert all(secret not in str(value) for secret in sensitive)
    def embeddings(texts):
        check(texts)
        return [[1.] * 3072 for _ in texts]
    monkeypatch.setattr(main, "embed_texts", embeddings)
    client = QdrantClient(":memory:")
    monkeypatch.setattr(vector_db, "QdrantClient", lambda **kwargs: client)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    async def run(name, fn, **kwargs):
        result = fn()
        check(result)
        return result
    async def infer(name, adapter, body):
        check(body)
        assert "folder is blue" in str(body)
        return {"choices":[{"message":{"content":"Blue."}}]}
    ctx = SimpleNamespace(step=SimpleNamespace(run=run, ai=SimpleNamespace(infer=infer)),
                          event=SimpleNamespace(data={"source_id":str(source)}))
    asyncio.run(main.rag_ingest_pdf._handler(ctx))
    points, _ = client.scroll(vector_db.COLLECTION, with_payload=True)
    assert points
    check(points[0].payload)
    ctx.event.data = {"question":"What color is the folder for example@gmail.com?"}
    result = asyncio.run(main.rag_query_pdf_ai._handler(ctx))
    assert result["answer"] == "Blue." and result["sources"] == [str(source)]

def test_reject_malformed():
    with pytest.raises(ValueError):
        extract(b"%PDF-broken")

@pytest.mark.parametrize("policy", [
    Policy(detection=False), Policy(automatic=False), Policy(strategy="Partial"),
    Policy(entities=("EMAIL_ADDRESS",)), Policy(threshold=.9)])
def test_preview_only(policy):
    assert not policy.permits_indexing()

def test_cleanup(tmp_path, monkeypatch):
    import os
    from data_loader import expire_staged_chunks
    monkeypatch.chdir(tmp_path)
    expired, active = uuid.uuid4(), uuid.uuid4()
    stage("masked old", expired)
    stage("masked new", active)
    folder = tmp_path / ".private-chunks"
    os.utime(folder / str(expired), (1, 1))
    expire_staged_chunks()
    assert sorted(p.name for p in folder.iterdir()) == [str(active)]

def test_encrypted_pdf():
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.encrypt("synthetic")
    buf = BytesIO()
    writer.write(buf)
    with pytest.raises(ValueError, match="unreadable PDF"):
        extract(buf.getvalue())

def test_indian_phone_groups():
    value = "+91 987 654 3210"
    assert value not in protect("Mobile " + value)[0]

@pytest.mark.parametrize("text,expected", [
    ("Indian passport K7654321 was presented.", "[IN_PASSPORT_NUMBER]"),
    ("Bank account 321098765432 was closed.", "[BANK_ACCOUNT]"),
])
def test_identifier_category_precedence(text, expected):
    assert expected in protect(text)[0]
