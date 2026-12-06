# PRIVYRAG

PRIVYRAG extends the public techwithtim/ProductionGradeRAGPythonApp PDF question-answering application. Streamlit scans documents locally with Microsoft Presidio before Inngest coordinates embedding and storage. The Privacy & Security Center shows statistics, category distribution and per-upload status for the current browser session.

```mermaid
flowchart TD
    Upload --> Validation --> PDFReader --> Analyzer --> Anonymizer
    Anonymizer --> SentenceSplitter --> MaskedStaging --> Inngest
    Inngest --> Embeddings --> Qdrant
    Question --> QueryMasking --> QueryWorkflow --> Retrieval
    Qdrant --> Retrieval --> GPT4oMini --> Answer
```

## Run locally

Install uv, Docker and Node.js. From this directory run the following in separate terminals as needed. The UI and worker must use the same working directory and OS account.

```sh
uv sync --locked
docker run --rm -p 127.0.0.1:6333:6333 -v privyrag_vectors:/qdrant/storage qdrant/qdrant:v1.15.1
uv run uvicorn main:app --host 127.0.0.1 --port 8000
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest
uv run streamlit run streamlit_app.py --server.address 127.0.0.1 --server.maxUploadSize 10
```

Choose an LLM provider (see below) and set its API key in the environment of the worker or in a private, ignored .env file. Keep service URLs and debug logging under administrator control. INNGEST_API_BASE sets the UI's run-status API. Upload a text-based English PDF, select Scan document, refresh its processing status, then ask a question. Sources use the opaque document ID shown in the report.

LLM providers

PRIVYRAG supports two providers through a single switch in provider_config.py. Masking happens before any text reaches either provider.

Setting	Gemini (free tier)	OpenAI (default)
PRIVYRAG_PROVIDER	gemini	unset or openai
API key	GEMINI_API_KEY	OPENAI_API_KEY
Chat model	gemini-flash-lite-latest	gpt-4o-mini
Embedding model	gemini-embedding-001	text-embedding-3-large
Qdrant collection	privyrag_gemini_embedding_001_v1	privyrag_masked_v1

Gemini is reached through Google's OpenAI-compatible endpoint, so the same client code serves both providers. Each provider uses its own Qdrant collection because vectors from different embedding models are not compatible. Re-ingest your PDFs if you switch providers.

## Detection and release settings

The default confidence threshold is 0.4. The English spaCy model and Presidio recognizers run locally. Custom rules use the Aadhaar checksum, PAN format, Indian mobile prefixes and contextual passport and bank-account patterns. Some US identifiers also require context. Recognition errors are possible, particularly with OCR errors, unusual names, unlabelled numbers and other languages. Image-only PDFs require prior local text extraction.

Full masking replaces each finding with [REDACTED]. Entity masking preserves its category. Partial masking preserves identifying fragments and is restricted to local preview. Disabling detection or automatic masking, narrowing the category list or raising the threshold also restricts processing to local inspection. Enable PRIVYRAG_LOCAL_PREVIEW=1 only for a trusted loopback-only session to see originals and matched spans.

PDF bytes and original text are processed in memory. The parser uses a separate process with private pipes, a CPU limit, a wall-clock timeout and suppressed diagnostics. Linux also enforces an address-space limit. The local preview requires a loopback Streamlit bind address. The worker reads masked chunks from the owner-only .private-chunks directory by UUID. Successful upsert removes staging data. Failed or abandoned jobs can leave masked staging files. The worker sweeps abandoned masked files hourly and expires them after seven days. Re-upload expired jobs. Only the document UUID and final count enter the ingestion workflow history. Workflow history and vectors contain derived text. Treat them as sensitive even after masking. Use the fresh privyrag_masked_v1 collection and re-ingest original PDFs to migrate existing data.

## Verification and deployment scope

Run the regression suite with `uv run pytest -q`. It uses synthetic PDFs, in-memory Qdrant and test doubles for paid APIs. Validate detection recall on representative documents before using real records. This local configuration assumes trusted event producers and private services. A shared deployment also needs authentication, tenant-specific retrieval, restricted workflow access, PDF parser resource isolation, and a defined retention policy.
