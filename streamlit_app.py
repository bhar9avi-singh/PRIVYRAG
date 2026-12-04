import asyncio
from collections import Counter
import uuid
from streamlit import config
from data_loader import extract, stage
from masking import Policy, protect
from detection import analyzer, categories
import time

import streamlit as st
import inngest
from dotenv import load_dotenv
import os
import requests

load_dotenv()

st.set_page_config(page_title="PRIVYRAG", page_icon="📄", layout="centered")


@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(app_id="privyrag", is_production=False)


async def send_rag_query_event(question: str, top_k: int) -> str:
    client = get_inngest_client()
    result = await client.send(
        inngest.Event(
            name="rag/query_pdf_ai",
            data={
                "question": protect(question)[0],
                "top_k": top_k,
            },
        )
    )

    return result[0]


def _inngest_api_base() -> str:
    # Local dev server default; configurable via env
    return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")


def fetch_runs(event_id: str) -> list[dict]:
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    resp = requests.get(url, timeout=5)
    resp.raise_for_status()
    data = resp.json()
    return data.get("data", [])


def wait_for_run_output(event_id: str, timeout_s: float = 120.0, poll_interval_s: float = 0.5) -> dict:
    start = time.time()
    last_status = None
    while True:
        runs = fetch_runs(event_id)
        if runs:
            run = runs[0]
            status = run.get("status")
            last_status = status or last_status
            if status in ("Completed", "Succeeded", "Success", "Finished"):
                return run.get("output") or {}
            if status in ("Failed", "Cancelled"):
                raise RuntimeError(f"Function run {status}")
        if time.time() - start > timeout_s:
            raise TimeoutError(f"Timed out waiting for run output (last status: {last_status})")
        time.sleep(poll_interval_s)


st.title("PRIVYRAG")
st.header("Privacy & Security Center")
try:
    supported = categories()
except Exception:
    st.error("Privacy engine unavailable. Install the English model before processing documents.")
    st.stop()
detect = st.checkbox("Enable PII detection", True)
mask = st.checkbox("Enable automatic masking", True)
confirmed = mask or st.checkbox("I confirm local preview with masking disabled")
selected = st.multiselect("PII categories", supported, supported)
strategy = st.selectbox("Masking strategy", ["Entity", "Full", "Partial"])
threshold = st.slider("Minimum confidence", 0.05, 1.0, 0.4, 0.05)
policy = Policy(detect, mask, strategy, tuple(selected), threshold)
reports = st.session_state.setdefault("reports", {})
uploaded = st.file_uploader("Choose a PDF", type=["pdf"])
preview = st.checkbox("Show original text and detected spans on this screen") if (os.getenv("PRIVYRAG_LOCAL_PREVIEW") == "1" and config.get_option("server.address") in {"127.0.0.1", "::1", "localhost"}) else False
if not policy.permits_indexing():
    st.info("These settings allow local inspection only.")
if uploaded and st.button("Scan document", disabled=not confirmed):
    report = dict(name=uploaded.name, scan="Failed", counts={}, masked=0, processing="Local only")
    reports[uploaded.file_id] = report
    try:
        original = extract(uploaded.getvalue())
        masked, counts, total = protect(original, policy)
        report.update(scan="Scanned" if detect else "Detection disabled", counts=counts, masked=total)
        if preview:
            st.text(original)
            if detect and selected:
                for hit in analyzer().analyze(text=original, language="en", entities=selected, score_threshold=threshold):
                    st.text(f"{hit.entity_type} · {original[hit.start:hit.end]}")
        if mask and detect and selected and (preview or policy.permits_indexing()):
            st.text(masked)
        if policy.permits_indexing():
            source = uuid.uuid4()
            stage(masked, source)
            event = asyncio.run(get_inngest_client().send(inngest.Event(
                name="rag/ingest_pdf", data={"source_id": str(source)})))
            report.update(processing="Queued", event=event[0], source=str(source))
    except Exception:
        report["processing"] = "Failed"
        st.error("Processing failed. Check the PDF, privacy model and local services.")

distribution = Counter()
scanned = affected = masked_total = 0
for report in reports.values():
    distribution.update(report["counts"])
    scanned += report["scan"] == "Scanned"
    affected += bool(report["counts"])
    masked_total += report["masked"]
    if "event" in report and report["processing"] not in {"Completed", "Succeeded", "Success", "Finished", "Failed", "Cancelled"}:
        try:
            runs = fetch_runs(report["event"])
            if runs:
                report["processing"] = runs[0].get("status") or "Queued"
                if report["processing"] in ("Running", "Scheduled"):
                    report["processing"] = "Queued"
        except requests.RequestException:
            pass
st.subheader("Session statistics")
for column, label, value in zip(st.columns(4), ["Scanned", "Detected", "Masked", "With PII"],
                                 [scanned, sum(distribution.values()), masked_total, affected]):
    column.metric(label, value)
groups = {"PERSON":"Names", "EMAIL":"Emails", "PHONE":"Phone numbers", "AADHAAR":"Aadhaar",
          "PAN":"PAN", "BANK_ACCOUNT":"Bank details", "US_BANK_NUMBER":"Bank details"}
chart = dict.fromkeys([*groups.values(), "Other identifiers"], 0)
for label, value in distribution.items():
    chart[groups.get(label, "Other identifiers")] += value
st.bar_chart([{"Category": k, "Count": v} for k, v in chart.items()], x="Category", y="Count", horizontal=True)
st.subheader("Document security reports")
st.button("Refresh status")
for report in reports.values():
    with st.expander(report["name"]):
        st.write(report["scan"], report["processing"])
        st.write("Detected", sum(report["counts"].values()), "Masked", report["masked"])
        st.json(report["counts"])
        if "source" in report:
            st.caption(report["source"])
st.header("Ask a question about your PDFs")

with st.form("rag_query_form"):
    question = st.text_input("Your question", max_chars=4000)
    top_k = st.number_input("How many chunks to retrieve", min_value=1, max_value=20, value=5, step=1)
    submitted = st.form_submit_button("Ask")

    if submitted and question.strip():
        with st.spinner("Sending event and generating answer..."):
            # Fire-and-forget event to Inngest for observability/workflow
            try:
                event_id = asyncio.run(send_rag_query_event(question.strip(), int(top_k)))
                output = wait_for_run_output(event_id)
            except Exception:
                st.error("Query failed. Check the local workflow service and worker configuration.")
                st.stop()
            answer = output.get("answer", "")
            sources = output.get("sources", [])

        st.subheader("Answer")
        st.write(answer or "(No answer)")
        if sources:
            st.caption("Sources")
            for s in sources:
                st.write(f"- {s}")

