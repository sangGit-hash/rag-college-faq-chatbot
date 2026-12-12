import os
import re
import time
from pathlib import Path
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from src.data_loader import load_and_prepare_records
from src.rag_pipeline import DEFAULT_GROQ_MODELS, REFUSAL_MESSAGE, generate_grounded_answer
from src.vector_store import FaissVectorStore

load_dotenv()
DEFAULT_DATASET = Path("data/college_faq.csv")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

st.set_page_config(
    page_title="VeriRAG | Grounded Dataset Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1150px;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f766e 100%);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.3);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(20, 184, 166, 0.22);
        color: #5eead4;
        border: 1px solid rgba(94, 234, 212, 0.45);
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }
    .hero-title {
        color: #f8fafc;
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0.1rem 0 0.3rem 0;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 0.94rem;
        margin: 0;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.85rem;
        margin-bottom: 1.15rem;
    }
    .kpi-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        transition: border-color 0.2s ease;
    }
    .kpi-card:hover {
        border-color: #14b8a6;
    }
    .kpi-label {
        color: #9ca3af;
        font-size: 0.73rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        color: #f3f4f6;
        font-size: 1.02rem;
        font-weight: 600;
        margin-top: 0.2rem;
    }
    .status-pill-ok {
        display: inline-block;
        background: rgba(16, 185, 129, 0.16);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.38);
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
        margin-right: 0.4rem;
    }
    .status-pill-greet {
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        color: #7dd3fc;
        border: 1px solid rgba(125, 211, 252, 0.38);
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
        margin-right: 0.4rem;
    }
    .status-pill-warn {
        display: inline-block;
        background: rgba(245, 158, 11, 0.16);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.38);
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
        margin-right: 0.4rem;
    }
    .latency-pill {
        display: inline-block;
        background: rgba(148, 163, 184, 0.14);
        color: #cbd5e1;
        font-size: 0.74rem;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }
    .source-card {
        background: #0f172a;
        border-left: 4px solid #14b8a6;
        border-top: 1px solid #1e293b;
        border-right: 1px solid #1e293b;
        border-bottom: 1px solid #1e293b;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
    }
    .source-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        font-weight: 600;
        color: #5eead4;
        margin-bottom: 0.35rem;
    }
    .conf-track {
        background: #1e293b;
        border-radius: 999px;
        height: 6px;
        width: 100%;
        margin-bottom: 0.45rem;
        overflow: hidden;
    }
    .conf-fill {
        background: linear-gradient(90deg, #0d9488, #2dd4bf);
        height: 100%;
        border-radius: 999px;
    }
    .source-body {
        color: #e2e8f0;
        font-size: 0.88rem;
        line-height: 1.45;
    }
</style>
"""


@st.cache_resource
def get_store(model_name: str) -> FaissVectorStore:
    return FaissVectorStore(model_name=model_name)


@st.cache_data
def load_records(file_bytes: bytes, file_name: str):
    tmp = Path(".cache_uploads")
    tmp.mkdir(exist_ok=True)
    p = tmp / file_name
    p.write_bytes(file_bytes)
    return load_and_prepare_records(p)


def extract_sample_questions(records: list[dict], limit: int = 3) -> list[str]:
    extracted = []
    for r in records:
        m = re.search(r"question:\s*(.+?)(?=\s+answer:|\s*\||$)", r["text"], re.IGNORECASE)
        if m:
            q_text = m.group(1).strip()
            if q_text and q_text not in extracted:
                extracted.append(q_text)
        if len(extracted) >= limit:
            break
    return extracted


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"🔍 Verified Evidence Sources ({len(sources)} chunks retrieved)", expanded=False):
        for s in sources:
            score_pct = max(0.0, min(100.0, round(float(s["similarity_score"]) * 100, 1)))
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-header">
                        <span>📄 Row #{s['row_id']}</span>
                        <span>Semantic Match: {score_pct}% ({s['similarity_score']})</span>
                    </div>
                    <div class="conf-track">
                        <div class="conf-fill" style="width: {score_pct}%;"></div>
                    </div>
                    <div class="source-body">{s['text']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_assistant_meta(mode: str, latency_ms: int | None) -> None:
    if mode == "greeting":
        pill_html = '<span class="status-pill-greet">💬 Conversational Assistant</span>'
    elif mode == "refusal":
        pill_html = '<span class="status-pill-warn">⚠️ Out-of-Dataset Refusal</span>'
    else:
        pill_html = '<span class="status-pill-ok">✓ Grounded in Dataset</span>'
    time_html = f'<span class="latency-pill">⚡ {latency_ms} ms</span>' if latency_ms is not None else ""
    st.markdown(pill_html + time_html, unsafe_allow_html=True)


def build_chat_transcript(messages: list[dict]) -> str:
    lines = ["# VeriRAG Session Transcript\n"]
    for idx, m in enumerate(messages, 1):
        role = "User" if m["role"] == "user" else "VeriRAG Assistant"
        lines.append(f"### {idx}. {role}")
        if m.get("mode"):
            lines.append(f"- Mode: `{m['mode']}` | Latency: `{m.get('latency_ms', 0)} ms`")
        lines.append(f"\n{m['content']}\n")
    return "\n".join(lines)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### ⚙️ RAG Engine Controls")
        api_key = st.text_input(
            "Groq API Key",
            value=os.getenv("GROQ_API_KEY", ""),
            type="password",
            help="Required to call Groq inference API.",
        )
        model = st.selectbox("Inference LLM", DEFAULT_GROQ_MODELS)

        st.markdown("---")
        st.markdown("### 🎯 Retrieval Tuning")
        top_k = st.slider("Top-K Chunks", 1, 8, 4, help="Nearest records passed to the LLM.")
        min_score = st.slider(
            "Similarity Threshold",
            0.0,
            0.8,
            0.25,
            0.05,
            help="Records below this cosine similarity are filtered out.",
        )

        st.markdown("---")
        st.markdown("### 📂 Knowledge Base")
        uploaded = st.file_uploader("Upload Custom CSV / JSON", type=["csv", "json"])

        if st.session_state.get("messages"):
            st.download_button(
                "📥 Export Chat Log (.md)",
                data=build_chat_transcript(st.session_state.messages),
                file_name="verirag_chat_log.md",
                mime="text/markdown",
                use_container_width=True,
            )

        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    file_bytes = uploaded.getvalue() if uploaded else DEFAULT_DATASET.read_bytes()
    file_name = uploaded.name if uploaded else DEFAULT_DATASET.name
    records = load_records(file_bytes, file_name)
    store = get_store(EMBED_MODEL)
    store.build_index(records)

    # Hero Header
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">Intent-Routed • Zero-Hallucination RAG</div>
            <div class="hero-title">🛡️ VeriRAG — Dataset-Grounded AI Assistant</div>
            <p class="hero-sub">
                Smart intent routing for greetings + semantic FAISS retrieval & strict context-only generation with row-level citations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Live Telemetry KPI Cards
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Active Dataset</div>
                <div class="kpi-value">{file_name}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Indexed Records</div>
                <div class="kpi-value">{len(records)} rows</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Vector Index</div>
                <div class="kpi-value">FAISS (384-d MiniLM)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Guardrail Policy</div>
                <div class="kpi-value">Intent + Context-Only</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📊 Inspect Loaded Dataset Preview", expanded=False):
        preview_df = pd.DataFrame([{"Row ID": r["row_id"], "Indexed Content": r["text"]} for r in records])
        st.dataframe(preview_df, use_container_width=True, height=220)

    # Interactive Prompt Chips
    st.markdown("**Interactive Quick Prompts (Click to test):**")
    c1, c2, c3, c4 = st.columns(4)
    sample_query = None
    if c1.button("👋 Say Good Morning", use_container_width=True):
        sample_query = "Good morning!"
    if c2.button("📌 Attendance rule?", use_container_width=True):
        sample_query = "What is the minimum attendance required to sit for semester exams?"
    if c3.button("🌙 Hostel curfew?", use_container_width=True):
        sample_query = "What time do I have to be back in the hostel at night?"
    if c4.button("🚫 Out-of-scope test", use_container_width=True):
        sample_query = "Does the campus have an Olympic-size swimming pool?"

    st.markdown("---")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            if m["role"] == "assistant":
                mode = m.get("mode") or ("refusal" if m["content"].strip() == REFUSAL_MESSAGE else "grounded")
                render_assistant_meta(mode, m.get("latency_ms"))
            st.markdown(m["content"])
            if m.get("sources"):
                render_sources(m["sources"])

    # Contextual follow-up suggestions after a greeting or refusal
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        last_mode = st.session_state.messages[-1].get("mode")
        if last_mode in ("greeting", "refusal"):
            dynamic_qs = extract_sample_questions(records, limit=3)
            if dynamic_qs:
                st.caption("💡 Suggested questions from your loaded dataset:")
                scols = st.columns(len(dynamic_qs))
                for idx, dq in enumerate(dynamic_qs):
                    if scols[idx].button(f"Ask: {dq}", key=f"sug_{len(st.session_state.messages)}_{idx}", use_container_width=True):
                        sample_query = dq

    typed_q = st.chat_input("Say hi or ask a question grounded in your dataset...")
    q = sample_query or typed_q

    if q:
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)

        t0 = time.perf_counter()
        docs = store.search(q, top_k=top_k, min_score=min_score)
        try:
            res = generate_grounded_answer(q, docs, model_name=model, api_key=api_key)
        except Exception as exc:
            st.error(f"Error generating response: {exc}")
            return
        latency_ms = int((time.perf_counter() - t0) * 1000)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": res["answer"],
                "mode": res.get("mode", "grounded"),
                "sources": res["sources"],
                "latency_ms": latency_ms,
            }
        )
        st.rerun()


if __name__ == "__main__":
    main()