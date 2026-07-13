from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from database.store import RAGDatabase
from rag_pipeline import RAGPipeline, heuristic_evaluate

st.set_page_config(page_title="RAG Evals & Observability", page_icon="📊", layout="wide")
st.title("📊 End-to-End RAG Evals & Observability")
st.caption("Upload knowledge, ask questions, evaluate answers, and monitor production quality signals.")

if "db" not in st.session_state:
    st.session_state.db = RAGDatabase()
if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline(st.session_state.db)

db: RAGDatabase = st.session_state.db
pipeline: RAGPipeline = st.session_state.pipeline

page = st.sidebar.radio("Navigate", ["Ingest", "Ask", "Evaluate", "Observability", "How it works"])
st.sidebar.info("Set OPENAI_API_KEY in .env before ingestion or question answering.")

if page == "Ingest":
    st.header("1) Document ingestion")
    files = st.file_uploader("Upload PDFs or text files", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if st.button("Build / update vector index", disabled=not files):
        with st.spinner("Chunking documents and creating embeddings..."):
            chunks = pipeline.ingest_files(files)
        st.success(f"Indexed {chunks} chunks.")
    docs = pd.DataFrame(db.table("SELECT * FROM documents ORDER BY id DESC"))
    if not docs.empty:
        st.subheader("Indexed document history")
        st.dataframe(docs, use_container_width=True)

elif page == "Ask":
    st.header("2) RAG playground")
    question = st.text_area("Question", placeholder="What does the uploaded policy say about refunds?")
    k = st.slider("Retrieved chunks", 1, 10, 4)
    if st.button("Ask", disabled=not question.strip()):
        with st.spinner("Retrieving context and generating answer..."):
            result = pipeline.answer(question.strip(), k=k)
        st.success(f"Query logged as #{result['query_id']} in {result['latency_ms']} ms")
        st.markdown("### Answer")
        st.write(result["answer"])
        st.markdown("### Retrieved context")
        for i, (source, context) in enumerate(zip(result["sources"], result["contexts"]), start=1):
            with st.expander(f"Chunk {i}: {source}"):
                st.write(context)

elif page == "Evaluate":
    st.header("3) Evaluation lab")
    queries = db.table("SELECT * FROM queries ORDER BY id DESC LIMIT 100")
    if not queries:
        st.warning("Ask at least one question first.")
    else:
        options = {f"#{row['id']} - {row['question'][:80]}": row for row in queries}
        selected = st.selectbox("Choose a logged query", list(options))
        row = options[selected]
        contexts = json.loads(row["contexts"])
        st.write("**Answer:**", row["answer"])
        if st.button("Run heuristic eval"):
            scores = heuristic_evaluate(row["question"], row["answer"], contexts)
            db.add_evaluation(row["id"], scores, "Heuristic lexical baseline; replace with LLM-as-judge or RAGAS for formal evals.")
            st.success("Evaluation saved.")
            st.json(scores)
        evals = pd.DataFrame(db.table("SELECT * FROM evaluations ORDER BY id DESC LIMIT 100"))
        if not evals.empty:
            st.subheader("Recent evaluation results")
            st.dataframe(evals, use_container_width=True)

elif page == "Observability":
    st.header("4) Production observability")
    queries = pd.DataFrame(db.table("SELECT * FROM queries ORDER BY id DESC LIMIT 500"))
    evals = pd.DataFrame(db.table("SELECT * FROM evaluations ORDER BY id DESC LIMIT 500"))
    if queries.empty:
        st.warning("No telemetry yet. Ask questions to populate this dashboard.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Queries", len(queries))
        c2.metric("Avg latency", f"{queries['latency_ms'].mean():.0f} ms")
        c3.metric("Total tokens", f"{int(queries['total_tokens'].sum()):,}")
        c4.metric("Est. cost", f"${queries['estimated_cost_usd'].sum():.4f}")
        st.plotly_chart(px.line(queries.sort_values("id"), x="id", y="latency_ms", title="Latency by query"), use_container_width=True)
        st.plotly_chart(px.bar(queries.sort_values("id"), x="id", y="total_tokens", title="Token usage by query"), use_container_width=True)
        if not evals.empty:
            st.plotly_chart(px.line(evals.sort_values("id"), x="id", y="overall_score", title="Evaluation quality over time"), use_container_width=True)
        st.subheader("Raw query telemetry")
        st.dataframe(queries, use_container_width=True)

else:
    st.header("Architecture and operating guide")
    st.markdown(
        """
        **Flow:** upload files → split into chunks → embed with OpenAI → store vectors in FAISS → retrieve top-k chunks → generate grounded answer → log traces to SQLite → evaluate and monitor.

        **Evaluation signals:**
        - Faithfulness: answer overlap with retrieved context.
        - Context relevance: retrieved context overlap with the user question.
        - Answer relevance: answer overlap with the user question.
        - Context precision: share of retrieved chunks with non-zero query overlap.

        **Observability signals:** latency, token usage, estimated cost, retrieved sources, answer text, context payloads, and quality scores.

        **Production upgrades:** add auth, background ingestion jobs, PII redaction, RAGAS/LLM-as-judge evals, LangSmith or Phoenix tracing, CI regression datasets, and managed vector storage.
        """
    )
