# RAG Evals & Observability

An end-to-end Streamlit application for Retrieval-Augmented Generation (RAG), evaluation, and observability. It lets you upload source documents, build a FAISS vector index, ask grounded questions, log traces to SQLite, run baseline evaluations, and inspect quality/cost/latency dashboards.

## What the app includes

- **Document ingestion:** PDF, Markdown, and text upload.
- **Chunking:** Recursive chunk splitting with overlap for retrieval quality.
- **Embeddings:** OpenAI `text-embedding-3-small` by default.
- **Vector search:** Local FAISS index persisted to `vectorstore/`.
- **RAG answering:** OpenAI chat model with strict context-grounded prompt.
- **Telemetry:** SQLite tables for documents, queries, contexts, sources, latency, token usage, and estimated cost.
- **Evaluation:** Heuristic lexical baseline for faithfulness, context relevance, answer relevance, and context precision.
- **Dashboard:** Streamlit pages for ingestion, Q&A, evals, observability, and architecture guidance.

## Quick start

1. Create a virtual environment and install dependencies.

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create `.env`.

   ```bash
   OPENAI_API_KEY=your_key_here
   MODEL_NAME=gpt-4.1-mini
   EMBEDDING_MODEL=text-embedding-3-small
   DB_PATH=database/rag.db
   VECTORSTORE_DIR=vectorstore
   ```

3. Start the app.

   ```bash
   streamlit run app.py
   ```

4. Upload `sample_data/company_handbook.txt` on the **Ingest** page, ask a question on **Ask**, evaluate it on **Evaluate**, and review telemetry on **Observability**.

## Detailed architecture

```text
User files -> loaders -> text chunks -> OpenAI embeddings -> FAISS index
                                                        |
Question -> similarity search -> retrieved contexts -> OpenAI chat answer
                                                        |
                             SQLite telemetry + evaluation dashboard
```

### Database schema

- `documents`: uploaded filename, chunk count, created timestamp.
- `queries`: question, answer, retrieved contexts, source filenames, latency, token usage, estimated cost.
- `evaluations`: per-query quality metrics and notes.

### Evaluation strategy

The included evaluator is intentionally local and deterministic so it can run without an additional judge model call. It computes lexical overlap-based proxies for:

- **Faithfulness:** does the answer use words from retrieved context?
- **Context relevance:** does retrieved context match the question?
- **Answer relevance:** does the answer address the question?
- **Context precision:** how many retrieved chunks appear relevant?

For production-grade evaluation, add curated golden datasets plus RAGAS or LLM-as-judge scoring for groundedness, refusal correctness, citation accuracy, toxicity, and business-specific rubric checks.

### Observability strategy

Every question stores latency, tokens, approximate cost, sources, contexts, and answer text. The dashboard turns those logs into trend charts for latency, token usage, cost, and quality. Production deployments should also add request IDs, user/session metadata, environment labels, prompt versions, model versions, error logging, and external tracing with LangSmith, OpenTelemetry, or Phoenix.

## Repository layout

```text
app.py                    # Streamlit UI
rag_pipeline.py           # Ingestion, retrieval, generation, evaluator helpers
config.py                 # Environment configuration
database/store.py         # SQLite persistence layer
sample_data/              # Example document for smoke testing
requirements.txt          # Python dependencies
```

## Safety and operations notes

- Do not upload secrets or regulated data unless your deployment is approved for it.
- Keep a versioned regression dataset for CI before changing prompts, chunking, or models.
- Monitor latency, cost, retrieval source mix, answer refusal rate, and eval-score drift.
- Use the heuristic evaluator as a smoke test, not as the only production quality gate.
