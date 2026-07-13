from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import EMBEDDING_MODEL, MODEL_NAME, VECTORSTORE_DIR
from database.store import RAGDatabase


SYSTEM_PROMPT = """You are a careful RAG assistant. Answer only from the supplied context.
If the answer is not in the context, say you do not know. Cite source filenames in the answer.
"""


class RAGPipeline:
    def __init__(self, db: RAGDatabase | None = None) -> None:
        self.db = db or RAGDatabase()
        self._embeddings: OpenAIEmbeddings | None = None
        self._llm: ChatOpenAI | None = None
        self.vectorstore_path = Path(VECTORSTORE_DIR)

    @property
    def embeddings(self) -> OpenAIEmbeddings:
        if self._embeddings is None:
            self._embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        return self._embeddings

    @property
    def llm(self) -> ChatOpenAI:
        if self._llm is None:
            self._llm = ChatOpenAI(model=MODEL_NAME, temperature=0)
        return self._llm

    def load_vectorstore(self) -> FAISS | None:
        if not self.vectorstore_path.exists():
            return None
        return FAISS.load_local(
            str(self.vectorstore_path), self.embeddings, allow_dangerous_deserialization=True
        )

    def ingest_files(self, files: list[Any]) -> int:
        docs = []
        upload_dir = Path("uploads")
        upload_dir.mkdir(exist_ok=True)
        for file in files:
            path = upload_dir / file.name
            path.write_bytes(file.getbuffer())
            loader = PyPDFLoader(str(path)) if path.suffix.lower() == ".pdf" else TextLoader(str(path), encoding="utf-8")
            loaded = loader.load()
            for doc in loaded:
                doc.metadata["source"] = file.name
            docs.extend(loaded)

        splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
        chunks = splitter.split_documents(docs)
        if not chunks:
            return 0

        existing = self.load_vectorstore()
        if existing:
            existing.add_documents(chunks)
            vectorstore = existing
        else:
            vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.vectorstore_path.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(self.vectorstore_path))

        for name in {doc.metadata.get("source", "unknown") for doc in chunks}:
            self.db.add_document(name, sum(1 for doc in chunks if doc.metadata.get("source") == name))
        return len(chunks)

    def answer(self, question: str, k: int = 4) -> dict[str, Any]:
        vectorstore = self.load_vectorstore()
        if vectorstore is None:
            raise RuntimeError("No vector store found. Upload documents first.")

        start = time.perf_counter()
        docs = vectorstore.similarity_search(question, k=k)
        contexts = [doc.page_content for doc in docs]
        sources = [doc.metadata.get("source", "unknown") for doc in docs]
        context_block = "\n\n".join(f"SOURCE: {src}\n{ctx}" for src, ctx in zip(sources, contexts))
        messages = [
            ("system", SYSTEM_PROMPT),
            ("human", f"Question: {question}\n\nContext:\n{context_block}"),
        ]
        response = self.llm.invoke(messages)
        latency_ms = (time.perf_counter() - start) * 1000
        usage = getattr(response, "usage_metadata", {}) or {}
        prompt_tokens = int(usage.get("input_tokens", 0) or 0)
        completion_tokens = int(usage.get("output_tokens", 0) or 0)
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
        result = {
            "question": question,
            "answer": str(response.content),
            "contexts": contexts,
            "sources": sources,
            "latency_ms": round(latency_ms, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": self.estimate_cost(prompt_tokens, completion_tokens),
        }
        result["query_id"] = self.db.add_query(result)
        return result

    @staticmethod
    def estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
        return round((prompt_tokens / 1_000_000 * 0.4) + (completion_tokens / 1_000_000 * 1.6), 6)


def lexical_score(a: str, b: str) -> float:
    tokens_a = {t.lower().strip(".,!?;:()[]{}") for t in a.split() if len(t) > 3}
    tokens_b = {t.lower().strip(".,!?;:()[]{}") for t in b.split() if len(t) > 3}
    if not tokens_a or not tokens_b:
        return 0.0
    return round(len(tokens_a & tokens_b) / math.sqrt(len(tokens_a) * len(tokens_b)), 3)


def heuristic_evaluate(question: str, answer: str, contexts: list[str]) -> dict[str, float]:
    joined = "\n".join(contexts)
    scores = {
        "faithfulness": lexical_score(answer, joined),
        "context_relevance": lexical_score(question, joined),
        "answer_relevance": lexical_score(question, answer),
        "context_precision": sum(1 for c in contexts if lexical_score(question, c) > 0) / max(len(contexts), 1),
    }
    return {k: round(min(max(v, 0), 1), 3) for k, v in scores.items()}
