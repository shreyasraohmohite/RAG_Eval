from __future__ import annotations

import os

try:
    from dotenv import load_dotenv
except ImportError:  # Allows lightweight local checks before dependencies are installed.
    load_dotenv = None

if load_dotenv:
    load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4.1-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
DB_PATH = os.getenv("DB_PATH", "database/rag.db")
VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR", "vectorstore")
