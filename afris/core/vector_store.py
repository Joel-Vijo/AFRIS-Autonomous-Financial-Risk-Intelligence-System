"""
Vector Store abstraction supporting ChromaDB and FAISS.
Used by Risk Scoring Agent and Report Generation Agent for RAG.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, Optional, List, Dict, Union

import structlog

from core.config import settings

log = structlog.get_logger(__name__)


def get_embeddings():
    """Return the correct embedding model based on LLM provider."""
    provider = settings.llm_provider.lower()
    if provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2", google_api_key=settings.google_api_key)
    elif provider == "huggingface":
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=settings.huggingface_embedding_model)
    elif provider == "anthropic":
        # Anthropic doesn't have an embedding API, so we fall back to a local model
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    elif provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=settings.ollama_model, base_url=settings.ollama_base_url)
    else:  # openai
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(api_key=settings.openai_api_key)


class VectorStoreProtocol(Protocol):
    def similarity_search(self, query: str, k: int = 5) -> list[dict]:
        ...

    def add_documents(self, texts: List[str], metadatas: Optional[List[Dict]] = None) -> None:
        ...


class ChromaVectorStore:
    """ChromaDB-backed vector store (recommended for development)."""

    def __init__(self):
        import chromadb
        from langchain_chroma import Chroma

        self._embeddings = get_embeddings()
        self._client = chromadb.HttpClient(
            host=settings.chroma_host, port=settings.chroma_port
        )
        self._store = Chroma(
            client=self._client,
            collection_name=settings.chroma_collection,
            embedding_function=self._embeddings,
        )

    def similarity_search(self, query: str, k: int = 5) -> list[dict]:
        docs = self._store.similarity_search_with_score(query, k=k)
        return [
            {"content": doc.page_content, "metadata": doc.metadata, "score": score}
            for doc, score in docs
        ]

    def add_documents(self, texts: List[str], metadatas: Optional[List[Dict]] = None) -> None:
        from langchain_core.documents import Document
        docs = [
            Document(page_content=t, metadata=m or {})
            for t, m in zip(texts, metadatas or [{}] * len(texts))
        ]
        self._store.add_documents(docs)
        log.info("Added documents to ChromaDB", count=len(docs))


class FAISSVectorStore:
    """FAISS-backed vector store (good for offline/air-gapped environments)."""

    def __init__(self):
        from langchain_community.vectorstores import FAISS

        self._embeddings = get_embeddings()
        self._index_path = Path(settings.faiss_index_path)

        if self._index_path.exists():
            self._store = FAISS.load_local(
                str(self._index_path),
                self._embeddings,
                allow_dangerous_deserialization=True,
            )
            log.info("Loaded existing FAISS index", path=str(self._index_path))
        else:
            self._store = None
            log.warning("No FAISS index found — add documents first", path=str(self._index_path))

    def similarity_search(self, query: str, k: int = 5) -> list[dict]:
        if self._store is None:
            log.warning("FAISS store is empty, returning no results")
            return []
        docs = self._store.similarity_search_with_score(query, k=k)
        return [
            {"content": doc.page_content, "metadata": doc.metadata, "score": float(score)}
            for doc, score in docs
        ]

    def add_documents(self, texts: List[str], metadatas: Optional[List[Dict]] = None) -> None:
        from langchain_community.vectorstores import FAISS
        from langchain_core.documents import Document

        docs = [
            Document(page_content=t, metadata=m or {})
            for t, m in zip(texts, metadatas or [{}] * len(texts))
        ]
        if self._store is None:
            self._store = FAISS.from_documents(docs, self._embeddings)
        else:
            self._store.add_documents(docs)

        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        self._store.save_local(str(self._index_path))
        log.info("Saved FAISS index", path=str(self._index_path), count=len(docs))


def get_vector_store() -> Union[ChromaVectorStore, FAISSVectorStore]:
    """Factory: returns configured vector store backend."""
    vtype = settings.vector_store_type.lower()
    if vtype == "chroma":
        return ChromaVectorStore()
    elif vtype == "faiss":
        return FAISSVectorStore()
    else:
        raise ValueError(f"Unknown vector store type: {vtype}")
