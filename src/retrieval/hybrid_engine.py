# Desenvolvido por L. A. Leandro Sao Jose dos Campos - SP - 27/05/2026

import os
import logging
import re
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


RECIPROCAL_K = 60


_STF_AVAILABLE = False
try:
    from sentence_transformers import SentenceTransformer as _STF

    _STF_AVAILABLE = True
except Exception:
    logger.warning(
        "sentence-transformers/torch não disponível. Usando fallback de embeddings baseado em TF-IDF."
    )


class _DummyEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}

    def _tokenize(self, texts: list[str]) -> list[dict[str, float]]:
        docs_tokens: list[dict[str, float]] = []
        all_tokens: list[list[str]] = []
        for text in texts:
            tokens = re.findall(r"\w+", text.lower())
            all_tokens.append(tokens)
            for t in tokens:
                if t not in self._vocab:
                    self._vocab[t] = len(self._vocab)
        for tokens in all_tokens:
            tf: dict[str, float] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            max_tf = max(tf.values()) if tf else 1
            docs_tokens.append({t: c / max_tf for t, c in tf.items()})
        num_docs = len(texts)
        for tokens in all_tokens:
            for t in set(tokens):
                self._idf[t] = self._idf.get(t, 0) + 1
        self._idf = {t: np.log(num_docs / max(cnt, 1)) + 1 for t, cnt in self._idf.items()}
        return docs_tokens

    def encode(
        self,
        texts: list[str] | str,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        doc_vectors = self._tokenize(texts)
        emb_list: list[np.ndarray] = []
        for dv in doc_vectors:
            vec = np.zeros(self.dim, dtype=np.float32)
            for token, tf_val in dv.items():
                if token in self._vocab:
                    idx = self._vocab[token] % self.dim
                    idf_val = self._idf.get(token, 1.0)
                    vec[idx] += tf_val * idf_val
            if normalize_embeddings and np.linalg.norm(vec) > 0:
                vec = vec / np.linalg.norm(vec)
            emb_list.append(vec)
        return np.array(emb_list)


class HybridSearchEngine:
    def __init__(
        self,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        persist_dir: str = "./chroma_db",
        collection_name: str = "corporate_docs",
    ):
        if _STF_AVAILABLE:
            self.embedding_model: Any = _STF(embedding_model_name)
        else:
            logger.info("Usando modelo de embedding TF-IDF fallback (dummy).")
            self.embedding_model = _DummyEmbedder()
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.chroma_client: chromadb.PersistentClient | None = None
        self.collection: chromadb.Collection | None = None
        self._bm25_index: BM25Okapi | None = None
        self._bm25_corpus: list[str] = []
        self._bm25_metadata: list[dict[str, Any]] = []
        self._all_chunks: list[dict[str, Any]] = []

    @property
    def is_indexed(self) -> bool:
        return self.collection is not None and self._bm25_index is not None

    def index_chunks(self, chunks: list[dict[str, Any]]) -> None:
        self._all_chunks = chunks
        texts = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        ids = [c["id"] for c in chunks]

        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)

        self.chroma_client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        try:
            self.collection = self.chroma_client.get_collection(self.collection_name)
            logger.info(
                "Coleção existente encontrada. Reconstruindo índices..."
            )
            self.collection.delete(ids=self.collection.get()["ids"])
        except (ValueError, chromadb.errors.NotFoundError):
            self.collection = self.chroma_client.create_collection(
                self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        logger.info(
            f"Gerando embeddings para {len(texts)} chunks..."
        )
        embeddings = self.embedding_model.encode(
            texts, show_progress_bar=True, normalize_embeddings=True
        ).tolist()

        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids,
        )

        tokenized_corpus = [text.lower().split() for text in texts]
        self._bm25_index = BM25Okapi(tokenized_corpus)
        self._bm25_corpus = texts
        self._bm25_metadata = metadatas

        logger.info(
            f"Indexação concluída: {len(ids)} chunks no ChromaDB + BM25"
        )

    def vector_search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        if self.collection is None:
            raise RuntimeError("ChromaDB não foi inicializado. Execute index_chunks primeiro.")
        raw_embedding = self.embedding_model.encode(
            query, normalize_embeddings=True
        )
        if raw_embedding.ndim == 1:
            query_embedding = raw_embedding.tolist()
        else:
            query_embedding = raw_embedding[0].tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        hits: list[dict[str, Any]] = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                hits.append({
                    "id": doc_id,
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": 1.0 - results["distances"][0][i],
                    "source": "vector",
                })
        return hits

    def bm25_search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        if self._bm25_index is None:
            raise RuntimeError("BM25 não foi inicializado. Execute index_chunks primeiro.")
        tokenized_query = query.lower().split()
        scores = self._bm25_index.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        hits: list[dict[str, Any]] = []
        for idx in top_indices:
            if scores[idx] > 0:
                hits.append({
                    "id": self._all_chunks[idx]["id"],
                    "text": self._bm25_corpus[idx],
                    "metadata": self._bm25_metadata[idx],
                    "score": float(scores[idx]),
                    "source": "bm25",
                })
        return hits

    def reciprocal_rank_fusion(
        self,
        vector_results: list[dict[str, Any]],
        bm25_results: list[dict[str, Any]],
        top_k: int = 10,
        k: int = RECIPROCAL_K,
    ) -> list[dict[str, Any]]:
        rrf_scores: dict[str, float] = {}
        result_map: dict[str, dict[str, Any]] = {}

        for rank, hit in enumerate(vector_results, start=1):
            doc_id = hit["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            result_map[doc_id] = hit

        for rank, hit in enumerate(bm25_results, start=1):
            doc_id = hit["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            if doc_id not in result_map:
                result_map[doc_id] = hit

        ranked_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]
        results: list[dict[str, Any]] = []
        for doc_id in ranked_ids:
            entry = dict(result_map[doc_id])
            entry["rrf_score"] = rrf_scores[doc_id]
            results.append(entry)
        return results

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        vector_hits = self.vector_search(query, top_k=top_k * 2)
        bm25_hits = self.bm25_search(query, top_k=top_k * 2)
        fused = self.reciprocal_rank_fusion(vector_hits, bm25_hits, top_k=top_k)
        return fused

    def format_context(self, results: list[dict[str, Any]]) -> str:
        context_parts: list[str] = []
        for i, r in enumerate(results, 1):
            meta = r["metadata"]
            context_parts.append(
                f"[{i}] Fonte: {meta['source_file']} | "
                f"Seção: {meta['parent_section']} | "
                f"Sub-seção: {meta['sub_section']} | "
                f"Página: {meta['page_number']}\n"
                f"Score RRF: {r.get('rrf_score', 0):.4f}\n"
                f"{r['text']}\n"
            )
        return "\n---\n".join(context_parts)

    def clear_index(self) -> None:
        self._all_chunks = []
        self._bm25_index = None
        self._bm25_corpus = []
        self._bm25_metadata = []
        if self.chroma_client is not None:
            try:
                self.collection = self.chroma_client.get_collection(
                    self.collection_name
                )
                self.collection.delete(ids=self.collection.get()["ids"])
            except (ValueError, chromadb.errors.NotFoundError):
                pass
            self.chroma_client = None
            self.collection = None
        logger.info("Índices limpos com sucesso.")
