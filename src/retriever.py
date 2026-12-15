"""
Part B: Context chunking and retrieval.

This module:
1. Splits a QuAC passage into overlapping text chunks.
2. Generates document embeddings through OllamaClient.
3. Embeds the question as a search query.
4. Ranks chunks using cosine similarity.
5. Returns the Top-K most relevant chunks.

The retrieval is performed within each example's own QuAC passage.
It does not search across unrelated QuAC examples.
"""

import numpy as np


class ContextRetriever:
    """Retrieve relevant chunks from the passage associated with a question."""

    def __init__(
        self,
        ollama_client,
        chunk_size=700,
        chunk_overlap=120,
        top_k=3,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be non-negative and smaller than chunk_size."
            )

        self.client = ollama_client
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k

        # Cache chunks and their embeddings by passage text.
        # This avoids re-embedding an identical passage for every dialogue turn.
        self._passage_cache = {}

    def split_into_chunks(self, text):
        """
        Split a passage into overlapping character-based chunks.

        Character-based splitting is deliberately kept simple and transparent.
        Overlap helps preserve information across chunk boundaries.
        """

        text = (text or "").strip()

        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            # Prefer ending at a word boundary when possible.
            if end < len(text):
                boundary = text.rfind(" ", start, end)
                if boundary > start:
                    end = boundary

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= len(text):
                break

            start = max(end - self.chunk_overlap, start + 1)

        return chunks

    @staticmethod
    def _cosine_similarity(query_vector, document_vectors):
        """Calculate cosine similarity between one query and many chunks."""

        query = np.asarray(query_vector, dtype=np.float32)
        documents = np.asarray(document_vectors, dtype=np.float32)

        if query.ndim == 1:
            query = query.reshape(1, -1)

        if documents.ndim == 1:
            documents = documents.reshape(1, -1)

        query_norm = np.linalg.norm(query, axis=1, keepdims=True)
        document_norms = np.linalg.norm(
            documents, axis=1, keepdims=True
        )

        # Avoid division by zero for any empty/zero embedding.
        query_norm = np.maximum(query_norm, 1e-12)
        document_norms = np.maximum(document_norms, 1e-12)

        normalized_query = query / query_norm
        normalized_documents = documents / document_norms

        scores = normalized_documents @ normalized_query.T
        return scores.reshape(-1)

    def _get_passage_data(self, passage):
        """Return cached chunks and embeddings, or create them once."""

        if passage in self._passage_cache:
            return self._passage_cache[passage]

        chunks = self.split_into_chunks(passage)

        if not chunks:
            return [], []

        embeddings = self.client.embed(chunks, is_query=False)

        if len(embeddings) != len(chunks):
            raise RuntimeError(
                "The number of returned embeddings does not match "
                "the number of text chunks."
            )

        cached_data = (chunks, embeddings)
        self._passage_cache[passage] = cached_data

        return cached_data

    def retrieve(self, context, question, top_k=None):
        """
        Retrieve the most relevant chunks from one QuAC context.

        Returns a list of dictionaries:
        {
            "text": retrieved chunk,
            "score": cosine similarity,
            "chunk_index": original chunk position
        }
        """

        if not context or not context.strip():
            return []

        if not question or not question.strip():
            raise ValueError("Question must not be empty.")

        chunks, document_embeddings = self._get_passage_data(context)

        if not chunks:
            return []

        query_embedding = self.client.embed(
            question,
            is_query=True,
        )

        if not query_embedding:
            raise RuntimeError("Ollama returned an empty query embedding.")

        scores = self._cosine_similarity(
            query_embedding[0],
            document_embeddings,
        )

        requested_k = self.top_k if top_k is None else top_k

        if requested_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        ranked_indices = np.argsort(scores)[::-1][:requested_k]

        results = []

        for index in ranked_indices:
            results.append({
                "text": chunks[int(index)],
                "score": float(scores[int(index)]),
                "chunk_index": int(index),
            })

        return results
