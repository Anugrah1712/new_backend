"""Approved embedding model policy."""

from functools import lru_cache

APPROVED_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

APPROVED_ALIASES = frozenset({
    APPROVED_EMBEDDING_MODEL,
    "all-MiniLM-L6-v2",
})


def validate_embedding_model(value):
    if not isinstance(value, str):
        raise ValueError("Invalid embedding model configuration.")

    if value not in APPROVED_ALIASES:
        raise ValueError(
            "The requested embedding model is not permitted."
        )

    return APPROVED_EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embeddings():
    """Load the fixed embedding model for ingestion and retrieval."""
    from langchain_community.embeddings import SentenceTransformerEmbeddings

    return SentenceTransformerEmbeddings(
        model_name=APPROVED_EMBEDDING_MODEL,
        model_kwargs={"trust_remote_code": False},
    )
