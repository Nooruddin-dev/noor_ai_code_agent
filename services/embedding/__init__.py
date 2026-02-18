"""
Embedding services package.
Provides local and API-based embedding generation.
"""

from services.embedding.base import EmbeddingService
from services.embedding.sentence_transformer import SentenceTransformerEmbedding

__all__ = [
    "EmbeddingService",
    "SentenceTransformerEmbedding"
]