"""
Sentence Transformer embedding service.
Uses local models for fast, offline embedding generation.
"""

from typing import List
from sentence_transformers import SentenceTransformer
from services.embedding.base import EmbeddingService
from helpers.logging import setup_logging

logger = setup_logging()


class SentenceTransformerEmbedding(EmbeddingService):
    """
    Local, fast embedding service using sentence-transformers.
    
    Benefits:
    - No API calls (fully offline)
    - Fast inference
    - No usage costs
    - Privacy-preserving (data stays local)
    
    Default model: all-MiniLM-L6-v2
    - Dimension: 384
    - Speed: ~2000 sentences/sec on CPU
    - Size: ~80MB
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding model.
        
        Args:
            model_name: HuggingFace model name
        """
        logger.info(f"📦 Loading embedding model: {model_name}")
        
        try:
            self.model = SentenceTransformer(model_name)
            self._dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"✅ Model loaded: {model_name} (dim={self._dimension})")
        except Exception as e:
            logger.error(f"❌ Failed to load model {model_name}: {e}")
            raise
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Batch embed multiple texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        logger.debug(f"🔢 Embedding {len(texts)} texts...")
        
        try:
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False
            )
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"❌ Embedding failed: {e}")
            raise
    
    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single query.
        
        Args:
            query: Text string
            
        Returns:
            Embedding vector
        """
        if not query:
            raise ValueError("Query cannot be empty")
        
        try:
            embedding = self.model.encode(
                [query],
                convert_to_numpy=True,
                show_progress_bar=False
            )
            return embedding[0].tolist()
        except Exception as e:
            logger.error(f"❌ Query embedding failed: {e}")
            raise
    
    @property
    def dimension(self) -> int:
        """
        Get embedding dimension.
        
        Returns:
            Number of dimensions
        """
        return self._dimension