"""
Abstract base class for embedding services.
All embedding providers must implement this interface.
"""

from abc import ABC, abstractmethod
from typing import List


class EmbeddingService(ABC):
    """
    Abstract base for embedding services.
    Supports both batch and single-query embedding.
    """
    
    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors (each vector is a list of floats)
        """
        pass
    
    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a single query.
        
        Args:
            query: Text string to embed
            
        Returns:
            Embedding vector (list of floats)
        """
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """
        Get embedding dimension.
        
        Returns:
            Number of dimensions in embedding vectors
        """
        pass