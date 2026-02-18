"""
Universal Code Retriever.
Semantic search over any indexed codebase using ChromaDB.
Follows the same patterns as DotNetCodeRetriever but language-agnostic.
"""

# ✅ Patch sqlite3 for compatibility
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Optional
from helpers.logging import setup_logging

logger = setup_logging()


class UniversalCodeRetriever:
    """
    RAG retrieval for any codebase using ChromaDB.
    
    Features:
    - Persistent vector storage
    - Semantic search
    - Metadata filtering (by language, file_type, module)
    - Automatic reindexing detection
    - Language-aware collection naming
    
    This is the universal equivalent of DotNetCodeRetriever.
    Each project/language gets its own ChromaDB collection.
    """
    
    def __init__(
        self,
        persist_path: str,
        collection_name: str = "universal_code",
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k: int = 10
    ):
        """
        Initialize retriever.
        
        Args:
            persist_path: Path to ChromaDB storage folder
            collection_name: Name of collection (unique per project)
            embedding_model: Sentence transformer model name
            top_k: Number of results to retrieve
        """
        self.top_k = top_k
        self.collection_name = collection_name
        
        logger.info(f"📦 Initializing ChromaDB at: {persist_path}")
        
        # Create persistent client
        self.client = chromadb.PersistentClient(path=persist_path)
        
        # Setup embedding function (same as indexer)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn
        )
        
        doc_count = self.collection.count()
        logger.info(f"✅ Collection ready: {collection_name} ({doc_count} documents)")
    
    def is_indexed(self) -> bool:
        """
        Check if collection has documents.
        
        Returns:
            True if collection is not empty
        """
        return self.collection.count() > 0
    
    def index_documents(self, documents: List[Dict]):
        """
        Index documents into ChromaDB.
        
        Each document should have:
        - chunk_text: The code/text content
        - metadata: Dictionary of metadata
        
        Args:
            documents: List of {chunk_text, metadata} dicts
        """
        if self.is_indexed():
            logger.warning("⚠️  Collection already indexed. Skipping re-indexing.")
            logger.warning("    Use clear_collection() first to force re-index.")
            return
        
        logger.info(f"📝 Indexing {len(documents)} code chunks...")
        
        texts = []
        ids = []
        metadatas = []
        
        for doc in documents:
            chunk_text = doc["chunk_text"]
            metadata = doc["metadata"]
            
            # Generate unique ID
            doc_id = (
                f"{metadata['file_path']}_"
                f"{metadata['chunk_index']}_"
                f"{metadata['chunk_hash']}"
            )
            
            # Ensure all metadata values are strings (ChromaDB requirement)
            clean_metadata = {k: str(v) for k, v in metadata.items()}
            
            texts.append(chunk_text)
            ids.append(doc_id)
            metadatas.append(clean_metadata)
        
        # Batch add to ChromaDB
        batch_size = 500
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]
            batch_metas = metadatas[i:i+batch_size]
            
            self.collection.add(
                documents=batch_texts,
                ids=batch_ids,
                metadatas=batch_metas
            )
            
            batch_num = (i // batch_size) + 1
            logger.info(f"   ✔ Indexed batch {batch_num}/{total_batches}")
        
        logger.info(f"✅ Indexing complete: {len(texts)} chunks")
    
    def query(
        self,
        query_text: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Semantic search over codebase.
        
        Args:
            query_text: User question/query
            top_k: Number of results (default: self.top_k)
            filter_metadata: Optional ChromaDB where filter
                Example: {"file_type": "py"} or {"language": "python"}
        
        Returns:
            List of matches with structure:
            [
                {
                    "chunk_text": "...",
                    "metadata": {...},
                    "score": 0.85
                },
                ...
            ]
        """
        k = top_k or self.top_k
        
        logger.debug(f"🔍 Searching for: {query_text[:100]}...")
        
        # Query ChromaDB
        results = self.collection.query(
            query_texts=[query_text],
            n_results=k,
            where=filter_metadata
        )
        
        # Format results
        matches = []
        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            matches.append({
                "chunk_text": doc,
                "metadata": meta,
                "score": 1 - distance  # Convert distance to similarity score
            })
        
        logger.debug(f"✅ Found {len(matches)} matches")
        
        return matches
    
    def clear_collection(self):
        """
        Delete all documents from collection.
        Use this to force re-indexing.
        """
        logger.warning("🗑️  Clearing collection...")
        
        try:
            self.client.delete_collection(self.collection_name)
            logger.info("   ✔ Collection deleted")
        except Exception as e:
            logger.warning(f"   ⚠️  Collection may not exist: {e}")
        
        # Recreate empty collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn
        )
        
        logger.info("✅ Collection cleared and recreated")
    
    def get_stats(self) -> Dict:
        """
        Get collection statistics.
        
        Returns:
            Dictionary with stats
        """
        count = self.collection.count()
        
        # Sample a document to get metadata fields
        sample = None
        if count > 0:
            sample_results = self.collection.get(limit=1)
            if sample_results["metadatas"]:
                sample = sample_results["metadatas"][0]
        
        return {
            "total_chunks": count,
            "collection_name": self.collection_name,
            "sample_metadata": sample
        }