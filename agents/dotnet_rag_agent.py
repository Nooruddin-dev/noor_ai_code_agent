"""
.NET RAG Agent.
Orchestrates retrieval and answer generation for .NET codebase queries.
"""

from typing import TypedDict, Optional, List, Dict
from langgraph.graph import StateGraph, END
from services.llm.factory import make_llm
from tools.dotnet_code_indexer import DotNetCodeIndexer
from tools.dotnet_code_retriever import DotNetCodeRetriever
from helpers.config import load_config
from helpers.logging import setup_logging
from db.session import SessionLocal
from db.models import ChatMessage

logger = setup_logging()
cfg = load_config()


# ================================================
# STATE DEFINITION
# ================================================

class RAGState(TypedDict):
    """Agent state for .NET RAG workflow."""
    session_id: str
    user_query: str
    retrieved_chunks: Optional[List[Dict]]
    answer: Optional[str]
    needs_clarification: bool


# ================================================
# RETRIEVER SINGLETON
# ================================================

_retriever = None


def get_retriever() -> DotNetCodeRetriever:
    """
    Get or create retriever instance (singleton pattern).
    
    On first call:
    - Initializes ChromaDB connection
    - Checks if index exists
    - If not, indexes the codebase
    
    Returns:
        Initialized retriever instance
    """
    global _retriever
    
    if _retriever is None:
        rag_cfg = cfg.dotnet_rag
        
        logger.info("🔧 Initializing .NET code retriever...")
        
        # Create retriever
        _retriever = DotNetCodeRetriever(
            persist_path=rag_cfg["chroma_persist_path"],
            collection_name=rag_cfg["collection_name"],
            embedding_model=rag_cfg["embedding_model"],
            top_k=rag_cfg["top_k_chunks"]
        )
        
        # Check if indexing is needed
        if not _retriever.is_indexed():
            logger.info("📚 Vector store is empty. Indexing codebase...")
            logger.info(f"   Source: {rag_cfg['source_path']}")
            
            # Create indexer
            indexer = DotNetCodeIndexer(
                source_path=rag_cfg["source_path"],
                config=rag_cfg
            )
            
            # Index all files
            documents = indexer.index_all()
            
            # Store in vector DB
            _retriever.index_documents(documents)
            
            logger.info("✅ Indexing complete")
        else:
            logger.info("✅ Vector store already indexed")
    
    return _retriever


# ================================================
# LLM INITIALIZATION
# ================================================

llm = make_llm()


# ================================================
# GRAPH NODES
# ================================================

def node_retrieve(state: RAGState) -> RAGState:
    """
    Node 1: Retrieve relevant code chunks.
    
    Uses semantic search to find code snippets related to the query.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with retrieved_chunks
    """
    logger.info(f"🔍 Retrieving chunks for: {state['user_query'][:100]}...")
    
    try:
        retriever = get_retriever()
        chunks = retriever.query(state["user_query"])
        
        state["retrieved_chunks"] = chunks
        logger.info(f"✅ Retrieved {len(chunks)} relevant chunks")
        
        # Log top match for debugging
        if chunks:
            top_match = chunks[0]
            logger.debug(
                f"   Top match: {top_match['metadata']['file_path']} "
                f"(score: {top_match['score']:.2f})"
            )
    
    except Exception as e:
        logger.error(f"❌ Retrieval failed: {e}", exc_info=True)
        state["retrieved_chunks"] = []
    
    return state


def node_generate_answer(state: RAGState) -> RAGState:
    """
    Node 2: Generate answer using RAG context.
    
    Builds a prompt with:
    - Chat history (for context)
    - Retrieved code chunks
    - User question
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with answer
    """
    logger.info("🤖 Generating answer with LLM...")
    
    # ================================================
    # 1. Load chat history
    # ================================================
    history_messages = []
    if cfg.chat_history.get("enabled", False):
        with SessionLocal() as s:
            rows = (
                s.query(ChatMessage)
                .filter(ChatMessage.session_id == state["session_id"])
                .order_by(ChatMessage.id.desc())
                .limit(5)
                .all()
            )
            history_messages = [
                {"role": r.role, "content": r.content}
                for r in reversed(rows)
            ]
    
    # ================================================
    # 2. Build context from retrieved chunks
    # ================================================
    context_parts = []
    chunks = state.get("retrieved_chunks", [])[:5]  # Top 5 chunks
    
    for i, chunk in enumerate(chunks):
        meta = chunk["metadata"]
        text = chunk["chunk_text"][:800]  # Limit chunk size in prompt
        
        context_parts.append(
            f"**Source {i+1}:** `{meta['file_path']}`\n"
            f"**Type:** {meta['file_type']} | **Module:** {meta['module']}\n"
            f"**Symbols:** {meta.get('symbols', 'N/A')}\n\n"
            f"```\n{text}\n```\n"
        )
    
    context_text = "\n---\n".join(context_parts) if context_parts else "No relevant code found."
    
    # ================================================
    # 3. Build prompt
    # ================================================
    system_message = {
        "role": "system",
        "content": (
            "You are a senior .NET developer expert assistant.\n\n"
            "**Your task:**\n"
            "Answer the user's question about the .NET codebase using ONLY the provided code snippets below.\n\n"
            "**Rules:**\n"
            "1. Base your answer strictly on the retrieved code context\n"
            "2. If the context is insufficient to answer, say so explicitly\n"
            "3. Always mention file paths when referencing code\n"
            "4. Use markdown formatting for clarity\n"
            "5. Be concise but complete\n"
            "6. If the question requires knowledge outside the provided context, acknowledge this limitation\n"
            "7. When showing code examples, use proper syntax highlighting\n\n"
            f"**Retrieved Code Context:**\n\n{context_text}\n"
        )
    }
    
    user_message = {
        "role": "user",
        "content": state["user_query"]
    }
    
    # Combine: history + system + user
    messages = history_messages + [system_message, user_message]
    
    # ================================================
    # 4. Generate answer
    # ================================================
    try:
        answer = llm.chat(messages, temperature=0.1)
        state["answer"] = answer
        logger.info("✅ Answer generated successfully")
        logger.debug(f"   Answer length: {len(answer)} chars")
    
    except Exception as e:
        logger.error(f"❌ Answer generation failed: {e}", exc_info=True)
        state["answer"] = f"Sorry, I encountered an error: {str(e)}"
    
    return state


# ================================================
# GRAPH DEFINITION
# ================================================

graph = StateGraph(RAGState)

# Add nodes
graph.add_node("retrieve", node_retrieve)
graph.add_node("generate_answer", node_generate_answer)

# Define edges
graph.add_edge("retrieve", "generate_answer")
graph.add_edge("generate_answer", END)

# Set entry point
graph.set_entry_point("retrieve")

# Compile graph
app_graph = graph.compile()


# ================================================
# HELPER FUNCTIONS
# ================================================

def persist_message(session_id: str, role: str, content: str):
    """
    Save message to chat history database.
    
    Args:
        session_id: Session identifier
        role: Message role (user/assistant)
        content: Message content
    """
    if not cfg.chat_history["enabled"]:
        return
    
    try:
        with SessionLocal() as s:
            s.add(ChatMessage(
                session_id=session_id,
                role=role,
                content=content,
                provider=cfg.llm["provider"],
                model=cfg.llm["model"]
            ))
            s.commit()
    except Exception as e:
        logger.error(f"❌ Failed to persist message: {e}")


# ================================================
# MAIN ORCHESTRATOR
# ================================================

def run_rag_agent(session_id: str, user_query: str) -> dict:
    """
    Main orchestrator for .NET RAG agent.
    
    Workflow:
    1. Save user query to chat history
    2. Execute RAG graph (retrieve → generate)
    3. Save assistant response to chat history
    4. Return result
    
    Args:
        session_id: Session identifier
        user_query: User's question about the codebase
        
    Returns:
        Dictionary with:
        - ok: Success status
        - answer: Generated answer
        - chunks_count: Number of chunks retrieved
        - error: Error message (if failed)
    """
    logger.info("=" * 60)
    logger.info(f"🔍 RAG Agent Request")
    logger.info(f"   Session: {session_id}")
    logger.info(f"   Query: {user_query[:100]}...")
    logger.info("=" * 60)
    
    try:
        # ================================================
        # 1. Save user query
        # ================================================
        persist_message(session_id, "user", user_query)
        
        # ================================================
        # 2. Create initial state
        # ================================================
        initial_state = RAGState(
            session_id=session_id,
            user_query=user_query,
            retrieved_chunks=None,
            answer=None,
            needs_clarification=False
        )
        
        # ================================================
        # 3. Execute graph
        # ================================================
        logger.info("🚀 Executing RAG workflow...")
        final_state = app_graph.invoke(initial_state)
        
        # ================================================
        # 4. Extract results
        # ================================================
        answer = final_state.get("answer") or "No answer generated."
        chunks = final_state.get("retrieved_chunks", [])
        
        # ================================================
        # 5. Save assistant response
        # ================================================
        persist_message(session_id, "assistant", answer)
        
        # ================================================
        # 6. Return success response
        # ================================================
        logger.info("✅ RAG request completed successfully")
        logger.info("=" * 60)
        
        return {
            "ok": True,
            "answer": answer,
            "chunks_count": len(chunks)
        }
    
    except Exception as e:
        # ================================================
        # Error handling
        # ================================================
        logger.error(f"❌ RAG agent error: {e}", exc_info=True)
        
        error_msg = f"I encountered an error while processing your request: {str(e)}"
        persist_message(session_id, "assistant", error_msg)
        
        logger.info("=" * 60)
        
        return {
            "ok": False,
            "error": error_msg
        }