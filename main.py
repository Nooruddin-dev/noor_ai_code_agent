"""
AI SQL + .NET RAG Agent - FastAPI Application
Provides endpoints for:
1. SQL generation from natural language
2. .NET codebase understanding via RAG
"""

import orjson
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional

# SQL Agent imports
from agents.sql_agent import run_agent

# 🆕 RAG Agent imports
from agents.dotnet_rag_agent import run_rag_agent, get_retriever
from tools.dotnet_code_indexer import DotNetCodeIndexer

# 🆕 Universal RAG Agent imports
from agents.universal_rag_agent import run_universal_rag_agent, get_universal_retriever
from tools.universal_code_indexer import UniversalCodeIndexer

# Shared utilities
from helpers.logging import setup_logging
from helpers.config import load_config
from db.session import SessionLocal
from db.models import ChatMessage

# ================================================
# INITIALIZATION
# ================================================

logger = setup_logging()
cfg = load_config()

logger.info("=" * 60)
logger.info("🚀 AI SQL + .NET RAG Agent Starting...")
logger.info("=" * 60)

# ================================================
# PYDANTIC MODELS
# ================================================

class ChatIn(BaseModel):
    """Request model for chat endpoints."""
    session_id: str
    message: str


class ChatOut(BaseModel):
    """Response model for chat endpoints."""
    ok: bool
    
    # SQL Agent fields
    sql: Optional[str] = None
    markdown: Optional[str] = None
    
    # 🆕 RAG Agent fields
    answer: Optional[str] = None
    chunks_count: Optional[int] = None

     # 🆕 Universal Code RAG fields
    language: Optional[str] = None
    
    # Shared fields
    needs_clarification: Optional[bool] = None
    message: Optional[str] = None
    error: Optional[str] = None


class Msg(BaseModel):
    """Chat history message."""
    role: str
    content: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    sql_agent: str
    rag_agent: dict
    universal_rag_agent: dict
    llm_provider: str
    llm_model: str


# ================================================
# FASTAPI APP
# ================================================

app = FastAPI(
    title="AI SQL + .NET RAG Agent",
    version="2.0.0",
    description="Unified agent for SQL generation and .NET codebase understanding"
)


# ================================================
# ENDPOINTS
# ================================================

@app.get("/", tags=["Root"])
def root():
    """
    Root endpoint.
    Returns basic service information.
    """
    return {
        "name": "AI SQL + .NET RAG Agent",
        "version": "2.0.0",
        "status": "ok",
        "endpoints": {
            "sql": "/api/chat/sql",
            "rag": "/api/chat/rag",
            "health": "/api/health",
            "history": "/api/history/{session_id}",
            "reindex": "/api/rag/reindex"
        }
    }


@app.post("/api/chat/sql", response_model=ChatOut, tags=["SQL Agent"])
def chat_sql(body: ChatIn):
    """
    SQL Generation Agent.
    
    Converts natural language to SQL queries.
    Uses database schema RAG for context.
    
    Example:
        {
            "session_id": "user123",
            "message": "Show all payments from last 60 days"
        }
    """
    logger.info(f"📊 SQL query request: session={body.session_id}")
    return run_agent(body.session_id, body.message)


@app.post("/api/chat/rag", response_model=ChatOut, tags=["RAG Agent"])
def chat_rag(body: ChatIn):
    """
    🆕 .NET Codebase RAG Agent.
    
    Answers questions about your .NET codebase using semantic search.
    
    Example:
        {
            "session_id": "user123",
            "message": "Where is user authentication implemented?"
        }
    """
    logger.info(f"🔍 RAG query request: session={body.session_id}")
    
    if not cfg.dotnet_rag.get("enabled", False):
        raise HTTPException(
            status_code=503,
            detail="RAG agent is disabled. Enable it in config.yaml"
        )
    
    return run_rag_agent(body.session_id, body.message)


@app.post("/api/rag/reindex", tags=["RAG Agent"])
def reindex_codebase():
    """
    🆕 Force re-indexing of .NET codebase.
    
    Use this endpoint when:
    - You've modified the codebase
    - You want to refresh the vector index
    - You've changed chunking configuration
    
    Warning: This clears the existing index and rebuilds from scratch.
    """
    logger.info("🔄 Re-indexing codebase requested...")
    
    if not cfg.dotnet_rag.get("enabled", False):
        raise HTTPException(
            status_code=503,
            detail="RAG agent is disabled. Enable it in config.yaml"
        )
    
    try:
        rag_cfg = cfg.dotnet_rag
        
        # Clear existing collection
        retriever = get_retriever()
        retriever.clear_collection()
        logger.info("✅ Cleared existing index")
        
        # Re-index
        indexer = DotNetCodeIndexer(
            source_path=rag_cfg["source_path"],
            config=rag_cfg
        )
        documents = indexer.index_all()
        retriever.index_documents(documents)
        
        logger.info(f"✅ Re-indexing complete: {len(documents)} chunks")
        
        return {
            "ok": True,
            "message": f"Successfully re-indexed {len(documents)} code chunks",
            "chunks_count": len(documents)
        }
    
    except Exception as e:
        logger.error(f"❌ Re-indexing failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Re-indexing failed: {str(e)}"
        )


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health():
    """
    Health check endpoint.
    
    Returns:
    - Service status
    - SQL agent readiness
    - RAG agent readiness (with index count)
    - LLM provider info
    """
    logger.debug("🏥 Health check requested")
    
    # Check RAG agent status
    rag_status = {
        "ready": False,
        "indexed_chunks": 0,
        "enabled": cfg.dotnet_rag.get("enabled", False)
    }
    
    if cfg.dotnet_rag.get("enabled", False):
        try:
            retriever = get_retriever()
            rag_status["ready"] = retriever.is_indexed()
            rag_status["indexed_chunks"] = retriever.collection.count()
        except Exception as e:
            logger.warning(f"⚠️ RAG health check failed: {e}")
            rag_status["error"] = str(e)


    # Check Universal Code RAG agent status
    universal_rag_status = {
        "ready": False,
        "indexed_chunks": 0,
        "enabled": cfg.universal_rag.get("enabled", False),
        "language": cfg.universal_rag.get("language", "N/A"),
    }
    
    if cfg.universal_rag.get("enabled", False):
        try:
            universal_retriever = get_universal_retriever()
            universal_rag_status["ready"] = universal_retriever.is_indexed()
            universal_rag_status["indexed_chunks"] = universal_retriever.collection.count()
        except Exception as e:
            logger.warning(f"⚠️ Universal Code RAG health check failed: {e}")
            universal_rag_status["error"] = str(e)
    
    return {
        "status": "ok",
        "sql_agent": "ready",
        "rag_agent": rag_status,
        "universal_rag_agent": universal_rag_status,   
        "llm_provider": cfg.llm["provider"],
        "llm_model": cfg.llm["model"]
    }

# ================================================
# UNIVERSAL Code RAG ENDPOINTS
# ================================================
@app.post("/api/chat/universal", response_model=ChatOut, tags=["Universal RAG Agent"])
def chat_universal(body: ChatIn):
    """
    🆕 Universal Codebase RAG Agent.
    Answers questions about ANY codebase using semantic search.
    Language is configured in config.yaml → universal_rag.language
    
    Supported: python, java, react, go, rust, php, ruby, cpp, flutter
    """
    logger.info(f"🌐 Universal RAG query request: session={body.session_id}")
    
    if not cfg.universal_rag.get("enabled", False):
        raise HTTPException(
            status_code=503,
            detail="Universal RAG agent is disabled. Enable it in config.yaml"
        )
    
    return run_universal_rag_agent(body.session_id, body.message)


@app.post("/api/universal/reindex", tags=["Universal RAG Agent"])
def reindex_universal_codebase():
    """
    🆕 Force re-indexing of universal codebase.
    Clears existing index and rebuilds from scratch.
    """
    logger.info("🔄 Universal re-indexing requested...")
    
    if not cfg.universal_rag.get("enabled", False):
        raise HTTPException(
            status_code=503,
            detail="Universal RAG agent is disabled. Enable it in config.yaml"
        )
    
    try:
        rag_cfg = cfg.universal_rag
        language = rag_cfg["language"]
        
        # Clear existing collection
        retriever = get_universal_retriever()
        retriever.clear_collection()
        logger.info("✅ Cleared existing universal index")
        
        # Re-index with configured language profile
        indexer = UniversalCodeIndexer(
            source_path=rag_cfg["source_path"],
            config=rag_cfg,
            language=language
        )
        documents = indexer.index_all()
        retriever.index_documents(documents)
        
        logger.info(f"✅ Universal re-indexing complete: {len(documents)} chunks ({language})")
        
        return {
            "ok": True,
            "message": f"Successfully re-indexed {len(documents)} code chunks",
            "chunks_count": len(documents),
            "language": language
        }
    
    except Exception as e:
        logger.error(f"❌ Universal re-indexing failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Re-indexing failed: {str(e)}"
        )


@app.get("/api/universal/info", tags=["Universal RAG Agent"])
def universal_info():
    """
    🆕 Get Universal RAG agent configuration info.
    Returns current language, supported languages, index status.
    """
    from tools.universal_code_indexer import LANGUAGE_PROFILES
    
    rag_cfg = cfg.universal_rag
    
    info = {
        "enabled": rag_cfg.get("enabled", False),
        "language": rag_cfg.get("language", "N/A"),
        "source_path": rag_cfg.get("source_path", "N/A"),
        "supported_languages": list(LANGUAGE_PROFILES.keys()),
        "collection_name": rag_cfg.get("collection_name", "N/A"),
        "top_k_chunks": rag_cfg.get("top_k_chunks", 10),
    }
    
    if rag_cfg.get("enabled", False):
        try:
            retriever = get_universal_retriever()
            info["indexed"] = retriever.is_indexed()
            info["indexed_chunks"] = retriever.collection.count()
        except Exception as e:
            info["indexed"] = False
            info["error"] = str(e)
    
    return info

@app.get("/api/history/{session_id}", response_model=List[Msg], tags=["Chat History"])
def history(session_id: str):
    """
    Get chat history for a session.
    
    Returns all messages (user + assistant) for the given session ID.
    Works for both SQL and RAG conversations.
    """
    logger.debug(f"📜 History requested for session: {session_id}")
    
    if not cfg.chat_history.get("enabled", False):
        return []
    
    with SessionLocal() as s:
        rows = (
            s.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.id.asc())
            .all()
        )
    
    return [Msg(role=r.role, content=r.content) for r in rows]


# ================================================
# STARTUP EVENT
# ================================================

@app.on_event("startup")
async def startup_event():
    """
    Application startup tasks.
    """
    logger.info("✅ FastAPI application started")
    logger.info(f"📊 SQL Agent: Enabled")
    logger.info(f"🔍 RAG Agent: {'Enabled' if cfg.dotnet_rag.get('enabled') else 'Disabled'}")
    # 🆕 Universal Code RAG status
    if cfg.universal_rag.get("enabled", False):
        language = cfg.universal_rag.get("language", "N/A")
        logger.info(f"🌐 Universal Code RAG Agent: Enabled ({language})")
    else:
        logger.info(f"🌐 Universal Code RAG Agent: Disabled")
    logger.info(f"🤖 LLM Provider: {cfg.llm['provider']}")
    logger.info(f"🧠 LLM Model: {cfg.llm['model']}")
    logger.info("=" * 60)


# ================================================
# EXCEPTION HANDLERS
# ================================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """
    Global exception handler for unhandled errors.
    """
    logger.error(f"❌ Unhandled exception: {exc}", exc_info=True)
    return {
        "ok": False,
        "error": f"Internal server error: {str(exc)}"
    }