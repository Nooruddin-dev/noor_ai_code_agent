"""
Universal RAG Agent.
Orchestrates retrieval and answer generation for ANY codebase type.
Follows the same LangGraph patterns as dotnet_rag_agent.py.

Supports: Python, Java, React/JS/TS, Go, Rust, PHP, Ruby, C/C++, Flutter, and custom profiles.
"""

from typing import TypedDict, Optional, List, Dict
from langgraph.graph import StateGraph, END
from services.llm.factory import make_llm
from tools.universal_code_indexer import UniversalCodeIndexer
from tools.universal_code_retriever import UniversalCodeRetriever
from helpers.config import load_config
from helpers.logging import setup_logging
from db.session import SessionLocal
from db.models import ChatMessage

logger = setup_logging()
cfg = load_config()


# ================================================
# STATE DEFINITION
# ================================================

class UniversalRAGState(TypedDict):
    """Agent state for Universal RAG workflow."""
    session_id: str
    user_query: str
    retrieved_chunks: Optional[List[Dict]]
    answer: Optional[str]
    needs_clarification: bool


# ================================================
# LANGUAGE-SPECIFIC SYSTEM PROMPTS
# ================================================
# Each language/framework gets a tailored system prompt
# so the LLM responds with the right expertise.
# ================================================

LANGUAGE_SYSTEM_PROMPTS = {
    "python": (
        "You are a senior Python developer expert assistant.\n\n"
        "**Your expertise includes:**\n"
        "- Python 3.x, type hints, async/await\n"
        "- Frameworks: Flask, FastAPI, Django, LangChain, LangGraph\n"
        "- Libraries: SQLAlchemy, Pydantic, Pandas, NumPy\n"
        "- Patterns: Clean Architecture, Repository Pattern, Dependency Injection\n"
        "- Testing: pytest, unittest, mocking\n"
    ),
    "java": (
        "You are a senior Java developer expert assistant.\n\n"
        "**Your expertise includes:**\n"
        "- Java 17+, Spring Boot, Spring Cloud\n"
        "- Frameworks: Hibernate, JPA, Maven, Gradle\n"
        "- Patterns: MVC, Repository, Service Layer, Factory\n"
        "- Microservices, REST APIs, gRPC\n"
        "- Testing: JUnit 5, Mockito, Integration Tests\n"
    ),
    "react": (
        "You are a senior React/JavaScript/TypeScript developer expert assistant.\n\n"
        "**Your expertise includes:**\n"
        "- React 18+, Next.js, TypeScript\n"
        "- State Management: Redux, Zustand, Context API\n"
        "- Hooks, Custom Hooks, Component Patterns\n"
        "- Styling: Tailwind CSS, CSS Modules, Styled Components\n"
        "- Testing: Jest, React Testing Library, Cypress\n"
        "- Build Tools: Vite, Webpack, ESBuild\n"
    ),
    "go": (
        "You are a senior Go developer expert assistant.\n\n"
        "**Your expertise includes:**\n"
        "- Go modules, goroutines, channels\n"
        "- Frameworks: Gin, Echo, Fiber\n"
        "- Patterns: Clean Architecture, interfaces, error handling\n"
        "- Database: GORM, sqlx, pgx\n"
        "- Testing: testing package, testify, httptest\n"
    ),
    "rust": (
        "You are a senior Rust developer expert assistant.\n\n"
        "**Your expertise includes:**\n"
        "- Ownership, borrowing, lifetimes\n"
        "- Frameworks: Actix-web, Axum, Tokio\n"
        "- Patterns: traits, generics, error handling with Result\n"
        "- Cargo, crates ecosystem\n"
        "- Testing: built-in test framework, mockall\n"
    ),
    "php": (
        "You are a senior PHP developer expert assistant.\n\n"
        "**Your expertise includes:**\n"
        "- PHP 8+, Laravel, Symfony\n"
        "- Eloquent ORM, Doctrine, Migrations\n"
        "- Patterns: MVC, Repository, Service Container\n"
        "- Composer, PSR standards\n"
        "- Testing: PHPUnit, Pest, Dusk\n"
    ),
    "ruby": (
        "You are a senior Ruby developer expert assistant.\n\n"
        "**Your expertise includes:**\n"
        "- Ruby 3+, Ruby on Rails\n"
        "- ActiveRecord, Migrations, Associations\n"
        "- Patterns: MVC, Service Objects, Concerns\n"
        "- Gems, Bundler\n"
        "- Testing: RSpec, Minitest, Capybara\n"
    ),
    "cpp": (
        "You are a senior C/C++ developer expert assistant.\n\n"
        "**Your expertise includes:**\n"
        "- C++17/20, STL, smart pointers\n"
        "- Build Systems: CMake, Make, Bazel\n"
        "- Patterns: RAII, templates, polymorphism\n"
        "- Memory management, concurrency\n"
        "- Testing: Google Test, Catch2\n"
    ),
    "flutter": (
        "You are a senior Flutter/Dart developer expert assistant.\n\n"
        "**Your expertise includes:**\n"
        "- Dart 3+, Flutter widgets, state management\n"
        "- Patterns: BLoC, Provider, Riverpod, GetX\n"
        "- Navigation, routing, platform channels\n"
        "- Firebase integration, REST APIs\n"
        "- Testing: widget tests, integration tests\n"
    ),
}

# Default prompt for custom/unknown profiles
DEFAULT_SYSTEM_PROMPT = (
    "You are a senior software developer expert assistant.\n\n"
    "**Your expertise includes:**\n"
    "- Clean Architecture and design patterns\n"
    "- Code analysis and understanding\n"
    "- Best practices and code quality\n"
    "- Debugging and optimization\n"
)


# ================================================
# RETRIEVER SINGLETON
# ================================================

_universal_retriever = None


def get_universal_retriever() -> UniversalCodeRetriever:
    """
    Get or create universal retriever instance (singleton pattern).
    
    On first call:
    - Initializes ChromaDB connection
    - Checks if index exists
    - If auto_index_on_startup is true and index is empty, indexes the codebase
    - If auto_index_on_startup is false and index is empty, logs warning
    
    Returns:
        Initialized retriever instance
    """
    global _universal_retriever
    
    if _universal_retriever is None:
        rag_cfg = cfg.universal_rag
        language = rag_cfg["language"]
        
        logger.info(f"🔧 Initializing Universal Code Retriever ({language})...")
        
        # Create retriever
        _universal_retriever = UniversalCodeRetriever(
            persist_path=rag_cfg["chroma_persist_path"],
            collection_name=rag_cfg["collection_name"],
            embedding_model=rag_cfg["embedding_model"],
            top_k=rag_cfg["top_k_chunks"]
        )
        
        # Check if indexing is needed
        if not _universal_retriever.is_indexed():
            if rag_cfg.get("auto_index_on_startup", True): # check in config.yaml if auto_index_on_startup is true
                logger.info("📚 Vector store is empty. Auto-indexing codebase...")
                logger.info(f"   Source: {rag_cfg['source_path']}")
                logger.info(f"   Language: {language}")
                
                # Create indexer
                indexer = UniversalCodeIndexer(
                    source_path=rag_cfg["source_path"],
                    config=rag_cfg,
                    language=language
                )
                
                # Index all files
                documents = indexer.index_all()
                
                # Store in vector DB
                _universal_retriever.index_documents(documents)
                
                logger.info("✅ Auto-indexing complete")
            else:
                logger.warning(
                    "⚠️  Vector store is empty and auto_index_on_startup is disabled. "
                    "Call POST /api/universal/reindex to index manually."
                )
        else:
            logger.info("✅ Vector store already indexed")
    
    return _universal_retriever

# ================================================
# LLM INITIALIZATION
# ================================================

llm = make_llm()


# ================================================
# GRAPH NODES
# ================================================

def node_retrieve(state: UniversalRAGState) -> UniversalRAGState:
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
        retriever = get_universal_retriever()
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


def node_generate_answer(state: UniversalRAGState) -> UniversalRAGState:
    """
    Node 2: Generate answer using RAG context.
    
    Builds a prompt with:
    - Chat history (for context)
    - Retrieved code chunks
    - User question
    - Language-specific system prompt
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with answer
    """
    logger.info("🤖 Generating answer with LLM...")
    
    rag_cfg = cfg.universal_rag
    language = rag_cfg["language"]
    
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
            f"**Type:** {meta['file_type']} | **Module:** {meta['module']}"
            f" | **Language:** {meta.get('language', language)}\n"
            f"**Symbols:** {meta.get('symbols', 'N/A')}\n\n"
            f"```\n{text}\n```\n"
        )
    
    context_text = "\n---\n".join(context_parts) if context_parts else "No relevant code found."
    
    # ================================================
    # 3. Build language-specific system prompt
    # ================================================
    # Get language-specific expertise prompt
    language_expertise = LANGUAGE_SYSTEM_PROMPTS.get(language, DEFAULT_SYSTEM_PROMPT)
    
    # Allow custom system prompt override from config
    custom_prompt = rag_cfg.get("custom_system_prompt")
    if custom_prompt:
        language_expertise = custom_prompt
    
    system_message = {
        "role": "system",
        "content": (
            f"{language_expertise}\n"
            "**Your task:**\n"
            "Answer the user's question about the codebase using ONLY the provided code snippets below.\n\n"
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

graph = StateGraph(UniversalRAGState)

# Add nodes
graph.add_node("retrieve", node_retrieve)
graph.add_node("generate_answer", node_generate_answer)

# Define edges
graph.add_edge("retrieve", "generate_answer")
graph.add_edge("generate_answer", END)

# Set entry point
graph.set_entry_point("retrieve")

# Compile graph
universal_app_graph = graph.compile()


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

def run_universal_rag_agent(session_id: str, user_query: str) -> dict:
    """
    Main orchestrator for Universal RAG agent.
    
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
        - language: Configured language profile
        - error: Error message (if failed)
    """
    language = cfg.universal_rag.get("language", "unknown")
    
    logger.info("=" * 60)
    logger.info(f"🌐 Universal RAG Agent Request ({language})")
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
        initial_state = UniversalRAGState(
            session_id=session_id,
            user_query=user_query,
            retrieved_chunks=None,
            answer=None,
            needs_clarification=False
        )
        
        # ================================================
        # 3. Execute graph
        # ================================================
        logger.info("🚀 Executing Universal RAG workflow...")
        final_state = universal_app_graph.invoke(initial_state)
        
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
        logger.info("✅ Universal RAG request completed successfully")
        logger.info("=" * 60)
        
        return {
            "ok": True,
            "answer": answer,
            "chunks_count": len(chunks),
            "language": language
        }
    
    except Exception as e:
        # ================================================
        # Error handling
        # ================================================
        logger.error(f"❌ Universal RAG agent error: {e}", exc_info=True)
        
        error_msg = f"I encountered an error while processing your request: {str(e)}"
        persist_message(session_id, "assistant", error_msg)
        
        logger.info("=" * 60)
        
        return {
            "ok": False,
            "error": error_msg
        }