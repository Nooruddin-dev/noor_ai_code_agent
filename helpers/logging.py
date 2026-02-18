"""
Rich logging setup for AI SQL + .NET RAG Agent.
Provides beautiful console output with colors and tracebacks.
"""
from rich.logging import RichHandler
from rich.console import Console
import logging
import sys
from typing import Optional


def setup_logging(
    level: str = "INFO",
    logger_name: str = "ai-sql-agent",
    show_path: bool = False
) -> logging.Logger:
    """
    Setup rich console logging with beautiful formatting.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        logger_name: Name for the logger instance (default: ai-sql-agent)
        show_path: Whether to show file paths in logs (default: False)
        
    Returns:
        Configured logger instance
    """
    # Create rich console
    console = Console()
    
    # Configure root logging
    logging.basicConfig(
        level=level.upper(),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(
                rich_tracebacks=True,
                console=console,
                show_time=True,
                show_path=show_path,
                markup=True,  # ✨ Enables Rich markup in logs
                show_level=True
            )
        ],
        force=True  # 🔄 Override any existing config
    )
    
    # Get application logger
    logger = logging.getLogger(logger_name)  # ✅ CORRECT!
    
    # Silence noisy third-party libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("anthropic").setLevel(logging.WARNING)
    
    return logger