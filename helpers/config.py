"""
Configuration loader for AI SQL + .NET RAG Agent.
Loads YAML config and validates using Pydantic.
"""

import os
import yaml
from pathlib import Path
from pydantic import BaseModel
from dotenv import load_dotenv


class Config(BaseModel):
    """
    Main configuration model.
    All config sections must be declared here.
    """
    app: dict
    llm: dict
    database: dict
    limits: dict
    security: dict
    chat_history: dict
    schema: dict
    ui: dict
    retriever: dict
    mock_flow: dict
    dotnet_rag: dict  # 🆕 NEW: .NET RAG configuration
    universal_rag: dict  # 🆕 Universal RAG configuration. Can use for any type of code


def load_config(path: str = "config/config.yaml") -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        path: Path to config.yaml file
        
    Returns:
        Config object with all settings
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValidationError: If config structure is invalid
    """
    # Load environment variables from .env file
    load_dotenv()
    
    # Load YAML config
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    
    # Validate and return
    return Config(**data)