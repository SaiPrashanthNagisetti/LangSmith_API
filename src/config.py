"""Configuration module for RAG system."""
from __future__ import annotations

import os
import json
from typing import Dict, Any, List
from dotenv import load_dotenv

# --- Load Config ---

def load_config(config_file: str = "config.env") -> None:
    """Load environment variables from config file."""
    if os.path.exists(config_file):
        load_dotenv(config_file)
    else:
        load_dotenv("config.env.example") # Try default .env

def get_env(key: str, default: str = "") -> str:
    """Get environment variable with default."""
    return os.getenv(key, default)

# --- Constants from environment variables (no hardcoded defaults) ---

PDF_PATH = lambda: os.getenv("PDF_PATH")
EMBED_MODEL = lambda: os.getenv("EMBED_MODEL")
LLM_MODEL = lambda: os.getenv("LLM_MODEL")
CHROMA_DB_DIR = lambda: os.getenv("CHROMA_DB_DIR")
OLLAMA_HOST = lambda: os.getenv("OLLAMA_HOST")
# ... other constants ...

# --- Get Prompts ---

def get_prompts() -> Dict[str, Any]:
    """Load all configured prompts from environment variables.

    Returns:
        Dict mapping prompt keys to their templates (str or list[Dict[str, str]]).
    """
    prompts = {}

    # Get all prompt keys from environment
    for key, value in os.environ.items():
        if key.startswith("PROMPT_") and value:
            prompt_key = key.replace("PROMPT_", "").lower()

            # Try to parse as JSON for chat format
            if value.startswith('['):
                try:
                    import json
                    prompts[prompt_key] = json.loads(value)
                except Exception:
                    prompts[prompt_key] = value
            else:
                prompts[prompt_key] = value

    # Ensure we have at least a baseline prompt
    if "baseline" not in prompts:
        prompts["baseline"] = [
            # Baseline prompt from screenshot 4664fa58
            "Answer the user question using only the context.\n"
            "If it's not answerable, say 'I don't know'.\n"
            "Context: {context}\n"
            "Question: {query}\n"
            "Answer:",
        ]

    # Default chat prompt if not configured
    if "chat" not in prompts:
        prompts['chat'] = [
            {"role": "system", "content": "You are a friendly assistant. Use ONLY the context provided.\n"
                                          "If you are unsure, say 'I don't know'."},
            {"role": "user", "content": "Context:\n{context}\n\nUser: {query}\nAssistant:"}
        ]

    return prompts