"""
AI Data Science Employee - Shared Memory Configuration
Centralized mem0 configuration using local Ollama (no OpenAI)

Usage:
    from shared.mem0_config import get_memory, MEM0_CONFIG
    
    # Get a configured Memory instance
    memory = get_memory()
    
    # Add memory
    memory.add("Some information", user_id="my_agent")
    
    # Search memory
    results = memory.search("query", user_id="my_agent")
"""

from pathlib import Path
from typing import Optional
from mem0 import Memory

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# ============================================================================
# MEM0 CONFIGURATION - FULLY LOCAL (NO OPENAI)
# ============================================================================
# This configuration uses:
# - LLM: Ollama with llama3 model
# - Embeddings: Ollama with nomic-embed-text model  
# - Vector Store: Qdrant local (file-based, no server required)
# ============================================================================

MEM0_CONFIG = {
    # LLM Configuration - Uses local Ollama
    "llm": {
        "provider": "ollama",
        "config": {
            "model": "llama3",
            "temperature": 0.2,
            "ollama_base_url": "http://localhost:11434"
        }
    },
    
    # Embedding Configuration - Uses local Ollama
    "embedder": {
        "provider": "ollama",
        "config": {
            "model": "nomic-embed-text",
            "ollama_base_url": "http://localhost:11434"
        }
    },
    
    # Vector Store Configuration - Local Qdrant (file-based)
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": "ds_agent_memory",
            "path": str(PROJECT_ROOT / "qdrant_data"),
            # CRITICAL: Set embedding dimensions to match nomic-embed-text (768)
            # Default is 1536 (OpenAI ada-002), which causes dimension mismatch
            "embedding_model_dims": 768
        }
    }
}


def get_memory(collection_name: Optional[str] = None) -> Memory:
    """
    Get a configured Memory instance using local Ollama.
    
    Args:
        collection_name: Optional custom collection name for isolated storage
        
    Returns:
        Configured Memory instance
        
    Example:
        memory = get_memory()
        memory.add("User prefers concise responses", user_id="agent_1")
        results = memory.search("preferences", user_id="agent_1")
    """
    config = MEM0_CONFIG.copy()
    
    # Allow custom collection name for module isolation
    if collection_name:
        config["vector_store"] = config["vector_store"].copy()
        config["vector_store"]["config"] = config["vector_store"]["config"].copy()
        config["vector_store"]["config"]["collection_name"] = collection_name
    
    return Memory.from_config(config)


def get_config() -> dict:
    """
    Get the raw mem0 configuration dictionary.
    
    Returns:
        mem0 configuration dictionary
    """
    return MEM0_CONFIG.copy()


# ============================================================================
# WHY THIS FIXES THE OPENAI QUOTA ERROR
# ============================================================================
# By default, mem0 uses OpenAI for:
#   1. LLM (gpt-4) - for memory extraction and processing
#   2. Embeddings (text-embedding-ada-002) - for vector similarity search
#
# This causes API calls to OpenAI on every add() and search() operation,
# leading to rate limit errors (429) when quota is exceeded.
#
# By explicitly setting:
#   - llm.provider: "ollama"
#   - embedder.provider: "ollama"
#
# mem0 uses your local Ollama server instead:
#   - No API keys required
#   - No rate limits
#   - No costs
#   - Works offline
# ============================================================================
