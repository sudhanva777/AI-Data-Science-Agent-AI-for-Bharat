"""
Enhanced Qdrant Manager for AutoML Pipeline (v0.6-v0.8)

Extends v0.2 Qdrant setup with new collections:
- feature_strategies_v06: Stores successful feature patterns
- automl_runs_v07: Stores AutoML run metadata for meta-learning
- rl_experiences_v08: Stores RL experiences for prioritized replay

Maintains backward compatibility with existing Mem0 setup.
"""

import numpy as np
from typing import List, Dict, Any, Optional
import json
import uuid
from datetime import datetime
from pathlib import Path


class EnhancedQdrantManager:
    """
    Extends v0.2 Qdrant setup with AutoML-specific collections.
    Uses same Ollama embeddings (nomic-embed-text) for consistency.
    """
    
    def __init__(self, 
                 qdrant_path: str = "./qdrant_storage",
                 embedding_model: str = "nomic-embed-text",
                 use_ollama: bool = True):
        """
        Initialize Qdrant manager.
        
        Args:
            qdrant_path: Path to Qdrant storage
            embedding_model: Ollama embedding model
            use_ollama: Whether to use Ollama for embeddings
        """
        self.qdrant_path = Path(qdrant_path)
        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model
        self.embedding_dim = 768
        self.use_ollama = use_ollama
        
        # Initialize clients
        self._init_clients()
        self._init_collections()
    
    def _init_clients(self):
        """Initialize Qdrant and Ollama clients."""
        try:
            from qdrant_client import QdrantClient
            self.client = QdrantClient(path=str(self.qdrant_path))
            print(f"✓ Connected to Qdrant: {self.qdrant_path}")
        except ImportError:
            print("⚠️ qdrant-client not installed, using mock client")
            self.client = None
        
        if self.use_ollama:
            try:
                from ollama import Client
                self.ollama_client = Client()
                print(f"✓ Connected to Ollama")
            except ImportError:
                print("⚠️ ollama not installed, using random embeddings")
                self.ollama_client = None
        else:
            self.ollama_client = None
    
    def _init_collections(self):
        """Add new collections for v0.6-v0.8 WITHOUT touching v0.2 collections."""
        if self.client is None:
            return
        
        try:
            from qdrant_client.models import Distance, VectorParams
            
            new_collections = {
                "feature_strategies_v06": VectorParams(size=768, distance=Distance.COSINE),
                "automl_runs_v07": VectorParams(size=768, distance=Distance.COSINE),
                "rl_experiences_v08": VectorParams(size=768, distance=Distance.COSINE)
            }
            
            for collection_name, vector_config in new_collections.items():
                try:
                    self.client.get_collection(collection_name)
                    print(f"✓ Collection '{collection_name}' exists")
                except:
                    self.client.create_collection(
                        collection_name=collection_name,
                        vectors_config=vector_config
                    )
                    print(f"✓ Created collection '{collection_name}'")
        except Exception as e:
            print(f"⚠️ Collection init error: {e}")
    
    def create_embedding(self, text: str) -> List[float]:
        """Create embedding using Ollama or fallback to random."""
        if self.ollama_client:
            try:
                response = self.ollama_client.embeddings(
                    model=self.embedding_model,
                    prompt=text
                )
                return response['embedding']
            except Exception as e:
                print(f"Embedding error: {e}, using fallback")
        
        # Fallback: deterministic pseudo-random based on text hash
        np.random.seed(hash(text) % (2**32))
        return np.random.randn(self.embedding_dim).tolist()
    
    def health_check(self) -> Dict:
        """Check system health."""
        result = {
            'qdrant': 'disconnected',
            'ollama': 'disconnected',
            'collections': []
        }
        
        if self.client:
            try:
                collections = self.client.get_collections()
                result['qdrant'] = 'connected'
                result['collections'] = [c.name for c in collections.collections]
            except:
                pass
        
        if self.ollama_client:
            try:
                self.ollama_client.list()
                result['ollama'] = 'connected'
            except:
                pass
        
        return result
    
    # ==================== v0.6 Methods ====================
    
    def store_feature_strategy(self, strategy_id: str, profile: Dict, 
                               features: List[str], gain: float):
        """Store successful feature engineering pattern."""
        if self.client is None:
            return
        
        from qdrant_client.models import PointStruct
        
        text = f"Dataset {profile.get('n_rows', 0)}x{profile.get('n_cols', 0)}, created {len(features)} features, gain {gain:.4f}"
        embedding = self.create_embedding(text)
        
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "strategy_id": strategy_id,
                "profile": profile,
                "features": features[:50],  # Limit for storage
                "performance_gain": gain,
                "timestamp": datetime.now().isoformat()
            }
        )
        
        self.client.upsert(collection_name="feature_strategies_v06", points=[point])
    
    def find_similar_feature_strategies(self, current_profile: Dict, top_k: int = 3) -> List[Dict]:
        """Find successful strategies for similar datasets."""
        if self.client is None:
            return []
        
        query = f"Dataset {current_profile.get('n_rows', 0)}x{current_profile.get('n_cols', 0)}"
        embedding = self.create_embedding(query)
        
        try:
            results = self.client.search(
                collection_name="feature_strategies_v06",
                query_vector=embedding,
                limit=top_k
            )
            
            return [
                {
                    "features": r.payload.get("features", []),
                    "gain": r.payload.get("performance_gain", 0),
                    "similarity": r.score
                }
                for r in results
            ]
        except:
            return []
    
    # ==================== v0.7 Methods ====================
    
    def store_automl_run(self, run_id: str, profile: Dict, best_model: str, 
                        score: float, time: float):
        """Store AutoML run for meta-learning."""
        if self.client is None:
            return
        
        from qdrant_client.models import PointStruct
        
        text = f"AutoML on {profile.get('n_rows', 0)}x{profile.get('n_cols', 0)}, best: {best_model}, score {score:.4f}"
        embedding = self.create_embedding(text)
        
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "run_id": run_id,
                "profile": profile,
                "best_model": best_model,
                "best_score": score,
                "training_time": time,
                "timestamp": datetime.now().isoformat()
            }
        )
        
        self.client.upsert(collection_name="automl_runs_v07", points=[point])
    
    def find_similar_automl_runs(self, current_profile: Dict, top_k: int = 5) -> List[Dict]:
        """Find similar past AutoML runs."""
        if self.client is None:
            return []
        
        query = f"Dataset {current_profile.get('n_rows', 0)}x{current_profile.get('n_cols', 0)}, {current_profile.get('problem_type', 'unknown')}"
        embedding = self.create_embedding(query)
        
        try:
            results = self.client.search(
                collection_name="automl_runs_v07",
                query_vector=embedding,
                limit=top_k
            )
            
            return [
                {
                    "best_model": r.payload.get("best_model", "unknown"),
                    "best_score": r.payload.get("best_score", 0),
                    "similarity": r.score
                }
                for r in results
            ]
        except:
            return []
    
    # ==================== v0.8 Methods ====================
    
    def store_rl_experience(self, exp_id: str, state: np.ndarray, 
                           action: int, reward: float):
        """Store RL experience with state as embedding."""
        if self.client is None:
            return
        
        from qdrant_client.models import PointStruct
        
        # Pad or truncate state to embedding dimension
        if isinstance(state, np.ndarray):
            state_vec = state.flatten()
            if len(state_vec) < self.embedding_dim:
                state_vec = np.pad(state_vec, (0, self.embedding_dim - len(state_vec)))
            else:
                state_vec = state_vec[:self.embedding_dim]
            vector = state_vec.tolist()
        else:
            vector = self.create_embedding(str(state))
        
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "exp_id": exp_id,
                "action": action,
                "reward": reward,
                "timestamp": datetime.now().isoformat()
            }
        )
        
        self.client.upsert(collection_name="rl_experiences_v08", points=[point])
    
    def sample_similar_experiences(self, current_state: np.ndarray, n: int = 32) -> List[Dict]:
        """Prioritized experience replay based on state similarity."""
        if self.client is None:
            return []
        
        # Prepare query vector
        if isinstance(current_state, np.ndarray):
            state_vec = current_state.flatten()
            if len(state_vec) < self.embedding_dim:
                state_vec = np.pad(state_vec, (0, self.embedding_dim - len(state_vec)))
            else:
                state_vec = state_vec[:self.embedding_dim]
            query_vector = state_vec.tolist()
        else:
            query_vector = self.create_embedding(str(current_state))
        
        try:
            results = self.client.search(
                collection_name="rl_experiences_v08",
                query_vector=query_vector,
                limit=n
            )
            
            return [
                {
                    "action": r.payload.get("action", 0),
                    "reward": r.payload.get("reward", 0),
                    "similarity": r.score
                }
                for r in results
            ]
        except:
            return []
