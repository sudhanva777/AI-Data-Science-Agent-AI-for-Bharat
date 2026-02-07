"""
AI Data Science Employee v0.8 - Experience Replay Buffer

SQLite-based experience storage for RL:
- SARS (State, Action, Reward, Next State) storage
- Batch sampling for training
- Episodic storage with metadata
"""

import json
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import uuid


class ExperienceReplayBuffer:
    """
    SQLite-based experience replay buffer for RL.
    
    Stores SARS tuples from AutoML runs for learning.
    Supports:
    - Experience storage with metadata
    - Random batch sampling
    - Priority-based sampling
    - Episode-level queries
    """
    
    def __init__(self, db_path: str = 'databases/rl_experience.db', max_size: int = 10000):
        """
        Initialize the experience buffer.
        
        Args:
            db_path: Path to SQLite database
            max_size: Maximum buffer size (FIFO eviction)
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_size = max_size
        self._init_database()
    
    def _init_database(self):
        """Create SARS storage tables."""
        conn = sqlite3.connect(str(self.db_path))
        
        # Main experience table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS experiences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id TEXT,
                step INTEGER,
                timestamp TEXT,
                state TEXT,
                action TEXT,
                reward REAL,
                next_state TEXT,
                done INTEGER,
                metadata TEXT,
                priority REAL DEFAULT 1.0
            )
        ''')
        
        # Episode metadata table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                start_time TEXT,
                end_time TEXT,
                total_reward REAL,
                num_steps INTEGER,
                problem_type TEXT,
                dataset_hash TEXT,
                final_score REAL,
                best_model TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def add_experience(
        self,
        state: Dict,
        action: str,
        reward: float,
        next_state: Dict,
        done: bool = False,
        episode_id: Optional[str] = None,
        step: int = 0,
        metadata: Dict = None
    ) -> str:
        """
        Add a single SARS experience.
        
        Args:
            state: Current state dictionary
            action: Action taken (model name, hyperparameter, etc.)
            reward: Reward received
            next_state: Resulting state dictionary
            done: Whether episode ended
            episode_id: Episode identifier
            step: Step within episode
            metadata: Optional additional metadata
            
        Returns:
            Episode ID
        """
        if episode_id is None:
            episode_id = str(uuid.uuid4())
        
        conn = sqlite3.connect(str(self.db_path))
        
        conn.execute('''
            INSERT INTO experiences 
            (episode_id, step, timestamp, state, action, reward, next_state, done, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            episode_id,
            step,
            datetime.now().isoformat(),
            json.dumps(state),
            action,
            reward,
            json.dumps(next_state),
            int(done),
            json.dumps(metadata or {})
        ))
        
        conn.commit()
        
        # Enforce max size
        count = conn.execute('SELECT COUNT(*) FROM experiences').fetchone()[0]
        if count > self.max_size:
            excess = count - self.max_size
            conn.execute(f'''
                DELETE FROM experiences 
                WHERE id IN (SELECT id FROM experiences ORDER BY id ASC LIMIT {excess})
            ''')
            conn.commit()
        
        conn.close()
        return episode_id
    
    def add_batch(
        self,
        experiences: List[Tuple[Dict, str, float, Dict, bool]],
        episode_id: Optional[str] = None
    ) -> str:
        """
        Add a batch of experiences.
        
        Args:
            experiences: List of (state, action, reward, next_state, done) tuples
            episode_id: Shared episode ID
            
        Returns:
            Episode ID
        """
        if episode_id is None:
            episode_id = str(uuid.uuid4())
        
        for step, (state, action, reward, next_state, done) in enumerate(experiences):
            self.add_experience(state, action, reward, next_state, done, episode_id, step)
        
        return episode_id
    
    def sample_batch(self, batch_size: int = 32) -> List[Dict]:
        """
        Random sample of experiences for training.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            List of experience dictionaries
        """
        conn = sqlite3.connect(str(self.db_path))
        
        df = pd.read_sql(f'''
            SELECT * FROM experiences 
            ORDER BY RANDOM() 
            LIMIT {batch_size}
        ''', conn)
        
        conn.close()
        
        experiences = []
        for _, row in df.iterrows():
            experiences.append({
                'state': json.loads(row['state']),
                'action': row['action'],
                'reward': row['reward'],
                'next_state': json.loads(row['next_state']),
                'done': bool(row['done']),
                'episode_id': row['episode_id'],
                'step': row['step']
            })
        
        return experiences
    
    def sample_prioritized(self, batch_size: int = 32, alpha: float = 0.6) -> List[Dict]:
        """
        Priority-weighted sampling.
        
        Args:
            batch_size: Number of samples
            alpha: Priority exponent
            
        Returns:
            List of experiences
        """
        conn = sqlite3.connect(str(self.db_path))
        
        # Get all priorities
        df = pd.read_sql('SELECT * FROM experiences', conn)
        conn.close()
        
        if len(df) == 0:
            return []
        
        # Calculate sampling probabilities
        priorities = df['priority'].values ** alpha
        probs = priorities / priorities.sum()
        
        # Sample indices
        n_samples = min(batch_size, len(df))
        indices = np.random.choice(len(df), size=n_samples, replace=False, p=probs)
        
        sampled = df.iloc[indices]
        
        experiences = []
        for _, row in sampled.iterrows():
            experiences.append({
                'state': json.loads(row['state']),
                'action': row['action'],
                'reward': row['reward'],
                'next_state': json.loads(row['next_state']),
                'done': bool(row['done']),
                'priority': row['priority']
            })
        
        return experiences
    
    def update_priorities(self, ids: List[int], priorities: List[float]):
        """Update experience priorities (for prioritized replay)."""
        conn = sqlite3.connect(str(self.db_path))
        
        for exp_id, priority in zip(ids, priorities):
            conn.execute(
                'UPDATE experiences SET priority = ? WHERE id = ?',
                (priority, exp_id)
            )
        
        conn.commit()
        conn.close()
    
    def end_episode(
        self,
        episode_id: str,
        total_reward: float,
        final_score: float,
        best_model: str = None,
        problem_type: str = None,
        dataset_hash: str = None
    ):
        """
        Mark episode as complete and store summary.
        
        Args:
            episode_id: Episode to finalize
            total_reward: Cumulative reward
            final_score: Final model score
            best_model: Best model selected
            problem_type: Type of problem
            dataset_hash: Dataset identifier
        """
        conn = sqlite3.connect(str(self.db_path))
        
        # Get episode stats
        stats = conn.execute('''
            SELECT MIN(timestamp), MAX(timestamp), COUNT(*)
            FROM experiences WHERE episode_id = ?
        ''', (episode_id,)).fetchone()
        
        conn.execute('''
            INSERT OR REPLACE INTO episodes 
            (episode_id, start_time, end_time, total_reward, num_steps, 
             problem_type, dataset_hash, final_score, best_model)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            episode_id, stats[0], stats[1], total_reward, stats[2],
            problem_type, dataset_hash, final_score, best_model
        ))
        
        conn.commit()
        conn.close()
    
    def get_episode(self, episode_id: str) -> List[Dict]:
        """Get all experiences from an episode."""
        conn = sqlite3.connect(str(self.db_path))
        
        df = pd.read_sql('''
            SELECT * FROM experiences 
            WHERE episode_id = ? 
            ORDER BY step
        ''', conn, params=(episode_id,))
        
        conn.close()
        
        return df.to_dict('records')
    
    def get_statistics(self) -> Dict:
        """Get buffer statistics."""
        conn = sqlite3.connect(str(self.db_path))
        
        exp_count = conn.execute('SELECT COUNT(*) FROM experiences').fetchone()[0]
        ep_count = conn.execute('SELECT COUNT(*) FROM episodes').fetchone()[0]
        
        avg_reward = conn.execute(
            'SELECT AVG(reward) FROM experiences'
        ).fetchone()[0] or 0
        
        conn.close()
        
        return {
            'total_experiences': exp_count,
            'total_episodes': ep_count,
            'average_reward': float(avg_reward),
            'max_size': self.max_size
        }
    
    def clear(self):
        """Clear all experiences."""
        conn = sqlite3.connect(str(self.db_path))
        conn.execute('DELETE FROM experiences')
        conn.execute('DELETE FROM episodes')
        conn.commit()
        conn.close()
