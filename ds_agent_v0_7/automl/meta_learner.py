"""
AI Data Science Employee v0.7 - Meta-Learner

Experience memory system for warm-start recommendations:
- SQLite storage for past AutoML runs
- Dataset profiling and similarity matching
- Model recommendations based on similar datasets
"""

import json
import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import uuid


class MetaLearner:
    """
    Stores past AutoML runs and provides warm-start recommendations.
    
    Uses SQLite to persist experience across runs.
    Matches new datasets to similar past runs for model recommendations.
    """
    
    def __init__(self, db_path: str = 'databases/experience.db'):
        """
        Initialize the meta-learner.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
    
    def _init_database(self):
        """Create SQLite database for experience storage."""
        conn = sqlite3.connect(str(self.db_path))
        conn.execute('''
            CREATE TABLE IF NOT EXISTS experiences (
                run_id TEXT PRIMARY KEY,
                timestamp TEXT,
                n_rows INTEGER,
                n_cols INTEGER,
                pct_categorical REAL,
                pct_numeric REAL,
                pct_missing REAL,
                target_cardinality INTEGER,
                class_balance TEXT,
                problem_type TEXT,
                models_tried TEXT,
                best_model TEXT,
                best_score REAL,
                training_time_sec REAL,
                features_selected INTEGER,
                hyperparameters TEXT,
                dataset_hash TEXT
            )
        ''')
        conn.commit()
        conn.close()
    
    def profile_dataset(
        self, 
        X: pd.DataFrame, 
        y: pd.Series, 
        problem_type: str
    ) -> Dict:
        """
        Create dataset meta-features for similarity matching.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            problem_type: Type of ML problem
            
        Returns:
            Profile dictionary with meta-features
        """
        n_rows, n_cols = X.shape
        
        # Column type percentages
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns
        
        pct_numeric = len(numeric_cols) / n_cols if n_cols > 0 else 0
        pct_categorical = len(categorical_cols) / n_cols if n_cols > 0 else 0
        
        # Missing data percentage
        pct_missing = X.isnull().sum().sum() / (n_rows * n_cols) if n_rows > 0 and n_cols > 0 else 0
        
        profile = {
            'n_rows': n_rows,
            'n_cols': n_cols,
            'pct_numeric': pct_numeric,
            'pct_categorical': pct_categorical,
            'pct_missing': pct_missing,
            'target_cardinality': y.nunique(),
            'problem_type': problem_type
        }
        
        # Class balance for classification
        if 'classification' in problem_type:
            class_counts = y.value_counts(normalize=True)
            profile['class_balance'] = class_counts.to_dict()
            profile['is_imbalanced'] = class_counts.min() < 0.1
        
        # Numeric feature statistics
        if len(numeric_cols) > 0:
            numeric_data = X[numeric_cols]
            profile['avg_skewness'] = numeric_data.skew().mean()
            profile['avg_kurtosis'] = numeric_data.kurtosis().mean()
        
        # Dataset hash for exact matching
        profile['dataset_hash'] = self._compute_dataset_hash(X, y)
        
        return profile
    
    def _compute_dataset_hash(self, X: pd.DataFrame, y: pd.Series) -> str:
        """Compute a hash of dataset shape and column names for exact matching."""
        hash_str = f"{X.shape}_{sorted(X.columns.tolist())}_{y.name}"
        return str(hash(hash_str))
    
    def get_similar_datasets(
        self, 
        current_profile: Dict, 
        top_k: int = 5
    ) -> Optional[Dict]:
        """
        Find similar past datasets and recommend best model.
        
        Similarity based on:
        - Row count (±50% tolerance)
        - Column type distribution
        - Problem type (exact match required)
        
        Args:
            current_profile: Profile of current dataset
            top_k: Number of similar datasets to consider
            
        Returns:
            Recommendation dictionary or None if no similar datasets found
        """
        conn = sqlite3.connect(str(self.db_path))
        past_runs = pd.read_sql('SELECT * FROM experiences', conn)
        conn.close()
        
        if past_runs.empty:
            print("   No past experiences found")
            return None
        
        # Filter by problem type
        same_type = past_runs[past_runs['problem_type'] == current_profile['problem_type']]
        if same_type.empty:
            print(f"   No past experiences for {current_profile['problem_type']}")
            return None
        
        # Calculate similarity scores
        def similarity_score(row):
            score = 0
            
            # Row count similarity (log scale)
            row_ratio = np.log1p(row['n_rows']) / np.log1p(current_profile['n_rows'])
            score += abs(1 - row_ratio) * 2
            
            # Column count similarity
            col_ratio = row['n_cols'] / max(current_profile['n_cols'], 1)
            score += abs(1 - col_ratio)
            
            # Categorical percentage similarity
            cat_diff = abs(row['pct_categorical'] - current_profile.get('pct_categorical', 0))
            score += cat_diff * 3
            
            # Missing data similarity
            miss_diff = abs(row['pct_missing'] - current_profile.get('pct_missing', 0))
            score += miss_diff * 2
            
            return score
        
        same_type = same_type.copy()
        same_type['similarity'] = same_type.apply(similarity_score, axis=1)
        similar_runs = same_type.nsmallest(top_k, 'similarity')
        
        if len(similar_runs) == 0:
            return None
        
        # Find most common best model among similar runs
        recommended_model = similar_runs['best_model'].mode()
        if len(recommended_model) == 0:
            return None
        
        recommended_model = recommended_model.iloc[0]
        
        # Calculate confidence based on similarity scores
        avg_similarity = similar_runs['similarity'].mean()
        confidence = 1 / (1 + avg_similarity)
        
        # Get average expected score
        avg_score = similar_runs['best_score'].mean()
        
        print(f"   Found {len(similar_runs)} similar past runs")
        print(f"   Recommended model: {recommended_model} (confidence: {confidence:.2f})")
        
        return {
            'recommended_model': recommended_model,
            'confidence': float(confidence),
            'expected_score': float(avg_score),
            'similar_runs': similar_runs[
                ['best_model', 'best_score', 'training_time_sec', 'n_rows', 'n_cols']
            ].to_dict('records')
        }
    
    def store_experience(self, run_data: Dict):
        """
        Store completed run for future reference.
        
        Args:
            run_data: Dictionary with run metadata and results
        """
        conn = sqlite3.connect(str(self.db_path))
        
        # Prepare data for storage
        record = {
            'run_id': run_data.get('run_id', str(uuid.uuid4())),
            'timestamp': run_data.get('timestamp', datetime.now().isoformat()),
            'n_rows': run_data.get('n_rows', 0),
            'n_cols': run_data.get('n_cols', 0),
            'pct_categorical': run_data.get('pct_categorical', 0),
            'pct_numeric': run_data.get('pct_numeric', 0),
            'pct_missing': run_data.get('pct_missing', 0),
            'target_cardinality': run_data.get('target_cardinality', 0),
            'problem_type': run_data.get('problem_type', 'unknown'),
            'best_model': run_data.get('best_model', ''),
            'best_score': run_data.get('best_score', 0),
            'training_time_sec': run_data.get('training_time_sec', 0),
            'features_selected': run_data.get('features_selected', 0),
            'dataset_hash': run_data.get('dataset_hash', '')
        }
        
        # Convert complex types to JSON strings
        if 'class_balance' in run_data:
            record['class_balance'] = json.dumps(run_data['class_balance'])
        else:
            record['class_balance'] = '{}'
        
        if 'models_tried' in run_data:
            record['models_tried'] = json.dumps(run_data['models_tried'])
        else:
            record['models_tried'] = '[]'
        
        if 'hyperparameters' in run_data:
            record['hyperparameters'] = json.dumps(run_data['hyperparameters'])
        else:
            record['hyperparameters'] = '{}'
        
        # Insert record
        df = pd.DataFrame([record])
        df.to_sql('experiences', conn, if_exists='append', index=False)
        conn.close()
        
        print(f"   💾 Stored experience: {record['run_id'][:8]}...")
    
    def get_experience_count(self) -> int:
        """Get total number of stored experiences."""
        conn = sqlite3.connect(str(self.db_path))
        count = pd.read_sql('SELECT COUNT(*) as count FROM experiences', conn)['count'].iloc[0]
        conn.close()
        return count
    
    def get_all_experiences(self) -> pd.DataFrame:
        """Get all stored experiences as DataFrame."""
        conn = sqlite3.connect(str(self.db_path))
        df = pd.read_sql('SELECT * FROM experiences ORDER BY timestamp DESC', conn)
        conn.close()
        return df
