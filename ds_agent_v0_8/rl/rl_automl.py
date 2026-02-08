"""
AI Data Science Employee v0.8 - RL-Optimized AutoML

Integrates RL agents with AutoML pipeline:
- Uses contextual bandits for model selection
- Uses Q-learning for sequential decisions
- Stores experiences for continuous improvement
"""

import time
import uuid
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

from ds_agent_v0_8.rl.experience_buffer import ExperienceReplayBuffer
from ds_agent_v0_8.rl.contextual_bandit import ContextualBanditAgent
from ds_agent_v0_8.rl.q_learning_agent import QLearningAgent


class RLOptimizedAutoML:
    """
    RL-guided AutoML pipeline.
    
    Uses reinforcement learning to:
    1. Select which models to try (contextual bandit)
    2. Choose hyperparameter search strategies (Q-learning)
    3. Learn from past experiences to improve over time
    """
    
    def __init__(
        self,
        actions: List[str] = None,
        db_path: str = 'databases/rl_experience.db',
        agent_path: str = 'models/rl_agents/',
        epsilon: float = 0.1,
        learning_rate: float = 0.1
    ):
        """
        Initialize RL-optimized AutoML.
        
        Args:
            actions: List of model actions
            db_path: Path to experience database
            agent_path: Directory for saving agents
            epsilon: Exploration rate
            learning_rate: Learning rate for agents
        """
        self.actions = actions or [
            'LogisticRegression', 'Ridge', 'RandomForest',
            'GradientBoosting', 'XGBoost', 'LightGBM', 'CatBoost'
        ]
        
        self.agent_path = Path(agent_path)
        self.agent_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.experience_buffer = ExperienceReplayBuffer(db_path)
        
        self.bandit = ContextualBanditAgent(
            actions=self.actions,
            epsilon=epsilon,
            learning_rate=learning_rate
        )
        
        self.q_agent = QLearningAgent(
            actions=['tune_more', 'stop_early', 'try_ensemble', 'continue'],
            learning_rate=learning_rate,
            epsilon=epsilon
        )
        
        # Try to load existing agents
        self._load_agents()
        
        # Current episode tracking
        self.current_episode_id = None
        self.current_step = 0
        self.episode_experiences = []
    
    def _load_agents(self):
        """Load pre-trained agents if available."""
        bandit_path = self.agent_path / 'bandit.json'
        q_path = self.agent_path / 'q_agent.json'
        
        if bandit_path.exists():
            try:
                self.bandit = ContextualBanditAgent.load(str(bandit_path))
                print("📚 Loaded pre-trained bandit agent")
            except:
                pass
        
        if q_path.exists():
            try:
                self.q_agent = QLearningAgent.load(str(q_path))
                print("📚 Loaded pre-trained Q-learning agent")
            except:
                pass
    
    def save_agents(self):
        """Save trained agents."""
        self.bandit.save(str(self.agent_path / 'bandit.json'))
        self.q_agent.save(str(self.agent_path / 'q_agent.json'))
        print("💾 Saved RL agents")
    
    def start_episode(self, dataset_profile: Dict) -> str:
        """
        Start a new AutoML episode.
        
        Args:
            dataset_profile: Meta-features of the dataset
            
        Returns:
            Episode ID
        """
        self.current_episode_id = str(uuid.uuid4())
        self.current_step = 0
        self.episode_experiences = []
        self.current_state = dataset_profile.copy()
        
        print(f"\n🎮 Starting RL episode: {self.current_episode_id[:8]}...")
        
        return self.current_episode_id
    
    def select_model(self, state: Dict = None) -> str:
        """
        Use bandit to select next model to try.
        
        Args:
            state: Current state (uses stored state if None)
            
        Returns:
            Selected model name
        """
        if state is None:
            state = self.current_state
        
        model = self.bandit.select_action(state)
        print(f"   🎯 Bandit selected: {model}")
        
        return model
    
    def select_strategy(self, state: Dict = None) -> str:
        """
        Use Q-learning to select training strategy.
        
        Args:
            state: Current state
            
        Returns:
            Strategy action
        """
        if state is None:
            state = self.current_state
        
        strategy = self.q_agent.select_action(state)
        print(f"   🎲 Q-agent strategy: {strategy}")
        
        return strategy
    
    def record_model_result(
        self,
        model_name: str,
        score: float,
        training_time: float,
        state: Dict = None
    ):
        """
        Record result of trying a model.
        
        Args:
            model_name: Model that was tried
            score: Achieved score
            training_time: Time taken
            state: State when action was taken
        """
        if state is None:
            state = self.current_state
        
        # Calculate reward (score-based with time penalty)
        reward = score - (training_time / 100) * 0.1  # Small time penalty
        
        # Create next state
        next_state = state.copy()
        next_state['last_model'] = model_name
        next_state['last_score'] = score
        next_state['step'] = self.current_step + 1
        
        # Store experience
        self.experience_buffer.add_experience(
            state=state,
            action=model_name,
            reward=reward,
            next_state=next_state,
            episode_id=self.current_episode_id,
            step=self.current_step,
            metadata={'training_time': training_time, 'score': score}
        )
        
        # Update bandit
        self.bandit.update(state, model_name, reward)
        
        # Track locally
        self.episode_experiences.append({
            'state': state,
            'action': model_name,
            'reward': reward,
            'score': score
        })
        
        self.current_state = next_state
        self.current_step += 1
        
        print(f"   📝 Recorded: {model_name} -> score={score:.4f}, reward={reward:.4f}")
    
    def record_strategy_result(
        self,
        strategy: str,
        improvement: float,
        state: Dict = None
    ):
        """
        Record result of a strategy decision.
        
        Args:
            strategy: Strategy action taken
            improvement: Score improvement achieved
            state: State when decision was made
        """
        if state is None:
            state = self.current_state
        
        reward = improvement * 10  # Scale improvement to reward
        
        next_state = state.copy()
        next_state['last_strategy'] = strategy
        next_state['improvement'] = improvement
        
        # Update Q-agent
        self.q_agent.update(state, strategy, reward, next_state)
        
        self.current_state = next_state
    
    def end_episode(
        self,
        final_score: float,
        best_model: str,
        problem_type: str = None
    ) -> Dict:
        """
        End current episode and finalize learning.
        
        Args:
            final_score: Best score achieved
            best_model: Best model selected
            problem_type: Type of problem
            
        Returns:
            Episode summary
        """
        # Calculate total reward
        total_reward = sum(exp['reward'] for exp in self.episode_experiences)
        
        # Store episode in buffer
        self.experience_buffer.end_episode(
            episode_id=self.current_episode_id,
            total_reward=total_reward,
            final_score=final_score,
            best_model=best_model,
            problem_type=problem_type
        )
        
        # End Q-learning episode
        self.q_agent.end_episode(total_reward)
        
        # Decay exploration
        self.bandit.decay_epsilon()
        
        # Save agents periodically
        if self.q_agent.total_episodes % 5 == 0:
            self.save_agents()
        
        summary = {
            'episode_id': self.current_episode_id,
            'steps': self.current_step,
            'total_reward': total_reward,
            'final_score': final_score,
            'best_model': best_model,
            'bandit_epsilon': self.bandit.epsilon,
            'q_epsilon': self.q_agent.epsilon
        }
        
        print(f"\n✅ Episode complete: score={final_score:.4f}, reward={total_reward:.4f}")
        
        return summary
    
    def learn_from_replay(self, batch_size: int = 32, iterations: int = 5):
        """
        Learn from past experiences (experience replay).
        
        Args:
            batch_size: Number of experiences per batch
            iterations: Number of update iterations
        """
        print(f"\n📚 Learning from replay ({iterations} iterations)...")
        
        for i in range(iterations):
            batch = self.experience_buffer.sample_batch(batch_size)
            
            if not batch:
                print("   No experiences to learn from")
                return
            
            for exp in batch:
                self.bandit.update(
                    exp['state'],
                    exp['action'],
                    exp['reward']
                )
            
            self.q_agent.update_batch(batch)
        
        print(f"   Learned from {len(batch) * iterations} experiences")
    
    def get_model_recommendations(self, state: Dict) -> List[Tuple[str, float]]:
        """
        Get ranked model recommendations for a dataset.
        
        Args:
            state: Dataset profile
            
        Returns:
            List of (model, probability) tuples
        """
        probs = self.bandit.get_action_probabilities(state)
        
        ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        
        return ranked
    
    def get_statistics(self) -> Dict:
        """Get comprehensive RL statistics."""
        return {
            'buffer': self.experience_buffer.get_statistics(),
            'bandit': self.bandit.get_statistics(),
            'q_agent': self.q_agent.get_statistics()
        }
    
    def run_optimized_selection(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        problem_type: str,
        model_pool,
        trainer,
        max_models: int = 5
    ) -> Dict:
        """
        Run RL-optimized model selection.
        
        Integrates with v0.7 AutoML components.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            problem_type: Problem type
            model_pool: ModelPoolManager instance
            trainer: TwoStageTrainer instance
            max_models: Maximum models to try
            
        Returns:
            Results dictionary
        """
        from ds_agent_v0_7.automl.meta_learner import MetaLearner
        
        # Create dataset profile
        meta = MetaLearner()
        profile = meta.profile_dataset(X, y, problem_type)
        
        # Start episode
        self.start_episode(profile)
        
        results = {}
        
        for i in range(max_models):
            # RL selects model
            model_name = self.select_model()
            
            if model_name not in model_pool.models:
                continue
            
            # Train model (simplified - integrate with full trainer in practice)
            model = model_pool.get_model(model_name)
            
            if model is None:
                continue
            
            try:
                from sklearn.model_selection import cross_val_score
                from sklearn.base import clone
                
                start = time.time()
                
                X_clean = X.copy()
                # Select only numeric columns for imputation and training
                numeric_cols = X_clean.select_dtypes(include=[np.number]).columns
                X_clean[numeric_cols] = X_clean[numeric_cols].replace([np.inf, -np.inf], np.nan)
                X_clean[numeric_cols] = X_clean[numeric_cols].fillna(X_clean[numeric_cols].median())
                X_clean = X_clean.select_dtypes(include=[np.number])
                
                scores = cross_val_score(
                    clone(model), X_clean, y,
                    cv=3, n_jobs=-1,
                    scoring='roc_auc' if 'classification' in problem_type else 'neg_root_mean_squared_error'
                )
                
                score = scores.mean()
                training_time = time.time() - start
                
                results[model_name] = {
                    'score': score,
                    'time': training_time
                }
                
                # Record for RL
                self.record_model_result(model_name, score, training_time)
                
            except Exception as e:
                print(f"   ⚠️ {model_name} failed: {e}")
        
        # Find best
        if results:
            best = max(results.items(), key=lambda x: x[1]['score'])
            best_model, best_result = best
            
            # End episode
            summary = self.end_episode(
                final_score=best_result['score'],
                best_model=best_model,
                problem_type=problem_type
            )
            
            return {
                'results': results,
                'best_model': best_model,
                'best_score': best_result['score'],
                'episode_summary': summary
            }
        
        return {'results': {}, 'error': 'No models trained'}
