"""
Unit tests for AI Data Science Employee v0.8 - RL Optimization
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import tempfile

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ds_agent_v0_8.rl.experience_buffer import ExperienceReplayBuffer
from ds_agent_v0_8.rl.contextual_bandit import ContextualBanditAgent
from ds_agent_v0_8.rl.q_learning_agent import QLearningAgent
from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML


class TestExperienceReplayBuffer:
    """Test experience buffer."""
    
    @pytest.fixture
    def buffer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / 'test_exp.db'
            yield ExperienceReplayBuffer(db_path=str(db_path))
    
    def test_add_experience(self, buffer):
        """Should add experience to buffer."""
        state = {'n_rows': 100, 'n_cols': 10}
        action = 'XGBoost'
        reward = 0.85
        next_state = {'n_rows': 100, 'last_model': 'XGBoost'}
        
        ep_id = buffer.add_experience(state, action, reward, next_state)
        
        assert ep_id is not None
        stats = buffer.get_statistics()
        assert stats['total_experiences'] == 1
    
    def test_sample_batch(self, buffer):
        """Should sample batch of experiences."""
        # Add multiple experiences
        for i in range(10):
            buffer.add_experience(
                state={'step': i},
                action='model_' + str(i % 3),
                reward=np.random.random(),
                next_state={'step': i + 1}
            )
        
        batch = buffer.sample_batch(5)
        
        assert len(batch) == 5
        assert 'state' in batch[0]
        assert 'action' in batch[0]
    
    def test_max_size_enforcement(self, buffer):
        """Should enforce max buffer size."""
        buffer.max_size = 5
        
        for i in range(10):
            buffer.add_experience(
                state={'i': i},
                action='a',
                reward=1,
                next_state={'i': i+1}
            )
        
        stats = buffer.get_statistics()
        assert stats['total_experiences'] <= 5
    
    def test_episode_tracking(self, buffer):
        """Should track episodes separately."""
        ep1 = buffer.add_experience({'s': 1}, 'a', 1, {'s': 2}, episode_id='ep1')
        buffer.add_experience({'s': 2}, 'b', 2, {'s': 3}, episode_id='ep1')
        
        ep_experiences = buffer.get_episode('ep1')
        assert len(ep_experiences) == 2


class TestContextualBanditAgent:
    """Test contextual bandit agent."""
    
    @pytest.fixture
    def bandit(self):
        return ContextualBanditAgent(
            actions=['XGBoost', 'LightGBM', 'RandomForest'],
            epsilon=0.1
        )
    
    def test_select_action(self, bandit):
        """Should select valid action."""
        state = {'n_rows': 1000, 'n_cols': 20, 'pct_numeric': 0.8}
        
        action = bandit.select_action(state)
        
        assert action in bandit.actions
    
    def test_update_policy(self, bandit):
        """Should update policy on reward."""
        state = {'n_rows': 100, 'pct_numeric': 0.5}
        action = 'XGBoost'
        reward = 0.9
        
        # Get initial weights
        initial_weights = bandit.weights[action].copy()
        
        # Update
        bandit.update(state, action, reward)
        
        # Weights should change
        assert not np.allclose(bandit.weights[action], initial_weights)
    
    def test_get_probabilities(self, bandit):
        """Should return valid probability distribution."""
        state = {'n_rows': 500}
        
        probs = bandit.get_action_probabilities(state)
        
        assert len(probs) == 3
        assert abs(sum(probs.values()) - 1.0) < 0.01
    
    def test_epsilon_decay(self, bandit):
        """Should decay epsilon."""
        initial_eps = bandit.epsilon
        
        bandit.decay_epsilon(0.9)
        
        assert bandit.epsilon < initial_eps
    
    def test_save_load(self, bandit):
        """Should save and load agent."""
        # Train a bit
        for _ in range(10):
            state = {'n_rows': np.random.randint(100, 1000)}
            action = bandit.select_action(state)
            bandit.update(state, action, np.random.random())
        
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            bandit.save(f.name)
            loaded = ContextualBanditAgent.load(f.name)
        
        assert loaded.total_steps == bandit.total_steps


class TestQLearningAgent:
    """Test Q-learning agent."""
    
    @pytest.fixture
    def agent(self):
        return QLearningAgent(
            actions=['tune', 'stop', 'ensemble'],
            epsilon=0.2,
            learning_rate=0.1
        )
    
    def test_select_action(self, agent):
        """Should select valid action."""
        state = {'step': 0, 'problem_type': 'binary_classification'}
        
        action = agent.select_action(state)
        
        assert action in agent.actions
    
    def test_update_q_values(self, agent):
        """Should update Q-values."""
        state = {'step': 0}
        action = 'tune'
        next_state = {'step': 1}
        
        # Get initial Q
        state_hash = agent.state_to_hash(state)
        initial_q = agent.q_table[state_hash][action]
        
        # Update
        agent.update(state, action, 1.0, next_state)
        
        # Q should change
        new_q = agent.q_table[state_hash][action]
        assert new_q != initial_q
    
    def test_batch_update(self, agent):
        """Should update from batch of experiences."""
        experiences = [
            {'state': {'s': i}, 'action': 'tune', 'reward': 1, 
             'next_state': {'s': i+1}, 'done': False}
            for i in range(5)
        ]
        
        agent.update_batch(experiences)
        
        assert agent.total_steps > 0
    
    def test_epsilon_decay_on_episode_end(self, agent):
        """Should decay epsilon at episode end."""
        initial_eps = agent.epsilon
        
        agent.end_episode(1.0)
        
        assert agent.epsilon < initial_eps
        assert agent.total_episodes == 1


class TestRLOptimizedAutoML:
    """Test RL-optimized AutoML integration."""
    
    @pytest.fixture
    def rl_automl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield RLOptimizedAutoML(
                db_path=str(Path(tmpdir) / 'test.db'),
                agent_path=str(Path(tmpdir) / 'agents')
            )
    
    def test_start_episode(self, rl_automl):
        """Should start new episode."""
        profile = {'n_rows': 1000, 'n_cols': 20}
        
        ep_id = rl_automl.start_episode(profile)
        
        assert ep_id is not None
        assert rl_automl.current_step == 0
    
    def test_select_model(self, rl_automl):
        """Should select model from available actions."""
        rl_automl.start_episode({'n_rows': 500})
        
        model = rl_automl.select_model()
        
        assert model in rl_automl.actions
    
    def test_record_result(self, rl_automl):
        """Should record model result."""
        rl_automl.start_episode({'n_rows': 500})
        
        rl_automl.record_model_result(
            model_name='XGBoost',
            score=0.85,
            training_time=5.0
        )
        
        assert rl_automl.current_step == 1
        assert len(rl_automl.episode_experiences) == 1
    
    def test_end_episode(self, rl_automl):
        """Should end episode and return summary."""
        rl_automl.start_episode({'n_rows': 500})
        rl_automl.record_model_result('XGBoost', 0.85, 5.0)
        
        summary = rl_automl.end_episode(
            final_score=0.85,
            best_model='XGBoost',
            problem_type='binary_classification'
        )
        
        assert 'total_reward' in summary
        assert summary['best_model'] == 'XGBoost'
    
    def test_get_recommendations(self, rl_automl):
        """Should provide ranked recommendations."""
        state = {'n_rows': 1000, 'pct_numeric': 0.9}
        
        recommendations = rl_automl.get_model_recommendations(state)
        
        assert len(recommendations) == len(rl_automl.actions)
        assert all(isinstance(r[1], float) for r in recommendations)


class TestIntegration:
    """Integration tests for v0.8 RL pipeline."""
    
    def test_full_rl_learning_loop(self):
        """Test complete RL learning cycle."""
        with tempfile.TemporaryDirectory() as tmpdir:
            rl = RLOptimizedAutoML(
                db_path=str(Path(tmpdir) / 'test.db'),
                agent_path=str(Path(tmpdir) / 'agents')
            )
            
            # Simulate multiple episodes
            for episode in range(3):
                profile = {
                    'n_rows': np.random.randint(100, 10000),
                    'n_cols': np.random.randint(5, 50),
                    'pct_numeric': np.random.random()
                }
                
                rl.start_episode(profile)
                
                # Try a few models
                for step in range(3):
                    model = rl.select_model()
                    score = np.random.random() * 0.3 + 0.5  # 0.5-0.8
                    rl.record_model_result(model, score, np.random.random() * 10)
                
                rl.end_episode(
                    final_score=0.75,
                    best_model='XGBoost'
                )
            
            # Learn from replay
            rl.learn_from_replay(batch_size=10, iterations=2)
            
            # Check statistics
            stats = rl.get_statistics()
            assert stats['buffer']['total_experiences'] >= 9
            assert stats['q_agent']['total_episodes'] == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
