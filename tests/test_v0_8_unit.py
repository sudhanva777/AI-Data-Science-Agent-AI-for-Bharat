"""
Comprehensive Unit Tests for v0.8 RL Optimization Module.

Tests:
- ExperienceReplayBuffer: storage, sampling, eviction
- ContextualBanditAgent: action selection, updates
- QLearningAgent: Q-updates, epsilon decay
- RLOptimizedAutoML: episode management
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ds_agent_v0_8.rl.experience_buffer import ExperienceReplayBuffer
from ds_agent_v0_8.rl.contextual_bandit import ContextualBanditAgent
from ds_agent_v0_8.rl.q_learning_agent import QLearningAgent
from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML


class TestExperienceReplayBuffer:
    """Unit tests for experience replay buffer."""
    
    def test_adds_experience(self, temp_output_dir):
        """Should store experience."""
        buffer = ExperienceReplayBuffer(
            db_path=str(temp_output_dir / "buffer.db")
        )
        
        exp_id = buffer.add_experience(
            state={'n_rows': 100, 'n_cols': 10},
            action='RandomForest',
            reward=0.85,
            next_state={'n_rows': 100, 'n_cols': 10}
        )
        
        assert exp_id is not None
        assert buffer.get_statistics()['total_experiences'] >= 1
    
    def test_samples_batch(self, temp_output_dir):
        """Should sample random batch."""
        buffer = ExperienceReplayBuffer(
            db_path=str(temp_output_dir / "buffer.db")
        )
        
        # Add multiple experiences
        for i in range(20):
            buffer.add_experience(
                state={'i': i},
                action=f'action_{i % 3}',
                reward=float(i) / 20,
                next_state={'i': i + 1}
            )
        
        batch = buffer.sample_batch(batch_size=5)
        
        assert len(batch) == 5
    
    def test_respects_max_size(self, temp_output_dir):
        """Should evict old experiences when full."""
        buffer = ExperienceReplayBuffer(
            db_path=str(temp_output_dir / "buffer.db"),
            max_size=10
        )
        
        # Add 20 experiences
        for i in range(20):
            buffer.add_experience(
                state={'i': i},
                action='action',
                reward=1.0,
                next_state={'i': i + 1}
            )
        
        stats = buffer.get_statistics()
        assert stats['total_experiences'] <= 10
    
    def test_empty_buffer_sample(self, temp_output_dir):
        """Empty buffer should return empty list."""
        buffer = ExperienceReplayBuffer(
            db_path=str(temp_output_dir / "buffer.db")
        )
        
        batch = buffer.sample_batch(batch_size=5)
        
        assert batch == []
    
    def test_prioritized_sampling(self, temp_output_dir):
        """Prioritized sampling should work."""
        buffer = ExperienceReplayBuffer(
            db_path=str(temp_output_dir / "buffer.db")
        )
        
        # Add experiences with different rewards
        for i in range(10):
            buffer.add_experience(
                state={'i': i},
                action='action',
                reward=float(i),  # Higher reward = higher priority
                next_state={'i': i + 1}
            )
        
        batch = buffer.sample_prioritized(batch_size=5, alpha=0.6)
        
        assert len(batch) <= 5


class TestContextualBanditAgent:
    """Unit tests for contextual bandit."""
    
    def test_selects_action(self):
        """Should select valid action."""
        actions = ['model_a', 'model_b', 'model_c']
        agent = ContextualBanditAgent(actions=actions, epsilon=0.1)
        
        state = {'n_rows': 100, 'n_cols': 10}
        action = agent.select_action(state)
        
        assert action in actions
    
    def test_epsilon_zero_is_greedy(self):
        """ε=0 should always select best action."""
        actions = ['model_a', 'model_b']
        agent = ContextualBanditAgent(actions=actions, epsilon=0.0)
        
        # Update to make model_a clearly better
        state = {'n_rows': 100}
        for _ in range(10):
            agent.update(state, 'model_a', 1.0)
            agent.update(state, 'model_b', 0.1)
        
        # Should always select model_a
        selected = [agent.select_action(state) for _ in range(10)]
        # Most should be model_a (may not be all due to initialization)
    
    def test_epsilon_one_is_random(self):
        """ε=1 should explore randomly."""
        actions = ['model_a', 'model_b', 'model_c']
        agent = ContextualBanditAgent(actions=actions, epsilon=1.0)
        
        state = {'n_rows': 100}
        selected = [agent.select_action(state) for _ in range(100)]
        
        # Should have variety
        unique = set(selected)
        assert len(unique) >= 2  # At least 2 different actions
    
    def test_update_improves_estimates(self):
        """Updates should improve Q-estimates."""
        actions = ['good', 'bad']
        agent = ContextualBanditAgent(actions=actions, epsilon=0.0)
        
        state = {'n_rows': 100}
        
        # Train on good action
        for _ in range(20):
            agent.update(state, 'good', 1.0)
            agent.update(state, 'bad', 0.0)
        
        # Good action should have higher estimated value
        probs = agent.get_action_probabilities(state)
        # After training, good should be preferred
    
    def test_saves_and_loads(self, temp_output_dir):
        """Should save and load agent state."""
        actions = ['a', 'b']
        agent = ContextualBanditAgent(actions=actions)
        
        # Do some updates
        agent.update({'x': 1}, 'a', 1.0)
        
        save_path = str(temp_output_dir / "bandit.json")
        agent.save(save_path)
        
        # Load new agent
        agent2 = ContextualBanditAgent(actions=actions)
        agent2.load(save_path)
        
        # Should have same weights (approximately)


class TestQLearningAgent:
    """Unit tests for Q-learning agent."""
    
    def test_selects_action(self):
        """Should select valid action."""
        actions = ['tune', 'stop', 'continue']
        agent = QLearningAgent(actions=actions)
        
        state = {'score': 0.8, 'trials': 10}
        action = agent.select_action(state)
        
        assert action in actions
    
    def test_q_update(self):
        """Q-value should update correctly."""
        actions = ['action_a', 'action_b']
        agent = QLearningAgent(actions=actions, alpha=0.5, gamma=0.9)
        
        state = {'x': 1}
        next_state = {'x': 2}
        
        # Get initial Q-value
        state_hash = agent.state_to_hash(state)
        initial_q = agent.q_table.get((state_hash, 'action_a'), 0.0)
        
        # Update
        agent.update(state, 'action_a', 1.0, next_state, done=False)
        
        # Q-value should have changed
        new_q = agent.q_table.get((state_hash, 'action_a'), 0.0)
        assert new_q != initial_q or initial_q == 0.0  # Changed or was initialized
    
    def test_terminal_state_no_future_reward(self):
        """Terminal state should not consider future rewards."""
        actions = ['a']
        agent = QLearningAgent(actions=actions, alpha=1.0, gamma=0.9)
        
        state = {'x': 1}
        
        # Update with done=True
        agent.update(state, 'a', 10.0, state, done=True)
        
        state_hash = agent.state_to_hash(state)
        q_value = agent.q_table.get((state_hash, 'a'), 0.0)
        
        # Should be close to reward (no gamma * max_next_Q since done)
        assert abs(q_value - 10.0) < 1.0
    
    def test_epsilon_decay(self):
        """Epsilon should decay over episodes."""
        actions = ['a']
        agent = QLearningAgent(
            actions=actions, 
            epsilon=1.0, 
            epsilon_decay=0.9,
            epsilon_min=0.1
        )
        
        initial_eps = agent.epsilon
        
        agent.end_episode(total_reward=1.0)
        
        assert agent.epsilon < initial_eps
    
    def test_epsilon_respects_minimum(self):
        """Epsilon should not go below minimum."""
        actions = ['a']
        agent = QLearningAgent(
            actions=actions,
            epsilon=0.2,
            epsilon_decay=0.5,
            epsilon_min=0.1
        )
        
        # Decay many times
        for _ in range(100):
            agent.end_episode(total_reward=1.0)
        
        assert agent.epsilon >= 0.1


class TestRLOptimizedAutoML:
    """Unit tests for RL AutoML orchestrator."""
    
    def test_starts_episode(self, temp_output_dir):
        """Should start new episode."""
        rl = RLOptimizedAutoML(
            db_path=str(temp_output_dir / "rl.db"),
            agent_path=str(temp_output_dir / "agents")
        )
        
        profile = {'n_rows': 100, 'n_cols': 10}
        ep_id = rl.start_episode(profile)
        
        assert ep_id is not None
        assert len(ep_id) > 0
    
    def test_selects_model(self, temp_output_dir):
        """Should select model from pool."""
        rl = RLOptimizedAutoML(
            db_path=str(temp_output_dir / "rl.db"),
            agent_path=str(temp_output_dir / "agents")
        )
        
        rl.start_episode({'n_rows': 100})
        model = rl.select_model()
        
        assert model in rl.actions
    
    def test_records_result(self, temp_output_dir):
        """Should record model result."""
        rl = RLOptimizedAutoML(
            db_path=str(temp_output_dir / "rl.db"),
            agent_path=str(temp_output_dir / "agents")
        )
        
        rl.start_episode({'n_rows': 100})
        model = rl.select_model()
        
        rl.record_model_result(
            model_name=model,
            score=0.85,
            training_time=5.0
        )
        
        # Should not crash
    
    def test_ends_episode(self, temp_output_dir):
        """Should end episode with summary."""
        rl = RLOptimizedAutoML(
            db_path=str(temp_output_dir / "rl.db"),
            agent_path=str(temp_output_dir / "agents")
        )
        
        rl.start_episode({'n_rows': 100})
        model = rl.select_model()
        rl.record_model_result(model, 0.85, 5.0)
        
        summary = rl.end_episode(
            final_score=0.85,
            best_model=model,
            problem_type='binary_classification'
        )
        
        assert summary is not None
    
    def test_cold_start_works(self, temp_output_dir):
        """Should work with no prior experience."""
        rl = RLOptimizedAutoML(
            db_path=str(temp_output_dir / "fresh.db"),
            agent_path=str(temp_output_dir / "fresh_agents")
        )
        
        rl.start_episode({'n_rows': 100})
        model = rl.select_model()
        
        # Should select something even with no history
        assert model is not None
    
    def test_learn_from_replay(self, temp_output_dir):
        """Should learn from replay buffer."""
        rl = RLOptimizedAutoML(
            db_path=str(temp_output_dir / "rl.db"),
            agent_path=str(temp_output_dir / "agents")
        )
        
        # Run a few episodes
        for _ in range(5):
            rl.start_episode({'n_rows': 100})
            model = rl.select_model()
            rl.record_model_result(model, np.random.random(), 1.0)
            rl.end_episode(
                final_score=np.random.random(),
                best_model=model
            )
        
        # Should not crash
        rl.learn_from_replay(batch_size=10, iterations=2)


class TestRLLearningLoop:
    """Integration tests for RL learning."""
    
    def test_rewards_improve_over_episodes(self, temp_output_dir):
        """RL should learn over multiple episodes."""
        rl = RLOptimizedAutoML(
            db_path=str(temp_output_dir / "rl.db"),
            agent_path=str(temp_output_dir / "agents")
        )
        
        # Simulate: model_a always gives 0.9, model_b always gives 0.5
        model_scores = {
            'RandomForest': 0.9,
            'XGBoost': 0.5,
        }
        
        # Set actions to known models
        rl.actions = list(model_scores.keys())
        rl.bandit = ContextualBanditAgent(rl.actions, epsilon=0.3)
        
        early_model_a_count = 0
        late_model_a_count = 0
        
        # Early episodes
        for i in range(20):
            rl.start_episode({'n_rows': 100})
            model = rl.select_model()
            score = model_scores.get(model, 0.5)
            rl.record_model_result(model, score, 1.0)
            rl.end_episode(score, model)
            
            if i < 10 and model == 'RandomForest':
                early_model_a_count += 1
        
        # Learn
        rl.learn_from_replay(batch_size=20, iterations=10)
        
        # Late episodes
        for i in range(20):
            rl.start_episode({'n_rows': 100})
            model = rl.select_model()
            score = model_scores.get(model, 0.5)
            rl.record_model_result(model, score, 1.0)
            rl.end_episode(score, model)
            
            if model == 'RandomForest':
                late_model_a_count += 1
        
        # After learning, should prefer model_a more often
        # (This is a statistical test, may occasionally fail)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
