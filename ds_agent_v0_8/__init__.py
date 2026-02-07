"""
AI Data Science Employee v0.8 - RL Optimization Module

Self-improving AutoML with reinforcement learning:
- Experience replay buffer for SARS storage
- Contextual bandits for model selection
- Q-learning for sequential decisions
- RL-optimized AutoML orchestration
"""

from ds_agent_v0_8.rl.experience_buffer import ExperienceReplayBuffer
from ds_agent_v0_8.rl.contextual_bandit import ContextualBanditAgent
from ds_agent_v0_8.rl.q_learning_agent import QLearningAgent
from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML

__version__ = "0.8.0"
__all__ = [
    "ExperienceReplayBuffer",
    "ContextualBanditAgent",
    "QLearningAgent",
    "RLOptimizedAutoML"
]
