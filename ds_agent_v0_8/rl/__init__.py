"""RL submodule for v0.8"""

from ds_agent_v0_8.rl.experience_buffer import ExperienceReplayBuffer
from ds_agent_v0_8.rl.contextual_bandit import ContextualBanditAgent
from ds_agent_v0_8.rl.q_learning_agent import QLearningAgent
from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML

__all__ = [
    "ExperienceReplayBuffer",
    "ContextualBanditAgent",
    "QLearningAgent",
    "RLOptimizedAutoML"
]
