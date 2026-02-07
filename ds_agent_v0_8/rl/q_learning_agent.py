"""
AI Data Science Employee v0.8 - Q-Learning Agent

Tabular Q-Learning for sequential AutoML decisions:
- Multi-step decision making
- Experience replay integration
- Eligibility traces (optional)
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import json
from pathlib import Path


class QLearningAgent:
    """
    Q-Learning agent for sequential AutoML decisions.
    
    Learns optimal sequences of:
    - Feature engineering steps
    - Model selection
    - Hyperparameter choices
    """
    
    def __init__(
        self,
        actions: List[str],
        state_bins: int = 10,
        learning_rate: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 0.2,
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.01,
        use_eligibility_traces: bool = False,
        lambda_trace: float = 0.9
    ):
        """
        Initialize Q-Learning agent.
        
        Args:
            actions: List of possible actions
            state_bins: Number of bins for discretizing continuous states
            learning_rate: Learning rate (alpha)
            gamma: Discount factor
            epsilon: Initial exploration rate
            epsilon_decay: Epsilon decay per episode
            min_epsilon: Minimum exploration rate
            use_eligibility_traces: Use Q(λ) with traces
            lambda_trace: Trace decay parameter
        """
        self.actions = actions
        self.n_actions = len(actions)
        self.state_bins = state_bins
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.use_eligibility_traces = use_eligibility_traces
        self.lambda_trace = lambda_trace
        
        # Q-table: state_hash -> action -> Q-value
        self.q_table = defaultdict(lambda: defaultdict(float))
        
        # Eligibility traces
        self.traces = defaultdict(lambda: defaultdict(float))
        
        # Statistics
        self.total_episodes = 0
        self.total_steps = 0
        self.episode_rewards = []
    
    def state_to_hash(self, state: Dict) -> str:
        """
        Convert continuous state to discrete hash.
        
        Args:
            state: State dictionary
            
        Returns:
            Hashable state representation
        """
        # Extract key features
        features = []
        
        for key in ['n_rows', 'n_cols', 'pct_numeric', 'pct_missing', 'target_cardinality']:
            if key in state:
                value = state[key]
                # Discretize
                if key in ['n_rows', 'n_cols', 'target_cardinality']:
                    # Log scale binning
                    if value > 0:
                        value = int(np.log10(max(1, value)) * 2)
                    else:
                        value = 0
                else:
                    # Linear binning
                    value = int(value * self.state_bins)
                
                features.append(f"{key}:{value}")
        
        # Add problem type
        if 'problem_type' in state:
            features.append(f"pt:{state['problem_type']}")
        
        # Add current step
        if 'step' in state:
            features.append(f"s:{state['step']}")
        
        return '|'.join(sorted(features))
    
    def select_action(self, state: Dict) -> str:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state
            
        Returns:
            Selected action
        """
        self.total_steps += 1
        state_hash = self.state_to_hash(state)
        
        if np.random.random() < self.epsilon:
            # Explore
            return np.random.choice(self.actions)
        else:
            # Exploit
            q_values = [self.q_table[state_hash][a] for a in self.actions]
            
            # Handle ties randomly
            max_q = max(q_values)
            best_actions = [
                a for a, q in zip(self.actions, q_values) 
                if q == max_q
            ]
            
            return np.random.choice(best_actions)
    
    def update(
        self,
        state: Dict,
        action: str,
        reward: float,
        next_state: Dict,
        done: bool = False
    ):
        """
        Update Q-values based on SARS experience.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Resulting state
            done: Whether episode ended
        """
        state_hash = self.state_to_hash(state)
        next_hash = self.state_to_hash(next_state)
        
        # Current Q-value
        current_q = self.q_table[state_hash][action]
        
        # Next Q-value (max for Q-learning)
        if done:
            next_q = 0
        else:
            next_q = max(
                [self.q_table[next_hash][a] for a in self.actions],
                default=0
            )
        
        # TD target and error
        td_target = reward + self.gamma * next_q
        td_error = td_target - current_q
        
        if self.use_eligibility_traces:
            # Q(λ) update
            self.traces[state_hash][action] += 1
            
            for s in self.traces:
                for a in self.traces[s]:
                    self.q_table[s][a] += \
                        self.learning_rate * td_error * self.traces[s][a]
                    
                    if done:
                        self.traces[s][a] = 0
                    else:
                        self.traces[s][a] *= self.gamma * self.lambda_trace
        else:
            # Standard Q-learning update
            self.q_table[state_hash][action] += \
                self.learning_rate * td_error
    
    def update_batch(self, experiences: List[Dict]):
        """
        Update from batch of experiences.
        
        Args:
            experiences: List of experience dictionaries
        """
        for exp in experiences:
            self.update(
                state=exp['state'],
                action=exp['action'],
                reward=exp['reward'],
                next_state=exp['next_state'],
                done=exp.get('done', False)
            )
    
    def end_episode(self, total_reward: float):
        """
        End current episode and decay epsilon.
        
        Args:
            total_reward: Total episode reward
        """
        self.total_episodes += 1
        self.episode_rewards.append(total_reward)
        
        # Decay epsilon
        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay
        )
        
        # Clear traces if using
        if self.use_eligibility_traces:
            self.traces = defaultdict(lambda: defaultdict(float))
    
    def get_policy(self, state: Dict) -> Dict[str, float]:
        """
        Get action probabilities under current policy.
        
        Args:
            state: State to evaluate
            
        Returns:
            Action -> probability mapping
        """
        state_hash = self.state_to_hash(state)
        q_values = [self.q_table[state_hash][a] for a in self.actions]
        
        # Epsilon-greedy probabilities
        probs = {}
        max_q = max(q_values) if q_values else 0
        n_best = sum(1 for q in q_values if q == max_q)
        
        for action, q in zip(self.actions, q_values):
            if q == max_q:
                probs[action] = (1 - self.epsilon) / n_best + self.epsilon / self.n_actions
            else:
                probs[action] = self.epsilon / self.n_actions
        
        return probs
    
    def get_best_action(self, state: Dict) -> Tuple[str, float]:
        """Get best action without exploration."""
        state_hash = self.state_to_hash(state)
        q_values = [(a, self.q_table[state_hash][a]) for a in self.actions]
        
        best = max(q_values, key=lambda x: x[1])
        return best
    
    def save(self, path: str):
        """Save agent to file."""
        save_data = {
            'actions': self.actions,
            'state_bins': self.state_bins,
            'learning_rate': self.learning_rate,
            'gamma': self.gamma,
            'epsilon': self.epsilon,
            'epsilon_decay': self.epsilon_decay,
            'min_epsilon': self.min_epsilon,
            'total_episodes': self.total_episodes,
            'total_steps': self.total_steps,
            'episode_rewards': self.episode_rewards[-100:],  # Keep last 100
            'q_table': {
                s: dict(a_vals) 
                for s, a_vals in self.q_table.items()
            }
        }
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(save_data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'QLearningAgent':
        """Load agent from file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        agent = cls(
            actions=data['actions'],
            state_bins=data['state_bins'],
            learning_rate=data['learning_rate'],
            gamma=data['gamma'],
            epsilon=data['epsilon'],
            epsilon_decay=data['epsilon_decay'],
            min_epsilon=data['min_epsilon']
        )
        
        agent.total_episodes = data['total_episodes']
        agent.total_steps = data['total_steps']
        agent.episode_rewards = data['episode_rewards']
        
        for s, a_vals in data['q_table'].items():
            for a, q in a_vals.items():
                agent.q_table[s][a] = q
        
        return agent
    
    def get_statistics(self) -> Dict:
        """Get agent statistics."""
        return {
            'total_episodes': self.total_episodes,
            'total_steps': self.total_steps,
            'epsilon': self.epsilon,
            'q_table_size': len(self.q_table),
            'avg_reward_last_10': np.mean(self.episode_rewards[-10:]) if self.episode_rewards else 0
        }
