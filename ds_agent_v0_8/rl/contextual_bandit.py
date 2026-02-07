"""
AI Data Science Employee v0.8 - Contextual Bandit Agent

Contextual bandit for model selection:
- State: Dataset meta-features
- Actions: Available models
- Epsilon-greedy exploration
- UCB (Upper Confidence Bound) option
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import json
from pathlib import Path


class ContextualBanditAgent:
    """
    Contextual bandit for AutoML model selection.
    
    Uses dataset features (context) to select models (arms).
    Learns which models work best for which types of datasets.
    """
    
    def __init__(
        self,
        actions: List[str],
        state_dim: int = 10,
        epsilon: float = 0.1,
        learning_rate: float = 0.1,
        use_ucb: bool = False,
        c: float = 2.0
    ):
        """
        Initialize the bandit agent.
        
        Args:
            actions: List of possible actions (model names)
            state_dim: Dimension of state features
            epsilon: Exploration rate for epsilon-greedy
            learning_rate: Learning rate for Q-value updates
            use_ucb: Use UCB instead of epsilon-greedy
            c: UCB exploration constant
        """
        self.actions = actions
        self.n_actions = len(actions)
        self.state_dim = state_dim
        self.epsilon = epsilon
        self.learning_rate = learning_rate
        self.use_ucb = use_ucb
        self.c = c
        
        # Q-values: linear model for each action
        # Q(s, a) = w_a^T * s
        self.weights = {
            action: np.zeros(state_dim) for action in actions
        }
        
        # Action counts for UCB
        self.action_counts = defaultdict(int)
        self.total_steps = 0
        
        # Experience tracking
        self.history = []
    
    def state_to_features(self, state: Dict) -> np.ndarray:
        """
        Convert state dictionary to feature vector.
        
        Args:
            state: Dataset meta-features dictionary
            
        Returns:
            Feature vector
        """
        features = np.zeros(self.state_dim)
        
        # Standard features
        feature_map = {
            'n_rows': 0,
            'n_cols': 1,
            'pct_numeric': 2,
            'pct_categorical': 3,
            'pct_missing': 4,
            'target_cardinality': 5,
            'avg_skewness': 6,
            'avg_kurtosis': 7,
            'is_imbalanced': 8,
            'n_features_selected': 9
        }
        
        for key, idx in feature_map.items():
            if key in state and idx < self.state_dim:
                value = state[key]
                if isinstance(value, bool):
                    value = float(value)
                elif isinstance(value, (int, float)):
                    features[idx] = float(value)
        
        # Normalize features
        features = self._normalize_features(features)
        
        return features
    
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """Normalize features to reasonable ranges."""
        # Log transform large values
        for i in [0, 1, 5]:  # n_rows, n_cols, target_cardinality
            if features[i] > 0:
                features[i] = np.log1p(features[i])
        
        # Clip to prevent extreme values
        features = np.clip(features, -10, 10)
        
        return features
    
    def select_action(self, state: Dict) -> str:
        """
        Select action based on current policy.
        
        Args:
            state: Current state dictionary
            
        Returns:
            Selected action (model name)
        """
        features = self.state_to_features(state)
        self.total_steps += 1
        
        if self.use_ucb:
            return self._select_ucb(features)
        else:
            return self._select_epsilon_greedy(features)
    
    def _select_epsilon_greedy(self, features: np.ndarray) -> str:
        """Epsilon-greedy action selection."""
        if np.random.random() < self.epsilon:
            # Explore: random action
            action = np.random.choice(self.actions)
        else:
            # Exploit: best expected action
            q_values = self._compute_q_values(features)
            best_idx = np.argmax(q_values)
            action = self.actions[best_idx]
        
        self.action_counts[action] += 1
        return action
    
    def _select_ucb(self, features: np.ndarray) -> str:
        """UCB action selection."""
        q_values = self._compute_q_values(features)
        
        ucb_values = np.zeros(self.n_actions)
        for i, action in enumerate(self.actions):
            count = max(1, self.action_counts[action])
            exploration_bonus = self.c * np.sqrt(np.log(self.total_steps) / count)
            ucb_values[i] = q_values[i] + exploration_bonus
        
        best_idx = np.argmax(ucb_values)
        action = self.actions[best_idx]
        self.action_counts[action] += 1
        
        return action
    
    def _compute_q_values(self, features: np.ndarray) -> np.ndarray:
        """Compute Q-values for all actions."""
        q_values = np.array([
            np.dot(self.weights[action], features)
            for action in self.actions
        ])
        return q_values
    
    def update(self, state: Dict, action: str, reward: float):
        """
        Update policy based on observed reward.
        
        Args:
            state: State when action was taken
            action: Action taken
            reward: Reward received
        """
        features = self.state_to_features(state)
        
        # Current Q-value
        current_q = np.dot(self.weights[action], features)
        
        # TD error
        td_error = reward - current_q
        
        # Update weights (gradient descent)
        self.weights[action] += self.learning_rate * td_error * features
        
        # Store in history
        self.history.append({
            'state': state,
            'action': action,
            'reward': reward,
            'td_error': td_error
        })
    
    def get_action_probabilities(self, state: Dict) -> Dict[str, float]:
        """Get probability distribution over actions."""
        features = self.state_to_features(state)
        q_values = self._compute_q_values(features)
        
        if self.use_ucb:
            # Softmax over Q-values
            exp_q = np.exp(q_values - np.max(q_values))
            probs = exp_q / exp_q.sum()
        else:
            # Epsilon-greedy probabilities
            probs = np.ones(self.n_actions) * (self.epsilon / self.n_actions)
            best_idx = np.argmax(q_values)
            probs[best_idx] += (1 - self.epsilon)
        
        return dict(zip(self.actions, probs.tolist()))
    
    def get_best_action(self, state: Dict) -> Tuple[str, float]:
        """Get best action and its Q-value (no exploration)."""
        features = self.state_to_features(state)
        q_values = self._compute_q_values(features)
        
        best_idx = np.argmax(q_values)
        return self.actions[best_idx], q_values[best_idx]
    
    def save(self, path: str):
        """Save agent to file."""
        save_data = {
            'actions': self.actions,
            'state_dim': self.state_dim,
            'epsilon': self.epsilon,
            'learning_rate': self.learning_rate,
            'use_ucb': self.use_ucb,
            'c': self.c,
            'weights': {k: v.tolist() for k, v in self.weights.items()},
            'action_counts': dict(self.action_counts),
            'total_steps': self.total_steps
        }
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(save_data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'ContextualBanditAgent':
        """Load agent from file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        agent = cls(
            actions=data['actions'],
            state_dim=data['state_dim'],
            epsilon=data['epsilon'],
            learning_rate=data['learning_rate'],
            use_ucb=data.get('use_ucb', False),
            c=data.get('c', 2.0)
        )
        
        agent.weights = {k: np.array(v) for k, v in data['weights'].items()}
        agent.action_counts = defaultdict(int, data['action_counts'])
        agent.total_steps = data['total_steps']
        
        return agent
    
    def decay_epsilon(self, decay_rate: float = 0.99, min_epsilon: float = 0.01):
        """Decay exploration rate."""
        self.epsilon = max(min_epsilon, self.epsilon * decay_rate)
    
    def get_statistics(self) -> Dict:
        """Get agent statistics."""
        return {
            'total_steps': self.total_steps,
            'epsilon': self.epsilon,
            'action_counts': dict(self.action_counts),
            'history_length': len(self.history)
        }
