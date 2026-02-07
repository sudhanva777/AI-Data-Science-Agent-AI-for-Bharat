"""
Determinism and Seed Control Utilities.

Provides:
- Global seed setting for all libraries
- Seed context manager
- Reproducibility verification
"""

import os
import random
import numpy as np
from contextlib import contextmanager
from typing import Optional
import hashlib


# Default seed for reproducibility
DEFAULT_SEED = 42


def set_global_seeds(seed: int = DEFAULT_SEED):
    """
    Set random seeds for all libraries used in the pipeline.
    
    Args:
        seed: Random seed value
    
    Libraries configured:
    - Python random
    - NumPy
    - Environment variable for hash seed
    """
    # Python's random
    random.seed(seed)
    
    # NumPy (also used by sklearn internally)
    np.random.seed(seed)
    
    # Python hash seed (for dict ordering, etc.)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # Try to set for other libraries if available
    _set_optuna_seed(seed)
    _set_torch_seed(seed)
    _set_tensorflow_seed(seed)


def _set_optuna_seed(seed: int):
    """Set Optuna sampler seed if available."""
    try:
        import optuna
        # Optuna seeds are set per sampler, not globally
        # This ensures consistent behavior when creating TPESamplers
        os.environ['OPTUNA_SEED'] = str(seed)
    except ImportError:
        pass


def _set_torch_seed(seed: int):
    """Set PyTorch seeds if available."""
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def _set_tensorflow_seed(seed: int):
    """Set TensorFlow seeds if available."""
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def get_model_random_state(seed: int = DEFAULT_SEED, model_name: str = "") -> int:
    """
    Get consistent random state for a specific model.
    
    Different models get different but reproducible seeds based on their name.
    
    Args:
        seed: Base seed
        model_name: Model identifier
        
    Returns:
        Deterministic random state for this model
    """
    combined = f"{seed}_{model_name}"
    return int(hashlib.md5(combined.encode()).hexdigest()[:8], 16) % (2**31)


@contextmanager
def reproducible_context(seed: int = DEFAULT_SEED):
    """
    Context manager for reproducible code blocks.
    
    Usage:
        with reproducible_context(42):
            # All random operations here are reproducible
            result = train_model(data)
    """
    # Save current state
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    
    # Set seeds
    set_global_seeds(seed)
    
    try:
        yield
    finally:
        # Restore state
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def verify_determinism(func, *args, n_runs: int = 3, **kwargs) -> bool:
    """
    Verify that a function produces deterministic output.
    
    Args:
        func: Function to test
        *args: Function arguments
        n_runs: Number of runs to compare
        **kwargs: Function keyword arguments
        
    Returns:
        True if all runs produce identical output
    """
    results = []
    
    for _ in range(n_runs):
        set_global_seeds(DEFAULT_SEED)
        result = func(*args, **kwargs)
        results.append(_hash_result(result))
    
    return len(set(results)) == 1


def _hash_result(result) -> str:
    """Hash any result type for comparison."""
    import pandas as pd
    
    if isinstance(result, pd.DataFrame):
        return hashlib.md5(
            pd.util.hash_pandas_object(result).values.tobytes()
        ).hexdigest()
    elif isinstance(result, np.ndarray):
        return hashlib.md5(result.tobytes()).hexdigest()
    elif isinstance(result, dict):
        return hashlib.md5(str(sorted(result.items())).encode()).hexdigest()
    else:
        return hashlib.md5(str(result).encode()).hexdigest()


# Model-specific seed configurations
MODEL_SEED_PARAMS = {
    'RandomForest': 'random_state',
    'XGBoost': 'random_state',
    'LightGBM': 'random_state',
    'CatBoost': 'random_seed',
    'sklearn': 'random_state',
}


def add_seed_to_model_params(model_name: str, params: dict, seed: int = DEFAULT_SEED) -> dict:
    """
    Add appropriate seed parameter to model configuration.
    
    Args:
        model_name: Name of the model
        params: Existing parameters
        seed: Seed to add
        
    Returns:
        Updated parameters with seed
    """
    params = params.copy()
    
    # Determine parameter name
    for key, param_name in MODEL_SEED_PARAMS.items():
        if key.lower() in model_name.lower():
            params[param_name] = get_model_random_state(seed, model_name)
            break
    else:
        # Default to random_state
        params['random_state'] = get_model_random_state(seed, model_name)
    
    return params


# Optuna sampler factory with seed
def create_optuna_sampler(seed: int = DEFAULT_SEED):
    """Create seeded Optuna sampler."""
    try:
        from optuna.samplers import TPESampler
        return TPESampler(seed=seed)
    except ImportError:
        return None
