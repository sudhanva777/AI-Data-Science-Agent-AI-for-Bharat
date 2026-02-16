"""
AI Data Science Employee – Global Pipeline Context
====================================================
Thread-safe singleton that holds shared runtime state
accessible from any pipeline stage.

Usage
-----
    from ds_agent_v0_6.utils.context_manager import create_context, get_context

    # Pipeline entry point
    create_context(run_dir="outputs/run_2026_02_12_1730", target_column="price")

    # Any downstream module
    ctx = get_context()
    print(ctx.target_column)
"""

from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Dict, Optional


@dataclass
class PipelineContext:
    """Shared runtime state for the entire ML pipeline."""

    run_dir: Optional[str] = None
    target_column: Optional[str] = None
    problem_type: Optional[str] = None
    dataset_metadata: Optional[Dict[str, Any]] = field(default_factory=dict)
    selected_model: Optional[str] = None


# ── module-level singleton state ────────────────────────────────────
_context: Optional[PipelineContext] = None
_lock: Lock = Lock()


def create_context(**kwargs: Any) -> PipelineContext:
    """Initialise (or re-initialise) the global pipeline context.

    Parameters are forwarded directly to :class:`PipelineContext`.
    Thread-safe: concurrent calls are serialised via a module-level lock.

    Returns
    -------
    PipelineContext
        The newly created context instance.
    """
    global _context
    with _lock:
        _context = PipelineContext(**kwargs)
    print("🧠 Pipeline context initialized")
    return _context


def get_context() -> PipelineContext:
    """Return the current pipeline context.

    Raises
    ------
    RuntimeError
        If :func:`create_context` has not been called yet.
    """
    if _context is None:
        raise RuntimeError(
            "Pipeline context not initialised. Call create_context() first."
        )
    return _context
