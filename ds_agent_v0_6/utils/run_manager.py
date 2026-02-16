"""
AI Data Science Employee – Lightweight Run Manager
====================================================
Creates a unique, timestamped run directory and provides
global helpers for artifact path resolution.

Usage
-----
    from ds_agent_v0_6.utils.run_manager import (
        create_run_dir,
        get_run_dir,
        get_artifact_path,
    )

    # At pipeline start
    create_run_dir()                        # outputs/run_2026_02_12_1730

    # Anywhere a file needs to be saved
    path = get_artifact_path("model.pkl")   # outputs/run_2026_02_12_1730/model.pkl
"""

from pathlib import Path
from datetime import datetime

# ── module-level state ──────────────────────────────────────────────
_current_run_dir: Path | None = None


def create_run_dir(base_dir: str = "outputs") -> Path:
    """Create a unique run directory using the current timestamp.

    Directory format: ``run_YYYY_MM_DD_HHMM``

    Parameters
    ----------
    base_dir : str, default ``"outputs"``
        Parent folder under which the run directory is created.

    Returns
    -------
    pathlib.Path
        Absolute path to the newly created run directory.
    """
    global _current_run_dir

    timestamp = datetime.now().strftime("%Y_%m_%d_%H%M")
    run_path = Path(base_dir) / f"run_{timestamp}"
    run_path.mkdir(parents=True, exist_ok=True)

    _current_run_dir = run_path.resolve()
    return _current_run_dir


def get_run_dir() -> Path:
    """Return the current run directory.

    Raises
    ------
    RuntimeError
        If :func:`create_run_dir` has not been called yet.
    """
    if _current_run_dir is None:
        raise RuntimeError(
            "Run directory not initialised. Call create_run_dir() first."
        )
    return _current_run_dir


def get_artifact_path(filename: str) -> Path:
    """Return the full path for an artifact inside the current run directory.

    Parameters
    ----------
    filename : str
        Name (or relative sub-path) of the artifact,
        e.g. ``"feature_creation_log.json"`` or ``"plots/shap.png"``.

    Returns
    -------
    pathlib.Path
        Fully resolved path, e.g.
        ``outputs/run_2026_02_12_1730/feature_creation_log.json``.
    """
    run_dir = get_run_dir()
    artifact = run_dir / filename
    # Ensure any sub-directories inside the run folder exist
    artifact.parent.mkdir(parents=True, exist_ok=True)
    return artifact
