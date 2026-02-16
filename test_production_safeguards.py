"""
Test Suite for v2.4 Production Safeguards

Tests:
- TelemetryManager: recording, snapshots, per-agent stats
- TimeoutGuard: cooperative timeout detection
- Step Limiter: MAX_EXECUTION_STEPS enforcement
- ConfidenceValidator: dataset quality scoring
"""

import os
import sys
import time
import json
import tempfile
from pathlib import Path

import pytest
import pandas as pd
import numpy as np

# Add project root
sys.path.insert(0, str(Path(__file__).parent))

from telemetry_manager import TelemetryManager, ExecutionMetrics, TelemetrySnapshot
from confidence_validator import ConfidenceValidator
from autonomous_executor import TimeoutGuard, TimeoutException, AutonomousExecutor


# ═══════════════════════════════════════════════════════════
#  TELEMETRY MANAGER TESTS
# ═══════════════════════════════════════════════════════════


class TestTelemetryManager:
    def test_record_execution(self):
        tm = TelemetryManager()
        tm.record_execution("Profiler", 10.5, True, memory_used=256)
        assert len(tm.metrics) == 1
        assert tm.metrics[0].agent_name == "Profiler"
        assert tm.metrics[0].success is True

    def test_empty_snapshot(self):
        tm = TelemetryManager()
        snap = tm.get_snapshot()
        assert snap.total_executions == 0
        assert snap.success_rate == 0.0

    def test_snapshot_with_data(self):
        tm = TelemetryManager()
        tm.record_execution("Profiler", 10.0, True, 100)
        tm.record_execution("AutoML", 20.0, True, 200)
        tm.record_execution("Cleaner", 5.0, False, 50)

        snap = tm.get_snapshot()
        assert snap.total_executions == 3
        assert abs(snap.success_rate - 2 / 3) < 0.01
        assert abs(snap.average_execution_time - 35 / 3) < 0.1

    def test_agent_performance_breakdown(self):
        tm = TelemetryManager()
        tm.record_execution("Profiler", 10.0, True, 100)
        tm.record_execution("Profiler", 20.0, True, 200)
        tm.record_execution("AutoML", 5.0, False, 50)

        snap = tm.get_snapshot()
        assert "Profiler" in snap.agent_performance
        assert snap.agent_performance["Profiler"]["success_rate"] == 1.0
        assert snap.agent_performance["AutoML"]["success_rate"] == 0.0

    def test_log_routing(self):
        tm = TelemetryManager()
        tm.log_routing(1, "Profiler", 1)
        tm.log_routing(2, "Cleaner", 2)
        assert len(tm.routing_log) == 2
        assert tm.routing_log[0]["agent_name"] == "Profiler"

    def test_export_metrics(self):
        tm = TelemetryManager()
        tm.record_execution("Profiler", 10.0, True, 100)
        export = tm.export_metrics()
        assert "snapshot" in export
        assert "detailed_metrics" in export
        assert "routing_log" in export
        assert "uptime_seconds" in export

    def test_save_to_file(self):
        tm = TelemetryManager()
        tm.record_execution("Profiler", 10.0, True, 100)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = Path(f.name)
        try:
            tm.save_to_file(path)
            data = json.loads(path.read_text())
            assert data["snapshot"]["total_executions"] == 1
        finally:
            path.unlink(missing_ok=True)

    def test_reset(self):
        tm = TelemetryManager()
        tm.record_execution("Profiler", 10.0, True, 100)
        tm.reset()
        assert len(tm.metrics) == 0
        assert len(tm.routing_log) == 0

    def test_snapshot_to_dict(self):
        tm = TelemetryManager()
        tm.record_execution("Profiler", 10.0, True, 100)
        d = tm.get_snapshot().to_dict()
        assert isinstance(d, dict)
        assert d["total_executions"] == 1


# ═══════════════════════════════════════════════════════════
#  TIMEOUT GUARD TESTS
# ═══════════════════════════════════════════════════════════


class TestTimeoutGuard:
    def test_no_timeout_within_limit(self):
        with TimeoutGuard(5, "TestAgent") as guard:
            time.sleep(0.1)
        assert guard.timed_out is False

    def test_timeout_detected(self):
        with TimeoutGuard(1, "SlowAgent") as guard:
            time.sleep(1.5)
        assert guard.timed_out is True

    def test_timer_cancelled_on_exit(self):
        guard = TimeoutGuard(10, "FastAgent")
        with guard:
            pass  # Exits immediately
        assert guard.timed_out is False
        # Timer should be cancelled, no lingering threads


# ═══════════════════════════════════════════════════════════
#  STEP LIMITER TESTS
# ═══════════════════════════════════════════════════════════


class TestStepLimiter:
    def test_max_execution_steps_constant(self):
        assert AutonomousExecutor.MAX_EXECUTION_STEPS == 50

    def test_agent_timeouts_defined(self):
        assert "Profiler" in AutonomousExecutor.AGENT_TIMEOUTS
        assert "AutoML" in AutonomousExecutor.AGENT_TIMEOUTS
        assert AutonomousExecutor.AGENT_TIMEOUTS["AutoML"] == 3600


# ═══════════════════════════════════════════════════════════
#  CONFIDENCE VALIDATOR TESTS
# ═══════════════════════════════════════════════════════════


class TestConfidenceValidator:
    @pytest.fixture
    def good_csv(self, tmp_path):
        df = pd.DataFrame({
            "feature1": np.random.randn(100),
            "feature2": np.random.randn(100),
            "target": np.random.choice([0, 1], size=100),
        })
        path = tmp_path / "good.csv"
        df.to_csv(path, index=False)
        return str(path)

    @pytest.fixture
    def tiny_csv(self, tmp_path):
        df = pd.DataFrame({"target": [1]})
        path = tmp_path / "tiny.csv"
        df.to_csv(path, index=False)
        return str(path)

    @pytest.fixture
    def no_variance_csv(self, tmp_path):
        df = pd.DataFrame({
            "feature": list(range(100)),
            "target": [0] * 100,
        })
        path = tmp_path / "novar.csv"
        df.to_csv(path, index=False)
        return str(path)

    def test_good_dataset_passes(self, good_csv):
        result = ConfidenceValidator.validate(good_csv, "target")
        assert result["passed"] is True
        assert result["confidence"] >= 0.75

    def test_file_not_found(self):
        result = ConfidenceValidator.validate("/nonexistent/path.csv", "target")
        assert result["passed"] is False
        assert result["confidence"] == 0.0

    def test_missing_target_column(self, good_csv):
        result = ConfidenceValidator.validate(good_csv, "nonexistent_column")
        assert result["passed"] is False
        assert any("not in dataset" in c for c in result["concerns"])

    def test_tiny_dataset_fails(self, tiny_csv):
        result = ConfidenceValidator.validate(tiny_csv, "target")
        assert result["passed"] is False

    def test_no_variance_dataset(self, no_variance_csv):
        result = ConfidenceValidator.validate(no_variance_csv, "target")
        assert result["confidence"] < 1.0
        assert any("variance" in c.lower() for c in result["concerns"])

    def test_checks_structure(self, good_csv):
        result = ConfidenceValidator.validate(good_csv, "target")
        assert "file_exists" in result["checks"]
        assert "file_readable" in result["checks"]
        assert "target_exists" in result["checks"]
        assert "min_rows" in result["checks"]

    def test_threshold_constant(self):
        assert ConfidenceValidator.CONFIDENCE_THRESHOLD == 0.75


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
