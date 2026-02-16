"""
Prometheus Integration — metric export hooks (placeholder).
"""

try:
    from prometheus_client import Counter, Histogram, Gauge, start_http_server
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False


class PrometheusIntegration:
    """
    Exports telemetry metrics to Prometheus.

    If prometheus_client is not installed, operates as a no-op.
    """

    def __init__(self, port: int = 9090, enabled: bool = False):
        self.enabled = enabled and PROMETHEUS_AVAILABLE
        self.port = port

        if self.enabled:
            self._setup_metrics()

    def _setup_metrics(self):
        """Set up Prometheus counters, histograms, gauges."""
        self.executions_total = Counter(
            "agent_executions_total",
            "Total agent executions",
            ["agent_name", "status"],
        )
        self.execution_duration = Histogram(
            "agent_execution_duration_seconds",
            "Agent execution duration",
            ["agent_name"],
        )
        self.active_agents = Gauge(
            "active_agents", "Number of currently active agents"
        )

    def start_server(self):
        """Start Prometheus metrics HTTP server."""
        if self.enabled:
            start_http_server(self.port)

    def record_execution(
        self, agent_name: str, execution_time: float, success: bool
    ):
        """Record an execution metric."""
        if not self.enabled:
            return
        status = "success" if success else "failure"
        self.executions_total.labels(agent_name=agent_name, status=status).inc()
        self.execution_duration.labels(agent_name=agent_name).observe(execution_time)
