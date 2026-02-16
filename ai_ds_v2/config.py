"""
v2.0 Configuration — typed config with YAML loading.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

import yaml


CONFIG_DIR = Path(__file__).parent.parent / "config"


@dataclass
class AgentConfig:
    """Configuration for a single agent."""
    timeout: int = 300
    max_memory_mb: int = 2048
    max_retries: int = 3


@dataclass
class OrchestrationConfig:
    """Configuration for orchestration layer."""
    max_execution_steps: int = 50
    confidence_threshold: float = 0.75
    max_retries: int = 3


@dataclass
class LLMConfig:
    """Configuration for LLM usage."""
    model: str = "gpt-4"
    temperature: float = 0.0
    max_tokens: int = 2000


@dataclass
class TelemetryConfig:
    """Configuration for telemetry."""
    enabled: bool = True
    export_interval_seconds: int = 60


@dataclass
class V2Config:
    """Root v2.0 configuration."""
    orchestration: OrchestrationConfig = field(default_factory=OrchestrationConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    agents: Dict[str, AgentConfig] = field(default_factory=lambda: {
        "data_quality": AgentConfig(timeout=300, max_memory_mb=2048),
        "eda": AgentConfig(timeout=600, max_memory_mb=4096),
        "automl": AgentConfig(timeout=3600, max_memory_mb=8192),
        "sql": AgentConfig(timeout=180, max_memory_mb=1024),
    })

    def get_agent_timeout(self, agent_name: str) -> int:
        """Get timeout for a specific agent, falling back to default."""
        cfg = self.agents.get(agent_name)
        return cfg.timeout if cfg else 300


def load_config(config_path: Optional[str] = None) -> V2Config:
    """
    Load configuration from YAML file.

    Falls back to defaults if file not found.
    """
    if config_path is None:
        config_path = str(CONFIG_DIR / "v2_config.yaml")

    if not os.path.exists(config_path):
        return V2Config()

    try:
        with open(config_path, "r") as f:
            raw = yaml.safe_load(f) or {}

        orch = raw.get("orchestration", {})
        llm_raw = raw.get("llm", {})
        tel = raw.get("telemetry", {})
        agents_raw = raw.get("agents", {})

        agents = {}
        for name, acfg in agents_raw.items():
            agents[name] = AgentConfig(
                timeout=acfg.get("timeout", 300),
                max_memory_mb=acfg.get("max_memory_mb", 2048),
            )

        return V2Config(
            orchestration=OrchestrationConfig(
                max_execution_steps=orch.get("max_execution_steps", 50),
                confidence_threshold=orch.get("confidence_threshold", 0.75),
                max_retries=orch.get("max_retries", 3),
            ),
            llm=LLMConfig(
                model=llm_raw.get("model", "gpt-4"),
                temperature=llm_raw.get("temperature", 0.0),
                max_tokens=llm_raw.get("max_tokens", 2000),
            ),
            telemetry=TelemetryConfig(
                enabled=tel.get("enabled", True),
                export_interval_seconds=tel.get("export_interval_seconds", 60),
            ),
            agents=agents if agents else V2Config().agents,
        )
    except Exception:
        return V2Config()
