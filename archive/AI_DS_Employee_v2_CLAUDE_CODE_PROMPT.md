# AI Data Science Employee v2.0 — CLAUDE CODE IMPLEMENTATION PROMPT

> **Purpose:** Comprehensive prompt for Claude Code to implement the production-ready AI Data Science Employee v2.0 system with all safeguards, telemetry, and monitoring.

---

## 🎯 PROJECT OVERVIEW

You are implementing the AI Data Science Employee v2.0 - a production-grade autonomous data science system that adds intelligent orchestration on top of an existing deterministic ML pipeline (v1.0). The system must include enterprise-level safeguards: timeout protection, infinite loop prevention, confidence validation, retry backoff, and comprehensive telemetry.

### Core Architecture Principles:
1. **Preserve v1.0**: The existing v0.1-v0.8 pipeline modules remain 100% unchanged
2. **Thin Wrappers**: Agents and tools are lightweight interfaces, not executors
3. **Deterministic Planning**: No LLM decisions in workflow routing
4. **Production Safety**: Timeout guards, step limits, confidence validation, retry backoff
5. **Full Observability**: Telemetry tracking for all executions

---

## 📁 PROJECT STRUCTURE

Create this exact directory structure:

```
ai_ds_employee_v2/
├── ai_ds_v2/
│   ├── __init__.py
│   ├── orchestration/
│   │   ├── __init__.py
│   │   ├── intent_parser.py
│   │   ├── confidence_validator.py
│   │   ├── workflow_planner.py
│   │   └── supervisor_router.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py
│   │   ├── data_quality_agent.py
│   │   ├── eda_agent.py
│   │   ├── automl_agent.py
│   │   └── sql_agent.py
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── base_tool.py
│   │   ├── data_loader_tool.py
│   │   ├── profiler_tool.py
│   │   ├── eda_tool.py
│   │   ├── automl_tool.py
│   │   ├── sql_tools.py
│   │   ├── visualization_tool.py
│   │   └── mlflow_tool.py
│   ├── core_pipeline/  # EXISTING v1.0 - DO NOT MODIFY
│   │   ├── v0_1_profiler.py
│   │   ├── v0_2_quality_check.py
│   │   ├── v0_3_cleaner.py
│   │   ├── v0_4_eda.py
│   │   ├── v0_5_feature_eng.py
│   │   ├── v0_6_automl.py
│   │   ├── v0_7_rl_optimizer.py
│   │   └── v0_8_inference.py
│   ├── infrastructure/
│   │   ├── __init__.py
│   │   ├── sandbox_executor.py
│   │   ├── state_manager.py
│   │   ├── audit_logger.py
│   │   ├── telemetry_manager.py
│   │   └── prometheus_integration.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── task_intent.py
│   │   ├── execution_plan.py
│   │   ├── execution_state.py
│   │   ├── agent_output.py
│   │   ├── telemetry_snapshot.py
│   │   └── clarification_request.py
│   ├── api.py
│   └── config.py
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── e2e/
│   └── security/
├── config/
│   ├── v2_config.yaml
│   ├── agent_timeouts.yaml
│   ├── telemetry_config.yaml
│   └── prometheus.yml
├── monitoring/
│   ├── grafana-dashboard.json
│   └── alerts.yml
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── k8s/
├── requirements.txt
└── README.md
```

---

## 📦 DEPENDENCIES

Create `requirements.txt` with:

```txt
# Core Framework
fastapi==0.104.1
uvicorn[standard]==0.24.0
pydantic==2.5.0
python-dotenv==1.0.0
pyyaml==6.0.1

# LLM & Agents
langchain==0.1.0
langgraph==0.0.25
openai==1.3.0

# Data Science (from v1.0)
pandas==2.1.3
numpy==1.26.2
scikit-learn==1.3.2
xgboost==2.0.2
lightgbm==4.1.0

# ML Infrastructure
mlflow==2.9.2
qdrant-client==1.7.0

# Monitoring & Telemetry
prometheus-client==0.19.0
psutil==5.9.0

# Testing
pytest==7.4.3
pytest-cov==4.1.0
pytest-asyncio==0.21.1
```

---

## 🔨 IMPLEMENTATION ORDER

Follow this exact order for maximum efficiency:

### PHASE 1: Core Infrastructure (Days 1-5)

#### 1. Base Agent with Timeout Guard (`agents/base_agent.py`)

**CRITICAL: This is the foundation for all agents.**

```python
from abc import ABC, abstractmethod
from typing import Dict, Any, List
from dataclasses import dataclass
import signal
from contextlib import contextmanager
import time
import logging

logger = logging.getLogger(__name__)

class TimeoutException(Exception):
    """Raised when agent execution exceeds timeout"""
    pass

@contextmanager
def timeout(seconds: int):
    """Context manager for timeout enforcement"""
    def timeout_handler(signum, frame):
        raise TimeoutException(f"Execution exceeded {seconds}s timeout")
    
    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(seconds)
    
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

@dataclass
class AgentOutput:
    """Standardized agent output"""
    agent_name: str
    success: bool
    data: Dict[str, Any] = None
    error: str = None
    execution_time: float = 0.0
    metadata: Dict[str, Any] = None

class BaseAgent(ABC):
    """
    Base class for all agents with timeout protection.
    
    Key Features:
    - Automatic timeout enforcement
    - Input/output validation
    - Standardized error handling
    - Execution time tracking
    """
    
    DEFAULT_TIMEOUT = 300  # 5 minutes
    
    def __init__(self, name: str, tools: List, config: Dict):
        self.name = name
        self.tools = {tool.name: tool for tool in tools}
        self.config = config
        self.timeout_seconds = config.get("timeout", self.DEFAULT_TIMEOUT)
    
    def execute(self, input_data: Dict[str, Any]) -> AgentOutput:
        """Execute agent with timeout and validation"""
        start_time = time.time()
        
        try:
            # Validate input
            validated_input = self._validate_input(input_data)
            
            # Execute with timeout guard
            with timeout(seconds=self.timeout_seconds):
                result = self._execute_impl(validated_input)
            
            # Validate output
            validated_output = self._validate_output(result)
            
            execution_time = time.time() - start_time
            
            return AgentOutput(
                agent_name=self.name,
                success=True,
                data=validated_output,
                execution_time=execution_time,
                metadata=self._get_metadata()
            )
            
        except TimeoutException as e:
            execution_time = time.time() - start_time
            logger.error(f"{self.name} timed out after {self.timeout_seconds}s")
            return AgentOutput(
                agent_name=self.name,
                success=False,
                error=str(e),
                execution_time=execution_time
            )
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"{self.name} failed: {e}")
            return AgentOutput(
                agent_name=self.name,
                success=False,
                error=str(e),
                execution_time=execution_time
            )
    
    @abstractmethod
    def _execute_impl(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Actual execution logic - must be implemented by subclasses"""
        pass
    
    def _validate_input(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate input against agent's expected schema"""
        required_fields = self._get_required_fields()
        for field in required_fields:
            if field not in input_data:
                raise ValueError(f"Missing required field: {field}")
        return input_data
    
    def _validate_output(self, output_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate output meets agent's contract"""
        if not isinstance(output_data, dict):
            raise ValueError("Agent output must be a dictionary")
        return output_data
    
    @abstractmethod
    def _get_required_fields(self) -> List[str]:
        """Return list of required input fields"""
        pass
    
    def _get_metadata(self) -> Dict[str, Any]:
        """Return execution metadata"""
        return {
            "agent_name": self.name,
            "timeout_seconds": self.timeout_seconds
        }
```

**TEST THIS IMMEDIATELY** with `tests/unit/test_base_agent_timeout.py`:

```python
import pytest
import time
from ai_ds_v2.agents.base_agent import BaseAgent, TimeoutException

class SlowAgent(BaseAgent):
    """Test agent that takes configurable time"""
    
    def _execute_impl(self, input_data):
        time.sleep(input_data.get("sleep_seconds", 10))
        return {"result": "done"}
    
    def _get_required_fields(self):
        return []

def test_agent_timeout_enforcement():
    """Test that agents respect timeout limits"""
    agent = SlowAgent(
        name="slow_agent",
        tools=[],
        config={"timeout": 2}
    )
    
    start = time.time()
    result = agent.execute({"sleep_seconds": 10})
    duration = time.time() - start
    
    assert not result.success
    assert "timeout" in result.error.lower()
    assert duration < 3  # Should timeout before 3s
    
def test_agent_success_within_timeout():
    """Test that fast agents succeed"""
    agent = SlowAgent(
        name="slow_agent",
        tools=[],
        config={"timeout": 5}
    )
    
    result = agent.execute({"sleep_seconds": 1})
    
    assert result.success
    assert result.execution_time < 2
```

---

#### 2. Telemetry Manager (`infrastructure/telemetry_manager.py`)

**CRITICAL: This enables all observability.**

```python
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import datetime
from collections import defaultdict
import time

@dataclass
class ExecutionMetrics:
    """Metrics for a single execution"""
    agent_name: str
    execution_time_seconds: float
    memory_used_mb: int
    success: bool
    error_type: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)

@dataclass
class TelemetrySnapshot:
    """Snapshot of system telemetry"""
    total_executions: int
    success_rate: float
    average_execution_time: float
    total_retries: int
    memory_usage_avg: float
    agent_performance: Dict[str, Dict[str, float]]
    timestamp: datetime = field(default_factory=datetime.now)

class TelemetryManager:
    """
    Manages execution telemetry and performance metrics.
    
    Tracks:
    - Execution time per agent
    - Success rate
    - Retry count
    - Memory usage
    - Agent-specific performance
    """
    
    def __init__(self):
        self.metrics: List[ExecutionMetrics] = []
        self.routing_log: List[Dict] = []
        self.start_time = time.time()
    
    def record_execution(
        self,
        agent_name: str,
        execution_time: float,
        success: bool,
        memory_used: Optional[int] = None,
        error_type: Optional[str] = None
    ):
        """Record metrics for an agent execution"""
        metric = ExecutionMetrics(
            agent_name=agent_name,
            execution_time_seconds=execution_time,
            memory_used_mb=memory_used or 0,
            success=success,
            error_type=error_type
        )
        self.metrics.append(metric)
    
    def log_routing(self, step_number: int, agent_name: str, total_steps: int):
        """Log routing decision"""
        self.routing_log.append({
            "step_number": step_number,
            "agent_name": agent_name,
            "total_steps": total_steps,
            "timestamp": datetime.now()
        })
    
    def get_snapshot(self) -> TelemetrySnapshot:
        """Get current telemetry snapshot"""
        if not self.metrics:
            return TelemetrySnapshot(
                total_executions=0,
                success_rate=0.0,
                average_execution_time=0.0,
                total_retries=0,
                memory_usage_avg=0.0,
                agent_performance={}
            )
        
        total_executions = len(self.metrics)
        successful = sum(1 for m in self.metrics if m.success)
        success_rate = successful / total_executions
        
        avg_execution_time = sum(m.execution_time_seconds for m in self.metrics) / total_executions
        avg_memory = sum(m.memory_used_mb for m in self.metrics) / total_executions
        
        agent_performance = self._calculate_agent_performance()
        
        return TelemetrySnapshot(
            total_executions=total_executions,
            success_rate=success_rate,
            average_execution_time=avg_execution_time,
            total_retries=sum(1 for m in self.metrics if not m.success),
            memory_usage_avg=avg_memory,
            agent_performance=agent_performance
        )
    
    def _calculate_agent_performance(self) -> Dict[str, Dict[str, float]]:
        """Calculate performance metrics per agent"""
        agent_metrics = defaultdict(lambda: {"count": 0, "success": 0, "avg_time": 0.0})
        
        for metric in self.metrics:
            agent = agent_metrics[metric.agent_name]
            agent["count"] += 1
            if metric.success:
                agent["success"] += 1
            agent["avg_time"] += metric.execution_time_seconds
        
        # Calculate averages
        for agent_name, metrics in agent_metrics.items():
            metrics["success_rate"] = metrics["success"] / metrics["count"]
            metrics["avg_time"] = metrics["avg_time"] / metrics["count"]
        
        return dict(agent_metrics)
    
    def export_metrics(self) -> Dict[str, Any]:
        """Export all metrics for external monitoring"""
        return {
            "snapshot": self.get_snapshot().__dict__,
            "detailed_metrics": [m.__dict__ for m in self.metrics],
            "routing_log": self.routing_log,
            "uptime_seconds": time.time() - self.start_time
        }
    
    def reset(self):
        """Reset all metrics (useful for testing)"""
        self.metrics = []
        self.routing_log = []
        self.start_time = time.time()
```

**TEST THIS** with `tests/unit/test_telemetry_manager.py`:

```python
def test_telemetry_recording():
    """Test telemetry manager records metrics correctly"""
    telemetry = TelemetryManager()
    
    telemetry.record_execution(
        agent_name="test_agent",
        execution_time=10.5,
        success=True,
        memory_used=256
    )
    
    snapshot = telemetry.get_snapshot()
    assert snapshot.total_executions == 1
    assert snapshot.success_rate == 1.0
    assert snapshot.average_execution_time == 10.5

def test_agent_performance_calculation():
    """Test per-agent performance metrics"""
    telemetry = TelemetryManager()
    
    telemetry.record_execution("agent_a", 10.0, True, 100)
    telemetry.record_execution("agent_a", 20.0, True, 200)
    telemetry.record_execution("agent_b", 5.0, False, 50)
    
    snapshot = telemetry.get_snapshot()
    
    assert "agent_a" in snapshot.agent_performance
    assert snapshot.agent_performance["agent_a"]["success_rate"] == 1.0
    assert snapshot.agent_performance["agent_b"]["success_rate"] == 0.0
```

---

#### 3. Intent Parser with Confidence Validation (`orchestration/intent_parser.py`)

```python
from langchain.chat_models import ChatOpenAI
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Optional, List

class TaskIntent(BaseModel):
    """Structured task intent"""
    task_type: str = Field(description="Type of task: automl, eda, data_quality, sql_query")
    dataset_path: str = Field(description="Path to dataset")
    target_column: Optional[str] = Field(default=None, description="Target column for ML tasks")
    confidence: float = Field(description="Confidence score 0.0-1.0")
    parameters: dict = Field(default={}, description="Additional parameters")

class ClarificationRequest(BaseModel):
    """Request for user clarification"""
    original_input: str
    confidence: float
    questions: List[str]
    suggested_intent: TaskIntent

class IntentConfidenceValidator:
    """Validates intent confidence scores"""
    
    THRESHOLD = 0.75
    
    def validate(self, intent: TaskIntent) -> bool:
        """Check if confidence meets threshold"""
        return intent.confidence >= self.THRESHOLD
    
    def generate_clarification(self, intent: TaskIntent, user_input: str) -> ClarificationRequest:
        """Generate clarification questions for low-confidence intents"""
        questions = []
        
        if intent.confidence < 0.5:
            questions.append("What would you like to accomplish with this data?")
            questions.append("Is this a classification or regression task?")
        elif intent.confidence < 0.75:
            questions.append(f"Did you mean to use {intent.dataset_path} as the dataset?")
            if intent.target_column:
                questions.append(f"Should I predict {intent.target_column}?")
        
        return ClarificationRequest(
            original_input=user_input,
            confidence=intent.confidence,
            questions=questions,
            suggested_intent=intent
        )

class IntentParser:
    """
    Parses natural language into structured task intents.
    
    Features:
    - LangChain structured output
    - Confidence scoring
    - Validation with threshold
    """
    
    def __init__(self, llm_config: dict):
        self.llm = ChatOpenAI(
            model=llm_config.get("model", "gpt-4"),
            temperature=0.0
        )
        self.validator = IntentConfidenceValidator()
    
    def parse(self, user_input: str) -> TaskIntent | ClarificationRequest:
        """Parse user input into TaskIntent with confidence validation"""
        
        # Create parser
        parser = PydanticOutputParser(pydantic_object=TaskIntent)
        
        # Create prompt
        prompt = f"""
        Parse the following user request into a structured task intent.
        Include a confidence score (0.0-1.0) for how well you understand the request.
        
        User request: {user_input}
        
        {parser.get_format_instructions()}
        """
        
        # Get structured output
        intent = self.llm.invoke(prompt)
        parsed_intent = parser.parse(intent.content)
        
        # Validate confidence
        if not self.validator.validate(parsed_intent):
            return self.validator.generate_clarification(parsed_intent, user_input)
        
        return parsed_intent
```

---

#### 4. Supervisor Router with Safety Guards (`orchestration/supervisor_router.py`)

**This is the most complex component. Implement carefully.**

```python
from langgraph.graph import StateGraph, END
from typing import Dict, Any, TypedDict, List
import time
import logging

logger = logging.getLogger(__name__)

class SupervisorState(TypedDict):
    """State for supervisor graph"""
    execution_plan: Dict
    current_step: int
    agent_outputs: Dict[int, Any]
    errors: List[str]
    retry_count: int
    execution_step_counter: int
    selected_agent: Any

class SupervisorRouter:
    """
    Orchestrates agent execution with LangGraph.
    
    Safety Features:
    - Step limiter (max 50 steps)
    - Retry backoff (exponential)
    - Timeout enforcement
    - Telemetry integration
    """
    
    MAX_EXECUTION_STEPS = 50
    MAX_RETRIES = 3
    
    def __init__(self, agents: Dict[str, Any], telemetry_manager: Any):
        self.agents = agents
        self.telemetry_manager = telemetry_manager
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build LangGraph state machine"""
        workflow = StateGraph(SupervisorState)
        
        workflow.add_node("route", self._route_to_agent)
        workflow.add_node("execute", self._execute_agent)
        workflow.add_node("validate", self._validate_output)
        workflow.add_node("checkpoint", self._save_checkpoint)
        workflow.add_node("handle_error", self._handle_error)
        workflow.add_node("finalize", self._finalize)
        
        workflow.set_entry_point("route")
        
        workflow.add_edge("route", "execute")
        workflow.add_edge("execute", "validate")
        
        workflow.add_conditional_edges(
            "validate",
            self._should_retry,
            {
                "retry": "execute",
                "success": "checkpoint",
                "fatal_error": "handle_error"
            }
        )
        
        workflow.add_conditional_edges(
            "checkpoint",
            self._has_more_steps,
            {
                "continue": "route",
                "complete": "finalize"
            }
        )
        
        workflow.add_edge("handle_error", "finalize")
        workflow.add_edge("finalize", END)
        
        return workflow.compile()
    
    def _route_to_agent(self, state: SupervisorState) -> SupervisorState:
        """Route to next agent with step limit check"""
        # Check execution step limit
        if state["execution_step_counter"] >= self.MAX_EXECUTION_STEPS:
            state["errors"].append(
                f"Execution step limit reached ({self.MAX_EXECUTION_STEPS})"
            )
            return state
        
        step = state["execution_plan"]["steps"][state["current_step"]]
        state["selected_agent"] = self.agents[step["agent"]]
        state["execution_step_counter"] += 1
        
        # Log routing decision
        self.telemetry_manager.log_routing(
            step_number=state["current_step"],
            agent_name=step["agent"],
            total_steps=state["execution_step_counter"]
        )
        
        logger.info(f"Routing to {step['agent']} (step {state['execution_step_counter']}/{self.MAX_EXECUTION_STEPS})")
        
        return state
    
    def _execute_agent(self, state: SupervisorState) -> SupervisorState:
        """Execute agent with timeout and telemetry"""
        step = state["execution_plan"]["steps"][state["current_step"]]
        start_time = time.time()
        
        try:
            result = state["selected_agent"].execute(
                input_data=state["agent_outputs"].get(state["current_step"] - 1, {})
            )
            
            execution_time = time.time() - start_time
            
            # Record telemetry
            self.telemetry_manager.record_execution(
                agent_name=step["agent"],
                execution_time=execution_time,
                success=result.success,
                memory_used=self._get_memory_usage()
            )
            
            if result.success:
                state["agent_outputs"][state["current_step"]] = result
                state["retry_count"] = 0
            else:
                state["errors"].append(result.error)
            
        except Exception as e:
            execution_time = time.time() - start_time
            state["errors"].append(str(e))
            self.telemetry_manager.record_execution(
                agent_name=step["agent"],
                execution_time=execution_time,
                success=False,
                error_type=type(e).__name__
            )
        
        return state
    
    def _should_retry(self, state: SupervisorState) -> str:
        """Determine if retry is needed with backoff"""
        if not state["errors"]:
            return "success"
        
        if state["retry_count"] >= self.MAX_RETRIES:
            return "fatal_error"
        
        # Apply exponential backoff
        backoff_seconds = 2 ** state["retry_count"]
        logger.info(f"Retry {state['retry_count'] + 1}/{self.MAX_RETRIES} after {backoff_seconds}s backoff")
        time.sleep(backoff_seconds)
        
        state["retry_count"] += 1
        return "retry"
    
    def _save_checkpoint(self, state: SupervisorState) -> SupervisorState:
        """Save checkpoint with telemetry snapshot"""
        # Save checkpoint logic here
        state["current_step"] += 1
        return state
    
    def _has_more_steps(self, state: SupervisorState) -> str:
        """Check if more steps remain"""
        if state["current_step"] < len(state["execution_plan"]["steps"]):
            return "continue"
        return "complete"
    
    def _get_memory_usage(self) -> int:
        """Get current memory usage in MB"""
        import psutil
        process = psutil.Process()
        return process.memory_info().rss // 1024 // 1024
    
    def _handle_error(self, state: SupervisorState) -> SupervisorState:
        """Handle fatal errors"""
        logger.error(f"Fatal error: {state['errors']}")
        return state
    
    def _finalize(self, state: SupervisorState) -> SupervisorState:
        """Finalize execution"""
        logger.info("Execution finalized")
        return state
```

---

## 🧪 TESTING STRATEGY

For each component, follow this pattern:

1. **Unit Tests First**: Test individual methods in isolation
2. **Integration Tests**: Test component interactions
3. **E2E Tests**: Test full workflows
4. **Production Safeguard Tests**: Specifically test timeouts, limits, backoff

### Example Test Structure:

```python
# tests/unit/test_supervisor_step_limit.py
def test_supervisor_enforces_step_limit():
    """Test that supervisor stops at step limit"""
    supervisor = SupervisorRouter(
        agents={},
        telemetry_manager=TelemetryManager()
    )
    
    # Create state with high step counter
    state = {
        "execution_step_counter": 50,
        "execution_plan": {"steps": [{"agent": "test"}]},
        "errors": [],
        "current_step": 0
    }
    
    result = supervisor._route_to_agent(state)
    
    assert len(result["errors"]) > 0
    assert "step limit" in result["errors"][0].lower()
```

---

## 📝 CONFIGURATION FILES

### `config/v2_config.yaml`

```yaml
orchestration:
  max_execution_steps: 50
  confidence_threshold: 0.75
  max_retries: 3

agents:
  data_quality:
    timeout: 300
    max_memory_mb: 2048
  eda:
    timeout: 600
    max_memory_mb: 4096
  automl:
    timeout: 3600
    max_memory_mb: 8192
  sql:
    timeout: 180
    max_memory_mb: 1024

llm:
  model: "gpt-4"
  temperature: 0.0
  max_tokens: 2000

telemetry:
  enabled: true
  export_interval_seconds: 60
```

### `config/agent_timeouts.yaml`

```yaml
timeouts:
  data_quality_agent: 300
  eda_agent: 600
  automl_agent: 3600
  sql_agent: 180
  default: 300
```

---

## 🐳 DOCKER DEPLOYMENT

### `Dockerfile`

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY ai_ds_v2/ ./ai_ds_v2/

# Expose ports
EXPOSE 8000 9090

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run application
CMD ["uvicorn", "ai_ds_v2.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### `docker-compose.yml`

```yaml
version: '3.8'

services:
  ai-ds-v2:
    build: .
    ports:
      - "8000:8000"
      - "9090:9090"
    environment:
      - TELEMETRY_ENABLED=true
      - MAX_EXECUTION_STEPS=50
      - CONFIDENCE_THRESHOLD=0.75
    volumes:
      - ./data:/app/data
      - ./models:/app/models
  
  mlflow:
    image: ghcr.io/mlflow/mlflow:latest
    ports:
      - "5000:5000"
    command: mlflow server --host 0.0.0.0 --port 5000
  
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
  
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9091:9090"
    volumes:
      - ./config/prometheus.yml:/etc/prometheus/prometheus.yml
  
  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
```

---

## ✅ IMPLEMENTATION CHECKLIST

Use this to track your progress:

### Week 1: Foundation
- [ ] Set up project structure
- [ ] Implement BaseAgent with timeout
- [ ] Implement TelemetryManager
- [ ] Write unit tests for both
- [ ] Verify timeout enforcement works

### Week 2: Orchestration
- [ ] Implement IntentParser with confidence validation
- [ ] Implement ConfidenceValidator
- [ ] Implement WorkflowPlanner
- [ ] Test confidence threshold (0.75)
- [ ] Test clarification request generation

### Week 3: Supervisor
- [ ] Implement SupervisorRouter with LangGraph
- [ ] Add step limiter (MAX_EXECUTION_STEPS = 50)
- [ ] Add retry backoff (exponential 2^n)
- [ ] Integrate telemetry manager
- [ ] Test all safety guards

### Week 4: Agents
- [ ] Implement DataQualityAgent (timeout: 300s)
- [ ] Implement EDAAgent (timeout: 600s)
- [ ] Implement AutoMLAgent (timeout: 3600s)
- [ ] Implement SQLAgent (timeout: 180s)
- [ ] Test timeout enforcement for each

### Week 5: Tools
- [ ] Implement all tools wrapping v1.0 modules
- [ ] Test v1.0 integration
- [ ] Verify no modifications to v1.0

### Week 6: Testing
- [ ] >80% unit test coverage
- [ ] Integration tests passing
- [ ] E2E tests with safeguards
- [ ] Test infinite loop protection
- [ ] Test timeout in real workflows

### Week 7: Deployment
- [ ] Docker setup with monitoring
- [ ] Prometheus configuration
- [ ] Grafana dashboards
- [ ] Alert rules
- [ ] Load testing

---

## 🎯 SUCCESS CRITERIA

Before declaring complete, verify:

✅ All agents enforce timeouts correctly
✅ Supervisor enforces step limit (max 50)
✅ Intent parser validates confidence (≥0.75)
✅ Retry backoff works (exponential 2^n)
✅ Telemetry records all executions
✅ Test coverage >80%
✅ All production safeguard tests pass
✅ Docker deployment works
✅ Monitoring dashboards display correctly
✅ Alerts trigger as expected
✅ v1.0 pipeline remains 100% unchanged

---

## 🚨 CRITICAL IMPLEMENTATION NOTES

1. **NEVER modify v1.0 core pipeline** - Only wrap it with tools
2. **Always test timeouts** - Use slow test agents to verify
3. **Validate confidence scores** - Test with various inputs
4. **Check step limits** - Test with circular dependencies
5. **Verify telemetry** - Ensure all executions are recorded
6. **Test backoff timing** - Verify exponential growth (2^n)

---

## 📚 REFERENCE DOCUMENTS

You have access to three comprehensive documents:

1. **AI_DS_Employee_v2_PRODUCTION_ARCHITECTURE.md** - Full architecture details
2. **AI_DS_Employee_v2_PRODUCTION_CHECKLIST.md** - Week-by-week implementation plan
3. **AI_DS_Employee_v2_PRODUCTION_DIAGRAMS.md** - Visual system diagrams

Reference these documents for:
- Detailed component specifications
- Implementation patterns
- Testing strategies
- Configuration examples

---

## 🎓 FINAL INSTRUCTIONS FOR CLAUDE CODE

**Approach:**
1. Read all three reference documents thoroughly
2. Follow the implementation order exactly
3. Test each component immediately after implementation
4. Never skip safety guards (timeout, step limit, confidence)
5. Always include telemetry integration
6. Preserve v1.0 pipeline completely

**Code Quality:**
- Type hints for all functions
- Docstrings for all classes and methods
- Comprehensive error handling
- Logging at appropriate levels
- Clean, readable code

**Testing:**
- Unit test every component
- Integration test interactions
- E2E test full workflows
- Specifically test all production safeguards

**When Stuck:**
- Review the architecture document
- Check the visual diagrams
- Reference the checklist
- Ask clarifying questions if needed

**Production Mantras:**
1. "No timeout = system hangs" → Always configure timeouts
2. "No step limit = infinite loops" → Always enforce max steps
3. "No confidence check = bad intents" → Always validate confidence
4. "No telemetry = blind operations" → Always record metrics
5. "No retry backoff = cascading failures" → Always use exponential backoff

---

## 🚀 START IMPLEMENTATION

Begin with Phase 1, Day 1: Create the project structure and implement BaseAgent with timeout guard.

Good luck building the production-ready AI Data Science Employee v2.0!
