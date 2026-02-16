"""
Workflow Planner — deterministic mapping from intent to execution plan.

No LLM decisions in workflow routing. Pure rule-based.
"""

from datetime import datetime
from typing import Dict, Any

from ai_ds_v2.schemas.task_intent import TaskIntent
from ai_ds_v2.schemas.execution_plan import ExecutionPlan, ExecutionStep
from ai_ds_v2.config import V2Config


class WorkflowPlanner:
    """
    Maps TaskIntent to a deterministic ExecutionPlan.

    Workflow templates:
    - automl: profile → clean → feature_eng → train → explain
    - eda: profile → eda_analysis
    - data_quality: profile → quality_report
    - sql_query: parse_sql → execute_query
    """

    WORKFLOW_TEMPLATES: Dict[str, list] = {
        "automl": [
            {"agent": "data_quality", "tool": "profiler", "description": "Profile dataset"},
            {"agent": "data_quality", "tool": "cleaner", "description": "Clean data"},
            {"agent": "data_quality", "tool": "feature_engineer", "description": "Feature engineering"},
            {"agent": "automl", "tool": "train", "description": "AutoML training"},
            {"agent": "automl", "tool": "explain", "description": "Model explainability"},
        ],
        "eda": [
            {"agent": "data_quality", "tool": "profiler", "description": "Profile dataset"},
            {"agent": "eda", "tool": "analyze", "description": "EDA analysis"},
            {"agent": "eda", "tool": "visualize", "description": "Generate visualizations"},
        ],
        "data_quality": [
            {"agent": "data_quality", "tool": "profiler", "description": "Profile dataset"},
            {"agent": "data_quality", "tool": "quality_report", "description": "Quality report"},
        ],
        "sql_query": [
            {"agent": "sql", "tool": "parse", "description": "Parse SQL query"},
            {"agent": "sql", "tool": "execute", "description": "Execute query"},
        ],
    }

    def __init__(self, config: V2Config):
        self.config = config

    def plan(self, intent: TaskIntent) -> ExecutionPlan:
        """Create deterministic execution plan from intent."""
        template = self.WORKFLOW_TEMPLATES.get(
            intent.task_type,
            self.WORKFLOW_TEMPLATES["automl"],  # default fallback
        )

        steps = []
        for i, step_def in enumerate(template):
            agent_name = step_def["agent"]
            timeout = self.config.get_agent_timeout(agent_name)

            steps.append(ExecutionStep(
                step_number=i,
                agent=agent_name,
                tool=step_def["tool"],
                input_from=i - 1 if i > 0 else None,
                timeout_seconds=timeout,
                description=step_def["description"],
            ))

        plan_id = f"plan_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        return ExecutionPlan(
            plan_id=plan_id,
            task_type=intent.task_type,
            steps=steps,
            metadata={
                "dataset_path": intent.dataset_path,
                "target_column": intent.target_column,
                "confidence": intent.confidence,
            },
        )
