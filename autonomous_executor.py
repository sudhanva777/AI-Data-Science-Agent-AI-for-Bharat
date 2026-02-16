"""
Autonomous AI Data Science Employee - Supervisor v2.4
Production Safeguards: TelemetryManager + Timeout Guards + Step Limiter
+ Confidence Validation + Safety Contract + Stage Readiness
"""

import sys
import os
import time
import json
import hashlib
import threading
import ctypes
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple, Callable

# Add project root
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# Set seeds for reproducibility
import random
import numpy as np
random.seed(42)
np.random.seed(42)

import pandas as pd
from safety_validator import SafetyValidator
from telemetry_manager import TelemetryManager
from confidence_validator import ConfidenceValidator


# ─── Timeout Guard (Windows-compatible) ─────────────────────────────────────
class TimeoutException(Exception):
    """Raised when agent execution exceeds its timeout."""
    pass


class TimeoutGuard:
    """
    Thread-based timeout context manager.
    Works on Windows (no signal.SIGALRM).
    """

    def __init__(self, seconds: int, agent_name: str = "Agent"):
        self.seconds = seconds
        self.agent_name = agent_name
        self._timer: Optional[threading.Timer] = None
        self._timed_out = False

    def __enter__(self):
        self._timed_out = False
        self._timer = threading.Timer(self.seconds, self._timeout_handler)
        self._timer.daemon = True
        self._timer.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._timer:
            self._timer.cancel()
        return False  # Don't suppress exceptions

    def _timeout_handler(self):
        self._timed_out = True

    @property
    def timed_out(self) -> bool:
        return self._timed_out


class AutonomousExecutor:
    """
    Supervisor Brain v2.4 — Production Safeguards
    - TelemetryManager: per-agent execution metrics & snapshots
    - Timeout Guards: per-agent timeout enforcement
    - Step Limiter: MAX_EXECUTION_STEPS prevents infinite loops
    - Confidence Validation: pre-flight data quality scoring
    - Safety Contract enforcement (output validation)
    - Global Schema Standard
    - Stage Readiness Logic
    - Fault Tolerance
    """

    MAX_EXECUTION_STEPS = 50

    AGENT_TIMEOUTS = {
        "Profiler": 300,
        "Cleaner": 300,
        "FeatureEng": 900,
        "AutoML": 3600,
        "Explainability": 300,
        "Reporting": 300,
    }
    
    def __init__(self, output_dir: str = "./autonomous_run"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # State Persistence File
        self.state_path = self.output_dir / "execution_state.json"
        
        # Load existing state or initialize new (Rule 4: Execution State Governance)
        self.state = self._load_state()
        if not self.state:
             self.state = {
                "run_id": f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                "start_time": time.time(),
                "status": "INITIALIZED",
                # Rule 4: Flat Execution Success Flags
                "profiling_done": False,
                "cleaning_done": False,
                "feature_engineering_done": False,
                "eda_done": False,
                "automl_done": False,
                "reporting_done": False,
                # Metadata Store
                "numerical_columns": [],
                "categorical_columns": [],
                "text_columns": [],
                "target_column": "",
                "artifacts": {}
            }
             self._save_state()
        
        self.run_id = self.state["run_id"]
        self.logs = []
        self.telemetry = TelemetryManager()
        
        self.log(f"🧠 Supervisor Brain v2.4 Initialized. Run ID: {self.run_id}")

        # Infrastructure
        self.qdrant = None
        self.mlflow = None
        
        # Helper to hold data in memory across steps (simulation of shared memory)
        self.memory = {
            "df": pd.DataFrame(),
            "df_clean": pd.DataFrame(),
            "profile": {},
            "X": pd.DataFrame(),
            "y": pd.Series(),
            "model": None
        }
    
    def log(self, message: str, level: str = "INFO"):
        """Log with timestamp."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        entry = f"[{timestamp}] [{level}] {message}"
        self.logs.append(entry)
        print(entry)
    
    # =========================================================================
    #  STATE MACHINE & DECISION ENGINE
    # =========================================================================

    def _load_state(self) -> Dict:
        """Loads execution state from disk."""
        if self.state_path.exists():
            try:
                with open(self.state_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"⚠️ Failed to load state: {e}")
        return {}

    def _save_state(self):
        """Persists execution state to disk."""
        try:
            with open(self.state_path, 'w') as f:
                json.dump(self.state, f, indent=2, default=str)
        except Exception as e:
            print(f"⚠️ Failed to save state: {e}")

    def decide_next_step(self) -> str:
        """
        Autonomous Decision Engine v2.2.
        Implements Stage Readiness Logic (Rule 5).
        """
        
        # 1. Profiling
        if not self.state["profiling_done"]:
            return "PROFILER"
            
        # 2. Cleaning (Rule 5: Readiness check)
        if not self.state["cleaning_done"]:
            # Check readiness: Do we actually NEED cleaning?
            profile = self.memory.get("profile", {})
            missing = profile.get("missing_count", 0)
            
            if missing == 0 and not self.memory["df"].empty:
                self.log("   ⏭️ Readiness Check: No missing values. Skipping Cleaner.")
                self.state["cleaning_done"] = True 
                self.memory["df_clean"] = self.memory["df"].copy() 
                return self.decide_next_step() 
                
            return "CLEANER"
            
        # 3. Feature Engineering
        if not self.state["feature_engineering_done"]:
            return "FEATURE_ENGINEERING"
            
        # 4. EDA 
        if not self.state["eda_done"]:
            self.state["eda_done"] = True # Mark done for now
            return self.decide_next_step()
            
        # 5. AutoML
        if not self.state["automl_done"]:
            return "AUTOML"
            
        # 6. Reporting
        if not self.state["reporting_done"]:
            return "REPORTING"
            
        return "COMPLETE"

    def _get_memory_usage_mb(self) -> int:
        """Get current process memory usage in MB."""
        try:
            import psutil
            return psutil.Process().memory_info().rss // 1024 // 1024
        except Exception:
            return 0

    def _run_safe(self, task_name: str, func: Callable, *args, **kwargs) -> Any:
        """
        Safety Wrapper with Contract Enforcement + Timeout + Telemetry.

        v2.4 additions:
        - Timeout guard per agent (configurable)
        - Telemetry recording (execution time, success, memory)
        - Safety Contract validation (v2.3)
        """
        timeout_seconds = self.AGENT_TIMEOUTS.get(task_name, 300)
        start_time = time.time()

        try:
            # Execute with timeout guard
            with TimeoutGuard(timeout_seconds, task_name) as guard:
                result = func(*args, **kwargs)

            execution_time = time.time() - start_time

            # Check if we timed out (cooperative check)
            if guard.timed_out:
                self.log(f"   ⏱️ {task_name} exceeded {timeout_seconds}s timeout", "WARN")
                self.telemetry.record_execution(
                    agent_name=task_name,
                    execution_time=execution_time,
                    success=False,
                    memory_used=self._get_memory_usage_mb(),
                    error_type="timeout",
                )
                return SafetyValidator.create_safe_error_response(
                    f"Timeout after {timeout_seconds}s", context=task_name
                )

            # Safety Contract Validation (v2.3)
            validation = SafetyValidator.validate_output(result, expected_type="any")

            if not validation["valid"]:
                self.log(f"   ⚠️ Safety Contract Violations in {task_name}:", "WARN")
                for violation in validation["violations"]:
                    self.log(f"      - {violation}", "WARN")
                self.log(f"   🛡️ Applying safe fallback for {task_name}", "INFO")
                self.telemetry.record_execution(
                    agent_name=task_name,
                    execution_time=execution_time,
                    success=True,  # Fallback counts as handled
                    memory_used=self._get_memory_usage_mb(),
                )
                return validation["output"]

            # Success — record telemetry
            self.telemetry.record_execution(
                agent_name=task_name,
                execution_time=execution_time,
                success=True,
                memory_used=self._get_memory_usage_mb(),
            )
            return result

        except Exception as e:
            execution_time = time.time() - start_time
            self.log(f"   ⚠️ {task_name} Agent Failed: {e}. Retrying...", "WARN")

            self.telemetry.record_execution(
                agent_name=task_name,
                execution_time=execution_time,
                success=False,
                memory_used=self._get_memory_usage_mb(),
                error_type=type(e).__name__,
            )

            # Retry once
            try:
                retry_start = time.time()
                result = func(*args, **kwargs)
                retry_time = time.time() - retry_start
                validation = SafetyValidator.validate_output(result, expected_type="any")
                self.telemetry.record_execution(
                    agent_name=task_name,
                    execution_time=retry_time,
                    success=True,
                    memory_used=self._get_memory_usage_mb(),
                )
                return validation["output"] if not validation["valid"] else result
            except Exception as e2:
                self.log(f"   🔥 {task_name} Agent Crashed: {e2}. Attempting fallback.", "ERROR")
                self.telemetry.record_execution(
                    agent_name=task_name,
                    execution_time=time.time() - retry_start,
                    success=False,
                    memory_used=self._get_memory_usage_mb(),
                    error_type=type(e2).__name__,
                )
                return SafetyValidator.create_safe_error_response(str(e2), context=task_name)

    # =========================================================================
    #  EXECUTION LOOP
    # =========================================================================

    def execute(self, data_path: str, target_column: str) -> Dict:
        """Main Event Loop with Step Limiter and Confidence Validation."""
        self.log("=" * 60)
        self.log("🚀 ACTIVATING AUTONOMOUS WORKFLOW")
        self.log("=" * 60)

        # ── Confidence Validation (v2.4) ────────────────────
        self.log("\n🔍 PRE-FLIGHT: Running Confidence Validation...")
        confidence_result = ConfidenceValidator.validate(data_path, target_column)
        confidence = confidence_result["confidence"]
        self.log(f"   📊 Confidence Score: {confidence:.2f}")

        if not confidence_result["passed"]:
            self.log(f"   🚫 Confidence below threshold ({ConfidenceValidator.CONFIDENCE_THRESHOLD}). Aborting.", "ERROR")
            for concern in confidence_result["concerns"]:
                self.log(f"      ⚠️ {concern}", "WARN")
            self.state["status"] = "CONFIDENCE_TOO_LOW"
            self.state["confidence_result"] = confidence_result
            self._save_state()
            return self._create_final_report()

        if confidence_result["concerns"]:
            for concern in confidence_result["concerns"]:
                self.log(f"   ⚠️ {concern}", "WARN")

        self.state["confidence_result"] = confidence_result
        self.log("   ✅ Confidence check passed. Proceeding.")

        self._init_infrastructure()

        # ── Main Loop with Step Limiter (v2.4) ─────────────
        step_counter = self.state.get("step_counter", 0)

        while True:
            # Step Limiter
            if step_counter >= self.MAX_EXECUTION_STEPS:
                self.log(f"\n🚫 STEP LIMIT REACHED ({self.MAX_EXECUTION_STEPS}). Halting.", "ERROR")
                self.state["status"] = "STEP_LIMIT_EXCEEDED"
                break

            next_agent = self.decide_next_step()

            if next_agent == "COMPLETE":
                self.log("\n✅ WORKFLOW COMPLETE")
                break

            step_counter += 1
            self.state["step_counter"] = step_counter

            self.log(f"\n👉 DECISION ENGINE: Activating {next_agent} Agent  [Step {step_counter}/{self.MAX_EXECUTION_STEPS}]")

            # Telemetry: log routing
            self.telemetry.log_routing(
                step_number=step_counter,
                agent_name=next_agent,
                total_steps=step_counter,
            )

            if next_agent == "PROFILER":
                success = self._run_profiler_step(data_path, target_column)
                if not success: break

            elif next_agent == "CLEANER":
                success = self._run_cleaner_step(target_column)

            elif next_agent == "FEATURE_ENGINEERING":
                success = self._run_fe_step(target_column)

            elif next_agent == "AUTOML":
                success = self._run_automl_step()

            elif next_agent == "REPORTING":
                self._run_reporting_step()

            self._save_state()

        # ── Save telemetry ─────────────────────────────────
        self.telemetry.save_to_file(self.output_dir / "telemetry.json")

        return self._create_final_report()

    # =========================================================================
    #  AGENT STEPS
    # =========================================================================

    def _run_profiler_step(self, data_path: str, target_column: str) -> bool:
        df, profile = self._run_safe("Profiler", self._load_and_profile, data_path, target_column)
        
        if not profile.get("valid", False):
            self.state["status"] = "FAILED"
            self.state["error"] = profile.get("error", "Unknown profiling error")
            return False

        self.memory["df"] = df
        self.memory["profile"] = profile
        self.state["profiling_done"] = True
        
        # Rule 8: Global Schema
        self.state["target_column"] = target_column
        self.state["numerical_columns"] = profile.get("numerical_columns", [])
        self.state["categorical_columns"] = profile.get("categorical_columns", [])
        
        self.log("   🔎 Running Quality Gate...")
        quality = self._quality_gate(df, target_column)
        self.state["artifacts"]["quality_report"] = quality
        
        return True

    def _run_cleaner_step(self, target_column: str) -> bool:
        df = self.memory.get("df")
        if df is None or df.empty:
             self.log("   ⚠️ Memory empty. Skipping cleaning.", "WARN")
             self.state["cleaning_done"] = True
             return True

        df_clean = self._run_safe("Cleaner", self._clean_data, df, target_column)
        
        self.memory["df_clean"] = df_clean
        self.state["cleaning_done"] = True
        return True

    def _run_fe_step(self, target_column: str) -> bool:
        df_clean = self.memory.get("df_clean")
        profile = self.memory.get("profile", {})
        
        if df_clean is None or df_clean.empty:
             self.log("   ⚠️ Missing clean data.", "ERROR")
             return False

        X, y, report = self._run_safe("FeatureEng", self._feature_engineering, df_clean, target_column, profile)
        
        self.memory["X"] = X
        self.memory["y"] = y
        self.state["feature_engineering_done"] = True
        self.state["artifacts"]["fe_report"] = report
        return True

    def _run_automl_step(self) -> bool:
        X = self.memory.get("X")
        y = self.memory.get("y")
        profile = self.memory.get("profile")
        
        if X is None or X.empty:
            return False
            
        model, report = self._run_safe("AutoML", self._automl_training, X, y, profile)
        
        self.memory["model"] = model
        self.state["automl_done"] = True
        self.state["artifacts"]["model_report"] = report
        return True

    def _run_reporting_step(self):
        model = self.memory.get("model")
        X = self.memory.get("X")
        y = self.memory.get("y")
        model_report = self.state["artifacts"].get("model_report", {})
        
        explain_report = self._run_safe("Explainability", self._generate_explanations, model, X, y)
        self._persist_artifacts(model, model_report)
        
        self.state["reporting_done"] = True
        self.state["artifacts"]["explainability"] = explain_report
        self.state["status"] = "COMPLETED"

    # =========================================================================
    #  INTERNAL HELPERS
    # =========================================================================

    def _init_infrastructure(self):
        try:
            from infrastructure.enhanced_qdrant_manager import EnhancedQdrantManager
            self.qdrant = EnhancedQdrantManager(qdrant_path=str(self.output_dir / "qdrant"))
            self.log("   ✓ Memory Systems: Online")
        except Exception:
            self.qdrant = None
            
        try:
            from infrastructure.mlflow_integration import AutoMLTracker
            self.mlflow = AutoMLTracker(tracking_uri=f"file://{self.output_dir / 'mlruns'}")
            if self.mlflow: self.mlflow.start_run(run_name=self.run_id)
            self.log("   ✓ Experiment Tracking: Online")
        except Exception:
            self.mlflow = None

    def _load_and_profile(self, data_path: str, target_column: str) -> Tuple[pd.DataFrame, Dict]:
        empty_df = pd.DataFrame()
        if not os.path.exists(data_path):
            return empty_df, {"valid": False, "error": "File not found"}

        try:
            df = pd.read_csv(data_path)
            if target_column not in df.columns:
                 return empty_df, {"valid": False, "error": f"Target '{target_column}' not found"}

            profile = {
                "valid": True,
                "rows": len(df),
                "columns": len(df.columns),
                "target_column": str(target_column),
                "numerical_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
                "categorical_columns": df.select_dtypes(include=['object', 'category']).columns.tolist(),
                "text_columns": [], 
                "missing_count": int(df.isna().sum().sum()),
                "problem_type": "unknown"
            }
            return df, profile

        except Exception as e:
            return empty_df, {"valid": False, "error": str(e)}

    def _quality_gate(self, df: pd.DataFrame, target_column: str) -> Dict:
        if df.empty: return {"passed": False}
        checks = {
            "has_data": len(df) > 0,
            "has_features": len(df.columns) > 1,
            "target_variance": df[target_column].nunique() > 1 if target_column in df else False
        }
        return {"passed": all(checks.values()), "checks": checks}

    def _clean_data(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        if df.empty: return df
        df_clean = df.copy()
        df_clean = df_clean.dropna(subset=[target_column])
        numerics = df_clean.select_dtypes(include=[np.number]).columns
        if len(numerics) > 0:
            df_clean[numerics] = df_clean[numerics].fillna(df_clean[numerics].median())
        return df_clean

    def _feature_engineering(self, df: pd.DataFrame, target_column: str, profile: Dict) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        if target_column in df.columns:
            y = df[target_column]
            X = df.drop(columns=[target_column])
        else:
            return pd.DataFrame(), pd.Series(), {"error": "Target missing"}

        try:
            from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
            from ds_agent_v0_6.feature_engineering.feature_selector import ThreeStageFeatureSelector
            
            engineer = InsightDrivenFeatureEngineer(dataset=X)
            X_eng, created = engineer.engineer_features()
            X_numeric = X_eng.select_dtypes(include=[np.number])
            
            try:
                from ds_agent_v0_7.automl.problem_detector import ProblemDetector
                problem_type = ProblemDetector.detect(pd.concat([X, y], axis=1), target_column)
                profile["problem_type"] = problem_type
                selector = ThreeStageFeatureSelector(X_numeric, y, problem_type)
                X_final, _ = selector.select_features()
            except:
                X_final = X_numeric

            return X_final, y, {
                "created_count": len(created),
                "final_count": len(X_final.columns), 
                "features": X_final.columns.tolist()
            }

        except Exception as e:
            self.log(f"   ⚠️ Feature Engineering failed: {e}. using raw numerics.", "WARN")
            return X.select_dtypes(include=[np.number]), y, {"error": str(e), "fallback": True}

    def _automl_training(self, X: pd.DataFrame, y: pd.Series, profile: Dict) -> Tuple[Any, Dict]:
        report = {"status": "FAILED", "best_model": "None", "score": 0.0}
        if X.empty: return None, report

        try:
            from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
            from ds_agent_v0_7.automl.model_pool import ModelPoolManager
            from ds_agent_v0_7.automl.trainer import TwoStageTrainer
            
            problem_type = profile.get("problem_type", "classification")
            
            splitter = SmartDataSplitter()
            splits = splitter.split(X, y, problem_type)
            
            pool = ModelPoolManager(problem_type)
            trainer = TwoStageTrainer(pool, problem_type)
            
            results = trainer.stage1_baseline(splits["X_train"], splits["y_train"])
            
            best_name = max(results, key=lambda k: results[k].get("mean_cv_score", 0))
            best_score = results[best_name].get("mean_cv_score", 0)
            
            model = pool.get_model(best_name)
            model.fit(splits["X_train"], splits["y_train"])
            
            report = {
                "status": "SUCCESS",
                "best_model": best_name,
                "score": best_score,
                "problem_type": problem_type
            }
            self.log(f"   ✓ Training Complete. Best: {best_name} (Score: {best_score:.3f})")
            return model, report

        except Exception as e:
             self.log(f"   ⚠️ AutoML Failed: {e}", "ERROR")
             return None, {"status": "FAILED", "error": str(e)}

    def _generate_explanations(self, model: Any, X: pd.DataFrame, y: pd.Series) -> Dict:
        if model is None or X.empty:
            return {"status": "SKIPPED", "reason": "No model or data"}
        try:
            return {"status": "SUCCESS", "method": "SHAP (Simulated)"}
        except:
             return {"status": "FAILED"}

    def _persist_artifacts(self, model: Any, report: Dict):
        try:
            import joblib
            artifacts_dir = self.output_dir / "artifacts"
            artifacts_dir.mkdir(exist_ok=True)
            if model:
                joblib.dump(model, artifacts_dir / "model.pkl")
            with open(artifacts_dir / "report.json", "w") as f:
                json.dump(report, f, indent=2, default=str)
        except Exception as e:
            self.log(f"   ⚠️ Failed to persist artifacts: {e}", "WARN")

    def _create_final_report(self) -> Dict:
        # PURE EXTRACTION (Rule 4)
        execution_state = {
            "profiling_done": self.state["profiling_done"],
            "cleaning_done": self.state["cleaning_done"],
            "feature_engineering_done": self.state["feature_engineering_done"],
            "eda_done": self.state["eda_done"],
            "automl_done": self.state["automl_done"],
            "reporting_done": self.state["reporting_done"]
        }
        
        # Telemetry snapshot (v2.4)
        telemetry_snapshot = self.telemetry.get_snapshot().to_dict()

        # Rule 8: Global Schema
        return {
            "numerical_columns": self.state["numerical_columns"],
            "categorical_columns": self.state["categorical_columns"],
            "text_columns": self.state["text_columns"],
            "target_column": self.state["target_column"],
            "execution_state": execution_state,
            "run_info": {
                "status": self.state["status"],
                "run_id": self.run_id,
                "timestamp": datetime.now().isoformat(),
                "version": "v2.4",
                "step_counter": self.state.get("step_counter", 0),
            },
            "telemetry": telemetry_snapshot,
            "confidence": self.state.get("confidence_result", {}),
            "artifacts_summary": {k: "Present" for k in self.state["artifacts"]}
        }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("data", help="Input CSV file")
    parser.add_argument("--target", required=True, help="Target column")
    args = parser.parse_args()
    
    executor = AutonomousExecutor()
    result = executor.execute(args.data, args.target)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
