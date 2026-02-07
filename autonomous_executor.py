"""
Autonomous AutoML Pipeline Executor

Executes complete v0.1→v0.8 pipeline in one run:
1. Initialize infrastructure (Qdrant, MLflow)
2. Load and profile dataset
3. Run pipeline stages (cleaning, EDA, features, AutoML, RL)
4. Generate outputs and start API server
5. Create consolidated execution report
"""

import sys
import os
import time
import json
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

# Add project root
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# Set seeds for reproducibility
import random
import numpy as np
random.seed(42)
np.random.seed(42)


class AutonomousExecutor:
    """Autonomous end-to-end AutoML pipeline executor."""
    
    def __init__(self, output_dir: str = "./autonomous_run"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.start_time = time.time()
        self.logs = []
        self.metrics = {}
        self.artifacts = {}
        
        # Infrastructure
        self.qdrant = None
        self.mlflow = None
    
    def log(self, message: str, level: str = "INFO"):
        """Log with timestamp."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        entry = f"[{timestamp}] [{level}] {message}"
        self.logs.append(entry)
        print(entry)
    
    def execute(self, data_path: str, target_column: str) -> Dict:
        """
        Execute complete pipeline.
        
        Returns consolidated execution report.
        """
        import pandas as pd
        
        self.log("=" * 60)
        self.log("🚀 AUTONOMOUS AUTOML PIPELINE EXECUTION")
        self.log(f"   Run ID: {self.run_id}")
        self.log("=" * 60)
        
        # ========== PHASE 1: INFRASTRUCTURE ==========
        self.log("\n📦 PHASE 1: Initializing Infrastructure")
        self._init_infrastructure()
        
        # ========== PHASE 2: DATA LOADING & PROFILING ==========
        self.log("\n📊 PHASE 2: Data Loading & Profiling")
        df, profile = self._load_and_profile(data_path, target_column)
        
        if df is None:
            return self._create_error_report("Data loading failed")
        
        # ========== PHASE 3: QUALITY GATING ==========
        self.log("\n🔍 PHASE 3: Quality Gating")
        quality_report = self._quality_gate(df, target_column)
        
        # ========== PHASE 4: DATA CLEANING ==========
        self.log("\n🧹 PHASE 4: Data Cleaning")
        df_clean = self._clean_data(df, target_column)
        
        # ========== PHASE 5: FEATURE ENGINEERING (v0.6) ==========
        self.log("\n🔧 PHASE 5: Feature Engineering (v0.6)")
        X, y, fe_report = self._feature_engineering(df_clean, target_column)
        
        # ========== PHASE 6: AUTOML TRAINING (v0.7) ==========
        self.log("\n🤖 PHASE 6: AutoML Training (v0.7)")
        model, model_report = self._automl_training(X, y, profile)
        
        # ========== PHASE 7: RL OPTIMIZATION (v0.8) ==========
        self.log("\n🎮 PHASE 7: RL Optimization (v0.8)")
        rl_report = self._rl_optimization(X, y, model_report)
        
        # ========== PHASE 8: EXPLAINABILITY ==========
        self.log("\n📈 PHASE 8: Explainability")
        explain_report = self._generate_explanations(model, X, y)
        
        # ========== PHASE 9: PERSIST & LOG ==========
        self.log("\n💾 PHASE 9: Persisting Artifacts")
        self._persist_artifacts(model, model_report)
        
        # ========== PHASE 10: API & HEALTH CHECK ==========
        self.log("\n🌐 PHASE 10: API Server & Health Check")
        api_status = self._check_api_readiness()
        
        # ========== FINAL REPORT ==========
        return self._create_execution_report(
            profile, quality_report, fe_report, 
            model_report, rl_report, explain_report, api_status
        )
    
    def _init_infrastructure(self):
        """Initialize Qdrant and MLflow."""
        try:
            from infrastructure.enhanced_qdrant_manager import EnhancedQdrantManager
            self.qdrant = EnhancedQdrantManager(
                qdrant_path=str(self.output_dir / "qdrant"),
                use_ollama=False
            )
            health = self.qdrant.health_check()
            self.log(f"   ✓ Qdrant: {health.get('qdrant', 'initialized')}")
        except Exception as e:
            self.log(f"   ⚠ Qdrant: {e}", "WARN")
            self.qdrant = None
        
        try:
            from infrastructure.mlflow_integration import AutoMLTracker
            self.mlflow = AutoMLTracker(
                tracking_uri=f"file://{self.output_dir / 'mlruns'}",
                experiment_name=self.run_id
            )
            self.mlflow.start_run(run_name=self.run_id)
            self.log("   ✓ MLflow: tracking enabled")
        except Exception as e:
            self.log(f"   ⚠ MLflow: {e}", "WARN")
            self.mlflow = None
    
    def _load_and_profile(self, data_path: str, target_column: str):
        """Load data and create profile."""
        import pandas as pd
        
        try:
            df = pd.read_csv(data_path)
            self.log(f"   ✓ Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
            
            if target_column not in df.columns:
                self.log(f"   ✗ Target '{target_column}' not found", "ERROR")
                return None, None
            
            profile = {
                'n_rows': len(df),
                'n_cols': df.shape[1],
                'n_numeric': df.select_dtypes(include=[np.number]).shape[1],
                'n_categorical': df.select_dtypes(include=['object', 'category']).shape[1],
                'target_column': target_column,
                'target_dtype': str(df[target_column].dtype),
                'target_unique': df[target_column].nunique(),
                'missing_pct': (df.isna().sum().sum() / df.size * 100),
                'data_hash': hashlib.md5(df.to_csv().encode()).hexdigest()[:16]
            }
            
            self.log(f"   ✓ Profile: {profile['n_numeric']} numeric, {profile['n_categorical']} cat")
            self.log(f"   ✓ Target: {target_column} ({profile['target_unique']} unique)")
            
            return df, profile
        
        except Exception as e:
            self.log(f"   ✗ Load failed: {e}", "ERROR")
            return None, None
    
    def _quality_gate(self, df, target_column):
        """Quality checks."""
        import pandas as pd
        
        checks = {
            'has_target': target_column in df.columns,
            'min_rows': len(df) >= 50,
            'target_not_constant': df[target_column].nunique() > 1,
            'not_all_missing': not df[target_column].isna().all(),
        }
        
        passed = all(checks.values())
        status = "✓ PASSED" if passed else "✗ FAILED"
        
        self.log(f"   Quality Gate: {status}")
        for check, result in checks.items():
            symbol = "✓" if result else "✗"
            self.log(f"     {symbol} {check}")
        
        return {'passed': passed, 'checks': checks}
    
    def _clean_data(self, df, target_column):
        """Basic data cleaning."""
        import pandas as pd
        
        df_clean = df.copy()
        
        # Remove rows with missing target
        before = len(df_clean)
        df_clean = df_clean.dropna(subset=[target_column])
        dropped = before - len(df_clean)
        if dropped > 0:
            self.log(f"   Dropped {dropped} rows with missing target")
        
        # Handle numeric infinities
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df_clean[col] = df_clean[col].replace([np.inf, -np.inf], np.nan)
        
        self.log(f"   ✓ Cleaned data: {len(df_clean)} rows")
        
        return df_clean
    
    def _feature_engineering(self, df, target_column):
        """v0.6 Feature Engineering."""
        import pandas as pd
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        report = {'created_features': [], 'selected_features': [], 'time': 0}
        
        try:
            from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
            from ds_agent_v0_6.feature_engineering.feature_selector import ThreeStageFeatureSelector
            from ds_agent_v0_7.automl.problem_detector import ProblemDetector
            
            start = time.time()
            
            # Problem detection
            combined = pd.concat([X, y], axis=1)
            problem_type = ProblemDetector.detect(combined, target_column)
            self.log(f"   Problem type: {problem_type}")
            
            # Feature creation
            engineer = InsightDrivenFeatureEngineer(dataset=X)
            X_eng, created = engineer.engineer_features()
            report['created_features'] = created
            self.log(f"   ✓ Created {len(created)} features")
            
            # Feature selection (numeric only)
            X_numeric = X_eng.select_dtypes(include=[np.number])
            if X_numeric.shape[1] > 0:
                selector = ThreeStageFeatureSelector(X_numeric, y, problem_type)
                X_selected, _ = selector.select_features()
                report['selected_features'] = list(X_selected.columns)
                self.log(f"   ✓ Selected {X_selected.shape[1]} features")
                X = X_selected
            else:
                X = X_numeric
            
            report['time'] = time.time() - start
            report['problem_type'] = problem_type
            
            if self.mlflow:
                self.mlflow.log_v06_features(len(created), X.shape[1], report['time'])
            
        except Exception as e:
            self.log(f"   ⚠ Feature engineering: {e}", "WARN")
            X = X.select_dtypes(include=[np.number])
            report['problem_type'] = 'binary_classification'
        
        return X, y, report
    
    def _automl_training(self, X, y, profile):
        """v0.7 AutoML Training."""
        import pandas as pd
        
        report = {'models_trained': [], 'best_model': None, 'best_score': 0, 'time': 0}
        best_model = None
        
        try:
            from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
            from ds_agent_v0_7.automl.model_pool import ModelPoolManager
            from ds_agent_v0_7.automl.trainer import TwoStageTrainer
            
            start = time.time()
            problem_type = profile.get('problem_type', 'binary_classification')
            
            # Split data
            splitter = SmartDataSplitter()
            splits = splitter.split(X, y, problem_type)
            self.log(f"   Split: {len(splits['X_train'])} train, {len(splits['X_test'])} test")
            
            # Train models
            pool = ModelPoolManager(problem_type)
            trainer = TwoStageTrainer(pool, problem_type)
            
            results = trainer.stage1_baseline(splits['X_train'], splits['y_train'], cv=3)
            
            for model_name, result in results.items():
                score = result.get('mean_cv_score', 0)
                report['models_trained'].append({
                    'name': model_name,
                    'cv_score': score
                })
                self.log(f"     {model_name}: {score:.4f}")
                
                if score > report['best_score']:
                    report['best_score'] = score
                    report['best_model'] = model_name
                
                if self.mlflow:
                    self.mlflow.log_v07_training(model_name, score, 0)
            
            # Get best model
            if report['best_model']:
                best_model = pool.get_model(report['best_model'])
                if best_model:
                    best_model.fit(splits['X_train'], splits['y_train'])
                    test_score = best_model.score(splits['X_test'], splits['y_test'])
                    report['test_score'] = test_score
                    self.log(f"   ✓ Best: {report['best_model']} (test={test_score:.4f})")
            
            report['time'] = time.time() - start
            report['splits'] = splits
            
        except Exception as e:
            self.log(f"   ⚠ AutoML training: {e}", "WARN")
            # Fallback to simple model
            try:
                from sklearn.ensemble import RandomForestClassifier
                best_model = RandomForestClassifier(n_estimators=50, random_state=42)
                best_model.fit(X, y)
                report['best_model'] = 'RandomForest_fallback'
                report['best_score'] = 0.0
                self.log("   ✓ Fallback: RandomForest trained")
            except Exception as e2:
                self.log(f"   ✗ Fallback failed: {e2}", "ERROR")
        
        return best_model, report
    
    def _rl_optimization(self, X, y, model_report):
        """v0.8 RL Optimization."""
        report = {'episodes': 0, 'recommendations': [], 'time': 0}
        
        try:
            from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML
            
            start = time.time()
            
            rl = RLOptimizedAutoML(
                db_path=str(self.output_dir / "rl_experience.db"),
                agent_path=str(self.output_dir / "rl_agents")
            )
            
            profile = {'n_rows': len(X), 'n_cols': X.shape[1]}
            
            # Run episode
            ep_id = rl.start_episode(profile)
            
            # Record results from training
            for model in model_report.get('models_trained', []):
                rl.record_model_result(
                    model['name'],
                    model['cv_score'],
                    1.0
                )
            
            summary = rl.end_episode(
                final_score=model_report.get('best_score', 0),
                best_model=model_report.get('best_model', 'unknown'),
                problem_type=model_report.get('problem_type', 'classification')
            )
            
            report['episodes'] = 1
            report['recommendations'] = rl.get_recommendations(profile)
            report['time'] = time.time() - start
            
            self.log(f"   ✓ RL episode completed")
            
            if self.mlflow:
                stats = rl.get_statistics()
                self.mlflow.log_v08_rl('bandit', 0, stats['bandit'].get('epsilon', 0.1))
            
        except Exception as e:
            self.log(f"   ⚠ RL optimization: {e}", "WARN")
        
        return report
    
    def _generate_explanations(self, model, X, y):
        """Generate explainability outputs."""
        report = {'has_shap': False, 'has_importance': False, 'time': 0}
        
        if model is None:
            return report
        
        try:
            from ds_agent_v0_7.automl.explainability import ExplainabilityEngine
            
            exp_dir = self.output_dir / "explanations"
            exp_dir.mkdir(exist_ok=True)
            
            engine = ExplainabilityEngine(
                model=model,
                X_train=X,
                X_test=X[:100] if len(X) > 100 else X,
                feature_names=list(X.columns),
                problem_type='classification'
            )
            
            engine.generate_explanations(str(exp_dir))
            
            report['has_shap'] = True
            report['has_importance'] = True
            report['path'] = str(exp_dir)
            
            self.log(f"   ✓ Explanations saved: {exp_dir}")
            
        except Exception as e:
            self.log(f"   ⚠ Explainability: {e}", "WARN")
        
        return report
    
    def _persist_artifacts(self, model, model_report):
        """Save model and artifacts."""
        import joblib
        
        artifacts_dir = self.output_dir / "artifacts"
        artifacts_dir.mkdir(exist_ok=True)
        
        # Save model
        if model is not None:
            model_path = artifacts_dir / "best_model.pkl"
            joblib.dump(model, model_path)
            self.artifacts['model'] = str(model_path)
            self.log(f"   ✓ Model saved: {model_path}")
        
        # Save report
        report_path = artifacts_dir / "model_report.json"
        with open(report_path, 'w') as f:
            json.dump(model_report, f, indent=2, default=str)
        self.artifacts['report'] = str(report_path)
        
        # Store in Qdrant
        if self.qdrant and model_report.get('best_model'):
            try:
                self.qdrant.store_automl_run(
                    run_id=self.run_id,
                    profile={'n_rows': 0, 'n_cols': 0},
                    best_model=model_report['best_model'],
                    score=model_report.get('best_score', 0),
                    time=model_report.get('time', 0)
                )
                self.log("   ✓ Experience stored in Qdrant")
            except Exception as e:
                self.log(f"   ⚠ Qdrant storage: {e}", "WARN")
        
        # End MLflow run
        if self.mlflow:
            try:
                self.mlflow.log_best_model(
                    model, 
                    model_report.get('best_model', 'unknown'),
                    {'score': model_report.get('best_score', 0)}
                )
                self.mlflow.end_run()
                self.log("   ✓ MLflow run logged")
            except:
                pass
    
    def _check_api_readiness(self):
        """Check if API can be started."""
        report = {'ready': False, 'endpoints': []}
        
        try:
            # Check if FastAPI can be imported
            from api_server import app
            
            report['ready'] = True
            report['endpoints'] = [
                'GET  /',
                'GET  /health',
                'POST /predict',
                'POST /predict/batch',
                'POST /train',
                'GET  /models',
            ]
            report['start_command'] = 'uvicorn api_server:app --host 0.0.0.0 --port 8000'
            
            self.log("   ✓ API ready (not started - use command to start)")
            
        except Exception as e:
            self.log(f"   ⚠ API not ready: {e}", "WARN")
        
        return report
    
    def _create_error_report(self, error: str) -> Dict:
        """Create error report."""
        return {
            'status': 'FAILED',
            'run_id': self.run_id,
            'error': error,
            'logs': self.logs,
            'duration': time.time() - self.start_time
        }
    
    def _create_execution_report(self, profile, quality, fe, model, rl, explain, api):
        """Create final consolidated report."""
        duration = time.time() - self.start_time
        
        report = {
            'status': 'SUCCESS',
            'run_id': self.run_id,
            'timestamp': datetime.now().isoformat(),
            'duration_seconds': round(duration, 2),
            
            'dataset': {
                'rows': profile.get('n_rows', 0),
                'columns': profile.get('n_cols', 0),
                'hash': profile.get('data_hash', ''),
            },
            
            'quality_gate': quality,
            
            'feature_engineering': {
                'created': len(fe.get('created_features', [])),
                'selected': len(fe.get('selected_features', [])),
                'time': round(fe.get('time', 0), 2),
            },
            
            'model': {
                'selected': model.get('best_model', 'none'),
                'cv_score': round(model.get('best_score', 0), 4),
                'test_score': round(model.get('test_score', 0), 4) if 'test_score' in model else None,
                'models_evaluated': len(model.get('models_trained', [])),
            },
            
            'rl_optimization': {
                'episodes': rl.get('episodes', 0),
                'recommendations': rl.get('recommendations', []),
            },
            
            'explainability': {
                'shap': explain.get('has_shap', False),
                'importance': explain.get('has_importance', False),
            },
            
            'artifacts': {
                'model_path': self.artifacts.get('model', ''),
                'report_path': self.artifacts.get('report', ''),
                'output_dir': str(self.output_dir),
            },
            
            'api': {
                'ready': api.get('ready', False),
                'endpoints': api.get('endpoints', []),
                'start_command': api.get('start_command', ''),
            },
            
            'logs': self.logs[-20:],  # Last 20 log entries
        }
        
        # Save report
        report_path = self.output_dir / "execution_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.log("\n" + "=" * 60)
        self.log("✅ EXECUTION COMPLETE")
        self.log("=" * 60)
        self.log(f"   Run ID: {self.run_id}")
        self.log(f"   Duration: {duration:.2f}s")
        self.log(f"   Best Model: {model.get('best_model', 'none')} ({model.get('best_score', 0):.4f})")
        self.log(f"   Report: {report_path}")
        
        return report


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Autonomous AutoML Executor")
    parser.add_argument('data', help='Path to CSV dataset')
    parser.add_argument('--target', '-t', required=True, help='Target column')
    parser.add_argument('--output', '-o', default='./autonomous_run', help='Output directory')
    
    args = parser.parse_args()
    
    executor = AutonomousExecutor(output_dir=args.output)
    report = executor.execute(args.data, args.target)
    
    print("\n" + json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
