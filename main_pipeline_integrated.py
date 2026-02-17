"""
Complete AutoML Pipeline: v0.1-v0.5 → v0.6 → v0.7 → v0.8

Production-grade end-to-end ML automation with:
- Existing v0.1-v0.5 pipeline integration
- v0.6 Feature Engineering
- v0.7 AutoML Core
- v0.8 RL Optimization
- Qdrant vector memory
- MLflow experiment tracking

Usage:
    python main_pipeline_integrated.py data.csv --target target_column
"""

import pandas as pd
import numpy as np
import json
import argparse
import time
import joblib
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Any
import sys
import io

# Fix Windows console encoding for emoji characters
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


class CompletePipeline:
    """
    End-to-end ML pipeline integrating v0.1-v0.8 with infrastructure.
    """
    
    def __init__(self, 
                 use_existing_v05: bool = True, 
                 use_rl: bool = True,
                 verbose: bool = True):
        """
        Initialize the complete pipeline.
        
        Args:
            use_existing_v05: If True, expects v0.1-v0.5 outputs (cleaned_data.csv, insights.json)
            use_rl: Enable RL optimization (v0.8)
            verbose: Enable verbose output
        """
        self.use_existing_v05 = use_existing_v05
        self.use_rl = use_rl
        self.verbose = verbose
        
        # Initialize infrastructure (lazy loading)
        self._qdrant = None
        self._mlflow = None
    
    @property
    def qdrant(self):
        """Lazy load Qdrant manager."""
        if self._qdrant is None:
            try:
                from infrastructure.enhanced_qdrant_manager import EnhancedQdrantManager
                self._qdrant = EnhancedQdrantManager()
            except Exception as e:
                print(f"⚠️ Qdrant init failed: {e}")
                self._qdrant = None
        return self._qdrant
    
    @property
    def mlflow(self):
        """Lazy load MLflow tracker."""
        if self._mlflow is None:
            try:
                from infrastructure.mlflow_integration import AutoMLTracker
                self._mlflow = AutoMLTracker()
            except Exception as e:
                print(f"⚠️ MLflow init failed: {e}")
                self._mlflow = None
        return self._mlflow
    
    def run(self, 
            data_path: str, 
            target_col: str, 
            insights_path: str = None, 
            output_dir: str = "./outputs") -> Dict:
        """
        Execute complete pipeline.
        
        Args:
            data_path: Path to raw CSV OR cleaned_data.csv (if use_existing_v05=True)
            target_col: Name of target column
            insights_path: Path to insights.json (if use_existing_v05=True)
            output_dir: Where to save outputs
            
        Returns:
            Results dictionary
        """
        start_time = time.time()
        run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Create run-specific output directory for isolated artifacts
        base_output = Path(output_dir)
        output_path = base_output / run_id
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Store input config for metadata generation
        self._run_config = {
            'data_path': data_path,
            'target_col': target_col,
            'insights_path': insights_path,
            'use_rl': self.use_rl,
            'use_existing_v05': self.use_existing_v05
        }
        
        print("\n" + "=" * 70)
        print("🚀 COMPLETE AUTOML PIPELINE (v0.1-v0.8)")
        print("=" * 70)
        
        # Start MLflow tracking
        if self.mlflow:
            self.mlflow.start_run(run_name=run_id)
        
        try:
            # ========== PHASE 0: Data Loading ==========
            print("\n📂 PHASE 0: Data Loading")
            print("-" * 70)
            
            df, insights = self._load_data(data_path, insights_path)
            
            # Validate target column exists before any downstream processing
            if target_col not in df.columns:
                available_columns = df.columns.tolist()
                raise ValueError(
                    f"Target column '{target_col}' not found in the dataset.\n"
                    f"Available columns ({len(available_columns)}): {available_columns}"
                )
            
            X = df.drop(columns=[target_col])
            y = df[target_col]
            
            # Capture raw column names for inference bundle
            raw_columns = X.columns.tolist()
            
            print(f"   ✓ Loaded data: {df.shape[0]} rows × {df.shape[1]} columns")
            
            # ========== PHASE 1: v0.6 FEATURE ENGINEERING ==========
            print("\n🔧 PHASE 1: Feature Engineering (v0.6)")
            print("-" * 70)
            
            X_selected, problem_type, fe_results, feature_engineer = self._run_feature_engineering(
                X, y, insights_path, output_path
            )
            
            # ========== PHASE 2: v0.7 AUTOML ==========
            print("\n🤖 PHASE 2: AutoML Training (v0.7)")
            print("-" * 70)
            
            model_results = self._run_automl(
                X_selected, y, problem_type, output_path
            )
            
            # ========== PHASE 3: Store Experience ==========
            print("\n💾 PHASE 3: Storing Experience")
            print("-" * 70)
            
            self._store_experience(
                run_id, X_selected, problem_type, model_results
            )
            
            # ========== PHASE 4: Save Outputs ==========
            print("\n📊 PHASE 4: Saving Outputs")
            print("-" * 70)
            
            total_time = time.time() - start_time
            
            self._save_outputs(
                output_path, run_id, model_results, fe_results, 
                X_selected, problem_type, total_time,
                feature_engineer=feature_engineer,
                raw_columns=raw_columns,
                target_column=target_col
            )
            
            # End MLflow
            if self.mlflow:
                self.mlflow.end_run()
            
            print("\n" + "=" * 70)
            print("✅ PIPELINE COMPLETE")
            print("=" * 70)
            print(f"   Total time: {total_time:.2f}s")
            print(f"   Best model: {model_results['model_name']}")
            print(f"   Output dir: {output_path}")
            
            return {
                'run_id': run_id,
                'model_name': model_results['model_name'],
                'metrics': model_results['metrics'],
                'best_model': model_results['best_model'],
                'total_time': total_time
            }
            
        except Exception as e:
            if self.mlflow:
                self.mlflow.end_run()
            raise e
    
    def _load_data(self, data_path: str, insights_path: str = None):
        """Load data and insights."""
        if not Path(data_path).exists():
            raise FileNotFoundError(f"Data not found: {data_path}")
        
        df = pd.read_csv(data_path)
        
        insights = {}
        if insights_path and Path(insights_path).exists():
            with open(insights_path, 'r') as f:
                insights = json.load(f)
            print(f"   ✓ Loaded insights: {len(insights)} keys")
        
        return df, insights
    
    def _run_feature_engineering(self, X, y, insights_path, output_path):
        """Run v0.6 feature engineering."""
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        from ds_agent_v0_6.feature_engineering.feature_selector import ThreeStageFeatureSelector
        from ds_agent_v0_7.automl.problem_detector import ProblemDetector
        
        fe_start = time.time()
        
        # Feature creation (pass insights_path for class to load, or None if not provided)
        engineer = InsightDrivenFeatureEngineer(insights_path=insights_path, dataset=X)
        X_engineered, created_features = engineer.engineer_features()
        print(f"   ✓ Created {len(created_features)} features")
        
        # Problem detection
        problem_type = ProblemDetector.detect(
            pd.concat([X_engineered, y], axis=1), 
            y.name
        )
        print(f"   ✓ Detected problem type: {problem_type}")
        
        # Feature selection
        selector = ThreeStageFeatureSelector(X_engineered, y, problem_type)
        X_selected, selection_log = selector.select_features()
        print(f"   ✓ Selected {X_selected.shape[1]} final features")
        
        fe_time = time.time() - fe_start
        
        # Log to MLflow
        if self.mlflow:
            self.mlflow.log_v06_features(
                n_created=len(created_features),
                n_selected=X_selected.shape[1],
                selection_time=fe_time
            )
        
        # Save logs
        engineer.save_creation_log(str(output_path / "feature_creation_log.json"))
        selector.save_selection_report(str(output_path / "feature_selection_log.json"))
        
        # Get text features info from creation log
        creation_log = engineer.get_creation_log()
        
        # Return engineer for inference bundle (preprocessor)
        return X_selected, problem_type, {
            'created_features': created_features,
            'selection_log': selection_log,
            'time': fe_time,
            'text_features': creation_log.get('text_features', {'enabled': False}),
            'engineered_columns': X_engineered.columns.tolist()
        }, engineer
    
    def _run_automl(self, X, y, problem_type, output_path):
        """Run v0.7/v0.8 AutoML."""
        from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
        from ds_agent_v0_7.automl.meta_learner import MetaLearner
        from ds_agent_v0_7.automl.model_pool import ModelPoolManager
        from ds_agent_v0_7.automl.trainer import TwoStageTrainer
        from ds_agent_v0_7.automl.evaluator import ModelEvaluator
        
        # Data splitting
        splitter = SmartDataSplitter()
        splits = splitter.split(X, y, problem_type)
        
        # Meta-learning recommendation
        meta_learner = MetaLearner(db_path=str(output_path / "experience.db"))
        profile = meta_learner.profile_dataset(X, y, problem_type)
        recommendation = meta_learner.get_similar_datasets(profile)
        
        if recommendation:
            print(f"   📚 Meta-learner suggests: {recommendation['recommended_model']}")
        
        # Check Qdrant for similar runs
        if self.qdrant:
            similar_runs = self.qdrant.find_similar_automl_runs(profile, top_k=3)
            if similar_runs:
                print(f"   📚 Qdrant suggests: {similar_runs[0]['best_model']} "
                      f"(similarity: {similar_runs[0]['similarity']:.3f})")
        
        # Model training
        if self.use_rl:
            results = self._run_rl_automl(X, y, splits, problem_type, recommendation, output_path)
        else:
            results = self._run_standard_automl(splits, problem_type, recommendation)
        
        # Explainability
        self._generate_explanations(results, splits, X.columns.tolist(), output_path)
        
        return results
    
    def _run_rl_automl(self, X, y, splits, problem_type, recommendation, output_path):
        """Run RL-optimized AutoML (v0.8)."""
        from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML
        from ds_agent_v0_7.automl.model_pool import ModelPoolManager
        from ds_agent_v0_7.automl.trainer import TwoStageTrainer
        
        print("   🎮 Using RL-Optimized Model Selection (v0.8)")
        
        rl_automl = RLOptimizedAutoML(
            db_path=str(output_path / "rl_experience.db"),
            agent_path=str(output_path / "rl_agents")
        )
        
        model_pool = ModelPoolManager(problem_type, recommendation)
        trainer = TwoStageTrainer(model_pool, problem_type)
        
        rl_results = rl_automl.run_optimized_selection(
            X=splits['X_train'],
            y=splits['y_train'],
            problem_type=problem_type,
            model_pool=model_pool,
            trainer=trainer,
            max_models=5
        )
        
        # Log RL metrics
        if self.mlflow:
            stats = rl_automl.get_statistics()
            self.mlflow.log_v08_rl(
                agent_type='bandit',
                avg_reward=stats['bandit'].get('history_length', 0),
                epsilon=stats['bandit'].get('epsilon', 0.1),
                total_episodes=stats['q_agent'].get('total_episodes', 0)
            )
        
        # Get best model from RL results or fallback to standard
        if rl_results.get('best_model'):
            best_model_name = rl_results['best_model']
            best_score = rl_results.get('best_score', 0)
            
            # Train final model
            model = model_pool.get_model(best_model_name)
            if model:
                X_train_clean = splits['X_train'].copy()
                # Select only numeric columns for imputation
                numeric_cols = X_train_clean.select_dtypes(include=[np.number]).columns
                X_train_clean[numeric_cols] = X_train_clean[numeric_cols].replace([np.inf, -np.inf], np.nan)
                X_train_clean[numeric_cols] = X_train_clean[numeric_cols].fillna(X_train_clean[numeric_cols].median())
                # Drop remaining non-numeric columns that can't be used for ML training
                X_train_clean = X_train_clean.select_dtypes(include=[np.number])
                model.fit(X_train_clean, splits['y_train'])
                
                return {
                    'best_model': model,
                    'model_name': best_model_name,
                    'metrics': {'score': best_score},
                    'rl_summary': rl_results.get('episode_summary', {})
                }
        
        # Fallback to standard if RL didn't produce results
        return self._run_standard_automl(splits, problem_type, recommendation)
    
    def _run_standard_automl(self, splits, problem_type, recommendation):
        """Run standard AutoML (v0.7)."""
        from ds_agent_v0_7.automl.model_pool import ModelPoolManager
        from ds_agent_v0_7.automl.trainer import TwoStageTrainer
        from ds_agent_v0_7.automl.evaluator import ModelEvaluator
        
        model_pool = ModelPoolManager(problem_type, recommendation)
        trainer = TwoStageTrainer(model_pool, problem_type)
        
        # Stage 1: Baseline
        stage1_results = trainer.stage1_baseline(
            splits['X_train'], 
            splits['y_train'],
            cv=3
        )
        
        # Stage 2: Tuning
        tuning_results = trainer.stage2_smart_tuning(
            splits['X_train'],
            splits['y_train'],
            top_n=3,
            n_trials=30
        )
        
        # Train final models
        final_models = trainer.train_final_models(
            splits['X_train'],
            splits['y_train']
        )
        
        # Evaluate
        evaluator = ModelEvaluator(problem_type)
        test_results = evaluator.evaluate_on_test(
            final_models,
            splits['X_test'],
            splits['y_test']
        )
        
        best_result = evaluator.select_best_model(test_results, final_models)
        
        # Log to MLflow
        if self.mlflow:
            for model_name, result in test_results.items():
                self.mlflow.log_v07_training(
                    model_name=model_name,
                    score=result.get('primary_metric', 0),
                    train_time=0,
                    params=tuning_results.get(model_name, {}).get('best_params', {})
                )
        
        return {
            'best_model': best_result['final_model'],
            'model_name': best_result.get('model_name') or str(best_result.get('model_names')),
            'metrics': best_result['metrics']
        }
    
    def _generate_explanations(self, results, splits, feature_names, output_path):
        """Generate model explanations."""
        try:
            from ds_agent_v0_7.automl.explainability import ExplainabilityEngine
            
            explainer = ExplainabilityEngine(
                model=results['best_model'],
                X_train=splits['X_train'],
                X_test=splits['X_test'],
                feature_names=feature_names,
                problem_type='classification'  # Default, adjust as needed
            )
            explainer.generate_explanations(str(output_path / "explanations"))
            print(f"   ✓ Generated explanations")
        except Exception as e:
            print(f"   ⚠️ Explainability failed: {e}")
    
    def _store_experience(self, run_id, X, problem_type, results):
        """Store run experience for future meta-learning."""
        profile = {
            'n_rows': len(X),
            'n_cols': X.shape[1],
            'problem_type': problem_type
        }
        
        # Store in Qdrant
        if self.qdrant:
            try:
                self.qdrant.store_automl_run(
                    run_id=run_id,
                    profile=profile,
                    best_model=results['model_name'],
                    score=list(results['metrics'].values())[0] if results['metrics'] else 0,
                    time=0
                )
                print(f"   ✓ Stored run in Qdrant: {run_id}")
            except Exception as e:
                print(f"   ⚠️ Qdrant storage failed: {e}")
    
    def _save_outputs(self, output_path, run_id, model_results, fe_results, X, problem_type, total_time=None,
                       feature_engineer=None, raw_columns=None, target_column=None):
        """Save all outputs and generate comprehensive run_metadata.json."""
        import hashlib
        from inference_bundle import InferenceBundle
        
        # Save model (legacy format for backward compatibility)
        model_path = output_path / "best_model.pkl"
        joblib.dump(model_results['best_model'], model_path)
        print(f"   ✓ Saved model: {model_path}")
        
        # Save inference bundle (production format)
        # WHY: Bundles preprocessor + model so inference uses SAME transformations as training
        if feature_engineer is not None:
            bundle = InferenceBundle.create(
                preprocessor=feature_engineer,
                model=model_results['best_model'],
                raw_columns=raw_columns or [],
                engineered_columns=fe_results.get('engineered_columns', []),
                selected_columns=X.columns.tolist(),
                run_id=run_id,
                model_name=model_results['model_name'],
                problem_type=problem_type,
                target_column=target_column or ''
            )
            bundle.save(output_path / "model_bundle.pkl")
        
        # Save evaluation report (legacy format for backward compatibility)
        report = {
            'run_id': run_id,
            'model_name': model_results['model_name'],
            'metrics': model_results['metrics'],
            'problem_type': problem_type,
            'features_selected': X.shape[1],
            'features_created': len(fe_results.get('created_features', [])),
            'timestamp': datetime.now().isoformat()
        }
        
        eval_report_path = output_path / "evaluation_report.json"
        with open(eval_report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        print(f"   ✓ Saved report: {eval_report_path}")
        
        # Generate comprehensive run_metadata.json
        run_config = getattr(self, '_run_config', {})
        data_path = run_config.get('data_path', '')
        
        # Compute data hash for reproducibility
        data_hash = ""
        if data_path and Path(data_path).exists():
            with open(data_path, 'rb') as f:
                data_hash = hashlib.sha256(f.read()).hexdigest()[:16]
        
        run_metadata = {
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "status": "completed",
            
            "config": {
                "use_rl": run_config.get('use_rl', self.use_rl),
                "use_existing_v05": run_config.get('use_existing_v05', self.use_existing_v05)
            },
            
            "data": {
                "source_path": str(data_path),
                "source_hash": f"sha256:{data_hash}",
                "target_column": run_config.get('target_col', ''),
                "raw_columns": raw_columns or [],  # Original columns for inference
                "feature_columns": X.columns.tolist(),
                "n_features": X.shape[1],
                "n_samples": len(X)
            },
            
            "preprocessing": {
                "features_created": len(fe_results.get('created_features', [])),
                "features_selected": X.shape[1],
                "selection_log": str(output_path / "feature_selection_log.json"),
                "creation_log": str(output_path / "feature_creation_log.json"),
                "text_features": fe_results.get('text_features', {'enabled': False})
            },
            
            "model": {
                "name": model_results['model_name'],
                "problem_type": problem_type
            },
            
            "metrics": model_results['metrics'],
            
            "artifacts": {
                "model": "best_model.pkl",
                "evaluation_report": "evaluation_report.json",
                "feature_creation_log": "feature_creation_log.json",
                "feature_selection_log": "feature_selection_log.json",
                "run_metadata": "run_metadata.json"
            },
            
            "timing": {
                "total_seconds": total_time if total_time else 0
            }
        }
        
        metadata_path = output_path / "run_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(run_metadata, f, indent=2, default=str)
        print(f"   ✓ Saved metadata: {metadata_path}")
        
        # Log to MLflow
        if self.mlflow:
            self.mlflow.log_best_model(
                model_results['best_model'],
                model_results['model_name'],
                model_results['metrics']
            )


def main():
    parser = argparse.ArgumentParser(
        description="Complete AutoML Pipeline (v0.1-v0.8)"
    )
    parser.add_argument('data', help='Path to dataset (CSV)')
    parser.add_argument('--target', '-t', required=True, help='Target column name')
    parser.add_argument('--insights', '-i', help='Path to insights.json (optional)')
    parser.add_argument('--output', '-o', default='./outputs', help='Output directory')
    parser.add_argument('--no-rl', action='store_true', help='Disable RL optimization')
    parser.add_argument('--fresh-run', action='store_true', 
                        help='Run v0.1-v0.5 first (not implemented)')
    
    args = parser.parse_args()
    
    pipeline = CompletePipeline(
        use_existing_v05=not args.fresh_run,
        use_rl=not args.no_rl
    )
    
    results = pipeline.run(
        data_path=args.data,
        target_col=args.target,
        insights_path=args.insights,
        output_dir=args.output
    )
    
    print(f"\n🎯 Final Model: {results['model_name']}")
    print(f"📈 Metrics: {results['metrics']}")



# -----------------------------------------------------------------------------
# Unified Execution Wrapper
# -----------------------------------------------------------------------------

def run_pipeline(
    dataset_path: str,
    target: str,
    mode: str = "v2",
    output_dir: str = None,
    use_rl: bool = True
) -> Dict[str, Any]:
    """
    Unified entry point for the Streamlit Dashboard.
    Delegates to pipeline_router.py to handle v1/v2 switching.
    """
    import os
    
    # HARD VALIDATION
    if not dataset_path:
        raise ValueError("Pipeline blocked: dataset_path is empty")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset missing: {dataset_path}")
        
    from pipeline_router import run_pipeline as router_run
    
    return router_run(
        data_path=dataset_path,
        target_column=target,
        mode=mode,
        output_dir=output_dir,
        use_rl=use_rl
    )


if __name__ == "__main__":

    main()
