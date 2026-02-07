"""
AI Data Science Employee - Main AutoML Pipeline (v0.6-v0.8 Integration)

End-to-end production-grade AutoML pipeline:
1. v0.6: Feature Engineering & Selection
2. v0.7: AutoML Core (model training & evaluation)
3. v0.8: RL Optimization (self-improving)

Usage:
    from main_automl_pipeline import AutoMLPipeline
    
    pipeline = AutoMLPipeline()
    results = pipeline.run('path/to/data.csv', target_column='target')
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Any
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


class AutoMLPipeline:
    """
    Production-grade self-improving AutoML pipeline.
    
    Orchestrates v0.6 Feature Engineering, v0.7 AutoML Core,
    and v0.8 RL Optimization for end-to-end ML automation.
    """
    
    def __init__(
        self,
        output_dir: str = 'automl_output',
        use_rl: bool = True,
        verbose: bool = True
    ):
        """
        Initialize the AutoML pipeline.
        
        Args:
            output_dir: Directory for outputs
            use_rl: Whether to use RL optimization
            verbose: Enable verbose output
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_rl = use_rl
        self.verbose = verbose
        
        # Initialize components lazily
        self._feature_engineer = None
        self._feature_selector = None
        self._problem_detector = None
        self._data_splitter = None
        self._meta_learner = None
        self._model_pool = None
        self._trainer = None
        self._evaluator = None
        self._explainer = None
        self._rl_automl = None
    
    def run(
        self,
        data_path: str,
        target_column: str,
        problem_type: str = None,
        max_models: int = 5,
        tune_top_n: int = 3,
        n_trials: int = 50
    ) -> Dict:
        """
        Run the complete AutoML pipeline.
        
        Args:
            data_path: Path to dataset (CSV)
            target_column: Name of target column
            problem_type: Optional problem type override
            max_models: Maximum models to try
            tune_top_n: Number of top models to tune
            n_trials: Optuna trials per model
            
        Returns:
            Complete results dictionary
        """
        start_time = time.time()
        results = {'timestamp': datetime.now().isoformat()}
        
        print("\n" + "=" * 70)
        print("🚀 AI DATA SCIENCE EMPLOYEE - AutoML Pipeline (v0.6-v0.8)")
        print("=" * 70)
        
        # Step 1: Load data
        print("\n📊 STEP 1: Loading Data")
        print("-" * 50)
        df = pd.read_csv(data_path)
        print(f"   Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Step 2: Detect problem type
        print("\n🔍 STEP 2: Problem Detection")
        print("-" * 50)
        from ds_agent_v0_7.automl.problem_detector import ProblemDetector
        
        if problem_type is None:
            problem_type = ProblemDetector.detect(df, target_column)
        
        print(f"   Problem type: {problem_type}")
        results['problem_type'] = problem_type
        
        # Step 3: Feature Engineering (v0.6)
        print("\n🔧 STEP 3: Feature Engineering (v0.6)")
        print("-" * 50)
        from ds_agent_v0_6.feature_engineering.insight_driven_creator import InsightDrivenFeatureEngineer
        from ds_agent_v0_6.feature_engineering.feature_selector import ThreeStageFeatureSelector
        
        # Engineer features
        engineer = InsightDrivenFeatureEngineer(dataset=X)
        X_engineered, created_features = engineer.engineer_features()
        print(f"   Created {len(created_features)} new features")
        
        # Select features
        selector = ThreeStageFeatureSelector(
            X=X_engineered,
            y=y,
            problem_type=problem_type
        )
        X_selected, selection_log = selector.select_features()
        print(f"   Selected {X_selected.shape[1]} final features")
        
        results['feature_engineering'] = {
            'created_features': len(created_features),
            'selected_features': X_selected.shape[1],
            'selection_log': selection_log
        }
        
        # Save feature logs
        engineer.save_creation_log(str(self.output_dir / 'feature_creation_log.json'))
        selector.save_selection_report(str(self.output_dir / 'feature_selection_log.json'))
        
        # Step 4: Data Splitting
        print("\n📂 STEP 4: Data Splitting")
        print("-" * 50)
        from ds_agent_v0_7.automl.data_splitter import SmartDataSplitter
        
        splitter = SmartDataSplitter()
        splits = splitter.split(X_selected, y, problem_type)
        
        # Step 5: Meta-Learning
        print("\n📚 STEP 5: Meta-Learning")
        print("-" * 50)
        from ds_agent_v0_7.automl.meta_learner import MetaLearner
        
        meta_learner = MetaLearner(db_path=str(self.output_dir / 'experience.db'))
        profile = meta_learner.profile_dataset(X_selected, y, problem_type)
        recommendation = meta_learner.get_similar_datasets(profile)
        
        if recommendation:
            print(f"   Recommended: {recommendation['recommended_model']}")
        
        # Step 6: Model Training (v0.7)
        print("\n🏋️ STEP 6: Model Training (v0.7)")
        print("-" * 50)
        from ds_agent_v0_7.automl.model_pool import ModelPoolManager
        from ds_agent_v0_7.automl.trainer import TwoStageTrainer
        
        model_pool = ModelPoolManager(problem_type, recommendation)
        trainer = TwoStageTrainer(model_pool, problem_type)
        
        # Use RL for model selection if enabled
        if self.use_rl:
            print("\n🎮 Using RL-Optimized Model Selection")
            from ds_agent_v0_8.rl.rl_automl import RLOptimizedAutoML
            
            rl_automl = RLOptimizedAutoML(
                db_path=str(self.output_dir / 'rl_experience.db'),
                agent_path=str(self.output_dir / 'rl_agents')
            )
            
            rl_results = rl_automl.run_optimized_selection(
                X=splits['X_train'],
                y=splits['y_train'],
                problem_type=problem_type,
                model_pool=model_pool,
                trainer=trainer,
                max_models=max_models
            )
            
            results['rl_optimization'] = rl_results.get('episode_summary', {})
        
        # Stage 1: Baseline training
        training_results = trainer.stage1_baseline(
            splits['X_train'], 
            splits['y_train'],
            cv=3
        )
        
        # Stage 2: Tune top models
        tuning_results = trainer.stage2_smart_tuning(
            splits['X_train'],
            splits['y_train'],
            top_n=tune_top_n,
            n_trials=n_trials
        )
        
        # Train final models
        final_models = trainer.train_final_models(
            splits['X_train'],
            splits['y_train']
        )
        
        results['training'] = {
            'baseline_results': training_results,
            'tuning_results': tuning_results
        }
        
        # Step 7: Evaluation
        print("\n📊 STEP 7: Model Evaluation")
        print("-" * 50)
        from ds_agent_v0_7.automl.evaluator import ModelEvaluator
        
        evaluator = ModelEvaluator(problem_type)
        eval_results = evaluator.evaluate_on_test(
            final_models,
            splits['X_test'],
            splits['y_test']
        )
        
        selection = evaluator.select_best_model(eval_results, final_models)
        
        results['evaluation'] = {
            'model_scores': eval_results,
            'best_model': selection.get('model_name') or selection.get('model_names'),
            'best_metrics': selection['metrics']
        }
        
        print(f"\n🏆 Best Model: {selection.get('model_name') or selection.get('model_names')}")
        print(f"   Metrics: {selection['metrics']}")
        
        # Step 8: Explainability
        print("\n🔍 STEP 8: Model Explainability")
        print("-" * 50)
        from ds_agent_v0_7.automl.explainability import ExplainabilityEngine
        
        try:
            explainer = ExplainabilityEngine(
                model=selection['final_model'],
                X_train=splits['X_train'],
                X_test=splits['X_test'],
                feature_names=X_selected.columns.tolist(),
                problem_type=problem_type
            )
            explainer.generate_explanations(str(self.output_dir / 'explanations'))
        except Exception as e:
            print(f"   ⚠️ Explainability failed: {e}")
        
        # Step 9: Store experience
        print("\n💾 STEP 9: Storing Experience")
        print("-" * 50)
        
        meta_learner.store_experience({
            'n_rows': profile['n_rows'],
            'n_cols': profile['n_cols'],
            'pct_categorical': profile.get('pct_categorical', 0),
            'pct_numeric': profile.get('pct_numeric', 0),
            'pct_missing': profile.get('pct_missing', 0),
            'target_cardinality': profile['target_cardinality'],
            'problem_type': problem_type,
            'best_model': selection.get('model_name') or str(selection.get('model_names')),
            'best_score': list(selection['metrics'].values())[0] if selection['metrics'] else 0,
            'training_time_sec': time.time() - start_time,
            'features_selected': X_selected.shape[1]
        })
        
        print(f"   Total experiences: {meta_learner.get_experience_count()}")
        
        # Final summary
        total_time = time.time() - start_time
        results['total_time_sec'] = total_time
        
        print("\n" + "=" * 70)
        print("✅ AUTOML PIPELINE COMPLETE")
        print("=" * 70)
        print(f"   Total time: {total_time:.2f}s")
        print(f"   Best model: {selection.get('model_name') or selection.get('model_names')}")
        print(f"   Output dir: {self.output_dir}")
        
        # Save final results
        with open(self.output_dir / 'automl_results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        return results


def main():
    """CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='AI Data Science Employee - AutoML Pipeline')
    parser.add_argument('data_path', help='Path to dataset (CSV)')
    parser.add_argument('--target', '-t', required=True, help='Target column name')
    parser.add_argument('--output', '-o', default='automl_output', help='Output directory')
    parser.add_argument('--problem-type', '-p', help='Problem type override')
    parser.add_argument('--max-models', type=int, default=5, help='Max models to try')
    parser.add_argument('--no-rl', action='store_true', help='Disable RL optimization')
    
    args = parser.parse_args()
    
    pipeline = AutoMLPipeline(
        output_dir=args.output,
        use_rl=not args.no_rl
    )
    
    results = pipeline.run(
        data_path=args.data_path,
        target_column=args.target,
        problem_type=args.problem_type,
        max_models=args.max_models
    )
    
    return results


if __name__ == "__main__":
    main()
