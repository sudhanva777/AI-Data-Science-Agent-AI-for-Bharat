"""
AI Data Science Employee v0.7 - Explainability Engine

Generate model explanations:
- Feature importance plots
- SHAP summary plots
- Partial dependence plots
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')


class ExplainabilityEngine:
    """
    Generate feature importance and SHAP explanations.
    """
    
    def __init__(
        self, 
        model: Any, 
        X_train: pd.DataFrame, 
        X_test: pd.DataFrame, 
        feature_names: List[str],
        problem_type: str = 'classification'
    ):
        """
        Initialize explainability engine.
        
        Args:
            model: Trained model
            X_train: Training features (for background)
            X_test: Test features (for explanations)
            feature_names: List of feature names
            problem_type: Type of ML problem
        """
        self.model = model
        self.X_train = X_train.copy()
        self.X_test = X_test.copy()
        self.feature_names = feature_names
        self.problem_type = problem_type
        
        # Clean data
        for df in [self.X_train, self.X_test]:
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            for col in df.columns:
                df[col] = df[col].fillna(df[col].median())
    
    def generate_explanations(self, output_dir: str = 'explanations/'):
        """
        Create all explanation artifacts.
        
        Args:
            output_dir: Directory to save outputs
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "=" * 60)
        print("GENERATING EXPLANATIONS")
        print("=" * 60)
        
        # 1. Feature Importance
        print("\n📊 Feature Importance...")
        self._plot_feature_importance(output_path)
        
        # 2. SHAP values
        print("📈 SHAP Analysis...")
        self._plot_shap_summary(output_path)
        
        # 3. Partial Dependence Plots
        print("📉 Partial Dependence...")
        self._plot_partial_dependence(output_path)
        
        print(f"\n✅ Explanations saved to: {output_path}")
    
    def _plot_feature_importance(self, output_dir: Path):
        """
        Extract and plot feature importance.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("   ⚠️ matplotlib not installed")
            return
        
        # Get importances
        importances = None
        
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importances = np.abs(self.model.coef_).flatten()
            if len(importances) > len(self.feature_names):
                importances = importances[:len(self.feature_names)]
        else:
            # Try to get from ensemble
            if hasattr(self.model, 'models'):
                for m in self.model.models:
                    if hasattr(m, 'feature_importances_'):
                        importances = m.feature_importances_
                        break
        
        if importances is None:
            print("   ⚠️ Model does not support feature importance")
            return
        
        # Ensure same length
        if len(importances) != len(self.feature_names):
            print(f"   ⚠️ Importance length mismatch")
            return
        
        # Sort features
        indices = np.argsort(importances)[::-1][:20]  # Top 20
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        y_pos = np.arange(len(indices))
        ax.barh(y_pos, importances[indices], align='center', color='steelblue')
        ax.set_yticks(y_pos)
        ax.set_yticklabels([self.feature_names[i] for i in indices])
        ax.invert_yaxis()
        ax.set_xlabel('Feature Importance')
        ax.set_title('Top 20 Most Important Features')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Saved feature_importance.png")
        
        # Save to JSON
        importance_dict = {
            self.feature_names[i]: float(importances[i])
            for i in indices
        }
        
        with open(output_dir / 'feature_importance.json', 'w') as f:
            json.dump(importance_dict, f, indent=2)
        
        print(f"   ✓ Saved feature_importance.json")
    
    def _plot_shap_summary(self, output_dir: Path):
        """
        Generate SHAP summary plot.
        """
        try:
            import shap
            import matplotlib.pyplot as plt
        except ImportError:
            print("   ⚠️ shap not installed, skipping SHAP analysis")
            return
        
        try:
            # Sample data for performance
            sample_size = min(100, len(self.X_test))
            X_sample = self.X_test.iloc[:sample_size]
            
            # Create explainer based on model type
            if hasattr(self.model, 'feature_importances_'):
                # Tree-based model
                try:
                    explainer = shap.TreeExplainer(self.model)
                    shap_values = explainer.shap_values(X_sample)
                except:
                    # Fallback to permutation
                    explainer = shap.Explainer(self.model.predict, self.X_train.iloc[:100])
                    shap_values = explainer(X_sample).values
            else:
                # Linear or other model
                background = shap.sample(self.X_train, 100)
                explainer = shap.KernelExplainer(
                    self.model.predict,
                    background
                )
                shap_values = explainer.shap_values(X_sample)
            
            # Handle multi-output (classification)
            if isinstance(shap_values, list):
                shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            
            # Summary plot
            plt.figure(figsize=(10, 8))
            shap.summary_plot(
                shap_values, 
                X_sample,
                feature_names=self.feature_names,
                show=False
            )
            plt.tight_layout()
            plt.savefig(output_dir / 'shap_summary.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"   ✓ Saved shap_summary.png")
            
        except Exception as e:
            print(f"   ⚠️ SHAP analysis failed: {e}")
    
    def _plot_partial_dependence(self, output_dir: Path):
        """
        Partial dependence plots for top features.
        """
        try:
            import matplotlib.pyplot as plt
            from sklearn.inspection import PartialDependenceDisplay
        except ImportError:
            print("   ⚠️ Required libraries not available")
            return
        
        try:
            # Get top 3 important features
            if hasattr(self.model, 'feature_importances_'):
                importances = self.model.feature_importances_
            elif hasattr(self.model, 'coef_'):
                importances = np.abs(self.model.coef_).flatten()
            else:
                print("   ⚠️ Cannot determine top features")
                return
            
            top_features = np.argsort(importances)[::-1][:3]
            
            # Check if model supports PDP
            if not hasattr(self.model, 'predict'):
                return
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            
            PartialDependenceDisplay.from_estimator(
                self.model,
                self.X_train,
                features=top_features.tolist(),
                ax=axes,
                n_cols=3
            )
            
            plt.tight_layout()
            plt.savefig(output_dir / 'partial_dependence.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"   ✓ Saved partial_dependence.png")
            
        except Exception as e:
            print(f"   ⚠️ Partial dependence failed: {e}")
    
    def get_feature_importance_dict(self) -> Dict[str, float]:
        """
        Get feature importance as dictionary.
        
        Returns:
            Dictionary of feature name -> importance
        """
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importances = np.abs(self.model.coef_).flatten()
        else:
            return {}
        
        return dict(zip(self.feature_names, importances.tolist()))
