"""
Inference Bundle for Production-Grade ML Inference

This module provides the InferenceBundle class that bundles:
- Preprocessing pipeline (feature engineering)
- Trained model
- Feature names (both raw and engineered)
- Run metadata reference

WHY THIS DESIGN:
- Ensures inference uses EXACT same preprocessing as training
- Single artifact for deployment
- No hardcoded feature names
- Backward compatible with existing runs

Usage:
    # During training:
    bundle = InferenceBundle.create(preprocessor, model, raw_cols, run_id)
    bundle.save(path)
    
    # During inference:
    bundle = InferenceBundle.load(path)
    predictions = bundle.predict(raw_data)
"""

import joblib
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, field


@dataclass
class InferenceBundle:
    """
    Production inference bundle containing preprocessor + model.
    
    Design Rationale:
    - Preprocessor and model are coupled because inference MUST use
      the same transformations as training
    - Raw column names are stored to validate input at inference time
    - Feature names are stored for debugging and explainability
    """
    
    # Core components
    preprocessor: Any  # InsightDrivenFeatureEngineer instance
    model: Any  # Trained sklearn-compatible model
    
    # Schema information
    raw_columns: List[str] = field(default_factory=list)  # Original input columns
    engineered_columns: List[str] = field(default_factory=list)  # After preprocessing
    selected_columns: List[str] = field(default_factory=list)  # After feature selection
    
    # Metadata
    run_id: str = ""
    model_name: str = ""
    problem_type: str = ""
    target_column: str = ""
    
    # Version for compatibility
    bundle_version: str = "1.0"
    
    @classmethod
    def create(
        cls,
        preprocessor: Any,
        model: Any,
        raw_columns: List[str],
        engineered_columns: List[str],
        selected_columns: List[str],
        run_id: str,
        model_name: str,
        problem_type: str,
        target_column: str
    ) -> "InferenceBundle":
        """
        Create an inference bundle from training artifacts.
        
        Args:
            preprocessor: Fitted feature engineering pipeline
            model: Trained model
            raw_columns: Original dataset columns (minus target)
            engineered_columns: Columns after feature engineering
            selected_columns: Final columns after feature selection
            run_id: Training run identifier
            model_name: Model class name
            problem_type: 'binary_classification', 'regression', etc.
            target_column: Name of target column
        """
        return cls(
            preprocessor=preprocessor,
            model=model,
            raw_columns=raw_columns,
            engineered_columns=engineered_columns,
            selected_columns=selected_columns,
            run_id=run_id,
            model_name=model_name,
            problem_type=problem_type,
            target_column=target_column
        )
    
    def save(self, path: Union[str, Path]) -> None:
        """
        Save bundle to disk.
        
        The bundle is saved as a single pickle file containing all
        components needed for inference.
        """
        path = Path(path)
        
        bundle_data = {
            "preprocessor": self.preprocessor,
            "model": self.model,
            "raw_columns": self.raw_columns,
            "engineered_columns": self.engineered_columns,
            "selected_columns": self.selected_columns,
            "run_id": self.run_id,
            "model_name": self.model_name,
            "problem_type": self.problem_type,
            "target_column": self.target_column,
            "bundle_version": self.bundle_version
        }
        
        joblib.dump(bundle_data, path)
        print(f"   ✓ Saved inference bundle: {path}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "InferenceBundle":
        """
        Load bundle from disk.
        
        Raises:
            FileNotFoundError: If bundle file doesn't exist
            ValueError: If bundle version is incompatible
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Bundle not found: {path}")
        
        bundle_data = joblib.load(path)
        
        # Version check for future compatibility
        version = bundle_data.get("bundle_version", "0.0")
        if version.split(".")[0] != "1":
            raise ValueError(f"Incompatible bundle version: {version}")
        
        return cls(
            preprocessor=bundle_data["preprocessor"],
            model=bundle_data["model"],
            raw_columns=bundle_data.get("raw_columns", []),
            engineered_columns=bundle_data.get("engineered_columns", []),
            selected_columns=bundle_data.get("selected_columns", []),
            run_id=bundle_data.get("run_id", ""),
            model_name=bundle_data.get("model_name", ""),
            problem_type=bundle_data.get("problem_type", ""),
            target_column=bundle_data.get("target_column", "")
        )
    
    def validate_input(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate input DataFrame against expected schema.
        
        Returns:
            Dict with 'valid' (bool) and 'errors' (list of error messages)
        """
        errors = []
        
        # Check for missing columns
        missing = set(self.raw_columns) - set(df.columns)
        if missing:
            errors.append(f"Missing columns: {list(missing)}")
        
        # Check for unexpected columns (warning only)
        unexpected = set(df.columns) - set(self.raw_columns)
        warnings = []
        if unexpected:
            warnings.append(f"Unexpected columns (will be ignored): {list(unexpected)}")
        
        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings
        }
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply preprocessing pipeline to raw input.
        
        This uses the SAME preprocessor that was fitted during training,
        ensuring consistent feature engineering.
        """
        # Select only expected raw columns (in case extra columns provided)
        available_cols = [c for c in self.raw_columns if c in df.columns]
        df_input = df[available_cols].copy()
        
        # Apply feature engineering
        # The preprocessor's engineer_features returns (df_engineered, created_features)
        df_engineered, _ = self.preprocessor.engineer_features(df=df_input)
        
        # Select only the features used by the model
        available_selected = [c for c in self.selected_columns if c in df_engineered.columns]
        
        return df_engineered[available_selected]
    
    def predict(self, df: pd.DataFrame, validate: bool = True) -> np.ndarray:
        """
        Make predictions on raw input data.
        
        Args:
            df: Raw input DataFrame (unprocessed)
            validate: Whether to validate input schema
            
        Returns:
            Array of predictions
            
        Raises:
            ValueError: If validation fails and validate=True
        """
        if validate:
            validation = self.validate_input(df)
            if not validation["valid"]:
                raise ValueError(f"Input validation failed: {validation['errors']}")
        
        # Preprocess
        X = self.preprocess(df)
        
        # Predict
        return self.model.predict(X)
    
    def predict_proba(self, df: pd.DataFrame, validate: bool = True) -> Optional[np.ndarray]:
        """
        Get prediction probabilities (for classifiers).
        
        Returns None if model doesn't support predict_proba.
        """
        if not hasattr(self.model, 'predict_proba'):
            return None
        
        if validate:
            validation = self.validate_input(df)
            if not validation["valid"]:
                raise ValueError(f"Input validation failed: {validation['errors']}")
        
        # Preprocess
        X = self.preprocess(df)
        
        # Predict probabilities
        return self.model.predict_proba(X)
    
    def get_info(self) -> Dict[str, Any]:
        """Get bundle metadata for debugging/display."""
        return {
            "run_id": self.run_id,
            "model_name": self.model_name,
            "problem_type": self.problem_type,
            "target_column": self.target_column,
            "n_raw_columns": len(self.raw_columns),
            "n_engineered_columns": len(self.engineered_columns),
            "n_selected_columns": len(self.selected_columns),
            "raw_columns": self.raw_columns,
            "bundle_version": self.bundle_version
        }
