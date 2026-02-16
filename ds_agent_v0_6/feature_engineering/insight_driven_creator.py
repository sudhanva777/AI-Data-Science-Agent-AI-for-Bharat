"""
AI Data Science Employee v0.6 - Insight-Driven Feature Creator

Creates intelligent features based on v0.5 insights:
- Interaction features from correlations
- Temporal features with cyclical encoding
- Domain features from dominant categories
- Smart categorical encoding
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')


@dataclass
class FeatureCreationLog:
    """Logs all feature creation operations."""
    interaction_features: List[Dict[str, str]] = field(default_factory=list)
    temporal_features: List[str] = field(default_factory=list)
    domain_features: List[str] = field(default_factory=list)
    transformations: List[Dict[str, str]] = field(default_factory=list)
    encoding: List[Dict[str, Any]] = field(default_factory=list)
    text_features: Dict[str, Any] = field(default_factory=dict)  # TF-IDF features
    
    def to_dict(self) -> Dict:
        return {
            'interaction_features': self.interaction_features,
            'temporal_features': self.temporal_features,
            'domain_features': self.domain_features,
            'transformations': self.transformations,
            'encoding': self.encoding,
            'text_features': self.text_features
        }
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


class InsightDrivenFeatureEngineer:
    """
    Creates intelligent features based on v0.5 insights.
    
    Reads insights.json and creates:
    - Interaction features from correlation patterns
    - Temporal features (cyclical encoding, lags)
    - Domain features from dominant categories
    - Numeric transformations (log, sqrt)
    - Smart categorical encoding
    """
    
    def __init__(
        self, 
        insights_path: Optional[str] = None,
        dataset: Optional[pd.DataFrame] = None,
        target_column: Optional[str] = None,
        correlation_threshold: float = 0.7,
        skewness_threshold: float = 1.0
    ):
        """
        Initialize the feature engineer.
        
        Args:
            insights_path: Path to insights.json from v0.5
            dataset: Cleaned pandas DataFrame
            target_column: Name of target column (for target encoding)
            correlation_threshold: Min correlation for interaction features
            skewness_threshold: Threshold for applying transformations
        """
        self.insights_path = Path(insights_path) if insights_path else None
        self.dataset = dataset.copy() if dataset is not None else None
        self.target_column = target_column
        self.correlation_threshold = correlation_threshold
        self.skewness_threshold = skewness_threshold
        
        self.insights = self._load_insights()
        self.log = FeatureCreationLog()
        self.created_features: List[str] = []
        self.tfidf_vectorizers: Dict[str, Any] = {}  # Store fitted vectorizers for inference
        
    def _load_insights(self) -> Dict:
        """Load insights from JSON file."""
        if self.insights_path and self.insights_path.exists():
            try:
                with open(self.insights_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"⚠️ Could not load insights: {e}")
                return {}
        return {}
    
    def engineer_features(
        self,
        df: Optional[pd.DataFrame] = None,
        target: Optional[pd.Series] = None
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Main orchestrator for feature engineering.
        
        Args:
            df: Optional DataFrame (uses self.dataset if not provided)
            target: Optional target Series for target encoding
            
        Returns:
            - Engineered DataFrame
            - List of created feature names
        """
        if df is not None:
            self.dataset = df.copy()
        
        if self.dataset is None:
            raise ValueError("No dataset provided for feature engineering")
        
        print("\n" + "=" * 60)
        print("v0.6 FEATURE ENGINEERING")
        print("=" * 60)
        
        df_engineered = self.dataset.copy()
        
        # 1. Create interaction features from correlations
        print("\n📊 Creating interaction features...")
        df_engineered = self._create_interaction_features(df_engineered)
        
        # 2. Create temporal features
        print("📅 Creating temporal features...")
        df_engineered = self._create_temporal_features(df_engineered)
        
        # 3. Create domain features from dominant categories
        print("🏷️ Creating domain features...")
        df_engineered = self._create_domain_features(df_engineered)
        
        # 4. Apply numeric transformations
        print("📐 Applying numeric transformations...")
        df_engineered = self._apply_transformations(df_engineered)
        
        # 5. Encode categorical variables
        print("🔢 Encoding categorical variables...")
        df_engineered = self._encode_categoricals(df_engineered, target)
        
        # 6. Extract TF-IDF text features (optional)
        print("📝 Extracting text features (TF-IDF)...")
        df_engineered = self._extract_text_features(df_engineered)
        
        print(f"\n✅ Feature engineering complete!")
        print(f"   Original features: {len(self.dataset.columns)}")
        print(f"   New features created: {len(self.created_features)}")
        print(f"   Total features: {len(df_engineered.columns)}")
        
        return df_engineered, self.created_features
    
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features from correlation insights.
        
        For each strong correlation (r > threshold):
        - Create: featureA × featureB
        - Create: featureA / featureB (with zero-handling)
        - Create: featureA - featureB
        """
        # Try to get correlations from insights
        correlations = self.insights.get('correlations', [])
        
        # If no correlations in insights, compute from data
        if not correlations:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) >= 2:
                corr_matrix = df[numeric_cols].corr()
                
                # Find strong correlations
                for i, col1 in enumerate(numeric_cols):
                    for col2 in numeric_cols[i+1:]:
                        corr_val = abs(corr_matrix.loc[col1, col2])
                        if corr_val > self.correlation_threshold and corr_val < 0.99:
                            correlations.append({
                                'feature1': col1,
                                'feature2': col2,
                                'correlation': corr_val
                            })
        
        # Create interaction features
        for corr in correlations:
            feat1 = corr.get('feature1') or corr.get('column1')
            feat2 = corr.get('feature2') or corr.get('column2')
            
            if feat1 not in df.columns or feat2 not in df.columns:
                continue
            
            if not np.issubdtype(df[feat1].dtype, np.number) or \
               not np.issubdtype(df[feat2].dtype, np.number):
                continue
            
            # Multiply
            mult_name = f"{feat1}_x_{feat2}"
            if mult_name not in df.columns:
                df[mult_name] = df[feat1] * df[feat2]
                self.created_features.append(mult_name)
                self.log.interaction_features.append({
                    'name': mult_name,
                    'operation': 'multiply',
                    'features': [feat1, feat2]
                })
            
            # Divide (with zero handling)
            div_name = f"{feat1}_div_{feat2}"
            if div_name not in df.columns:
                df[div_name] = df[feat1] / df[feat2].replace(0, np.nan)
                df[div_name] = df[div_name].fillna(0)
                self.created_features.append(div_name)
                self.log.interaction_features.append({
                    'name': div_name,
                    'operation': 'divide',
                    'features': [feat1, feat2]
                })
            
            # Difference
            diff_name = f"{feat1}_minus_{feat2}"
            if diff_name not in df.columns:
                df[diff_name] = df[feat1] - df[feat2]
                self.created_features.append(diff_name)
                self.log.interaction_features.append({
                    'name': diff_name,
                    'operation': 'subtract',
                    'features': [feat1, feat2]
                })
        
        print(f"   ✓ Created {len(self.log.interaction_features)} interaction features")
        return df
    
    def _create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create temporal features from datetime columns.
        
        - Cyclical encoding: month_sin, month_cos
        - Components: quarter, day_of_week, is_weekend, is_month_end
        - Lag features for time series
        """
        # Find datetime columns
        date_cols = []
        
        # Check insights for temporal patterns
        temporal_patterns = self.insights.get('temporal_patterns', {})
        if temporal_patterns:
            date_cols.extend(temporal_patterns.get('date_columns', []))
        
        # Auto-detect datetime columns
        for col in df.columns:
            if df[col].dtype == 'datetime64[ns]':
                if col not in date_cols:
                    date_cols.append(col)
            elif df[col].dtype == 'object':
                # Try to parse as datetime
                try:
                    sample = df[col].dropna().head(100)
                    pd.to_datetime(sample)
                    if col not in date_cols:
                        date_cols.append(col)
                except:
                    pass
        
        for col in date_cols:
            if col not in df.columns:
                continue
                
            # Convert to datetime
            try:
                df[col] = pd.to_datetime(df[col])
            except:
                continue
            
            # Cyclical month encoding
            month_sin_name = f"{col}_month_sin"
            month_cos_name = f"{col}_month_cos"
            
            if month_sin_name not in df.columns:
                df[month_sin_name] = np.sin(2 * np.pi * df[col].dt.month / 12)
                self.created_features.append(month_sin_name)
                self.log.temporal_features.append(month_sin_name)
            
            if month_cos_name not in df.columns:
                df[month_cos_name] = np.cos(2 * np.pi * df[col].dt.month / 12)
                self.created_features.append(month_cos_name)
                self.log.temporal_features.append(month_cos_name)
            
            # Quarter
            quarter_name = f"{col}_quarter"
            if quarter_name not in df.columns:
                df[quarter_name] = df[col].dt.quarter
                self.created_features.append(quarter_name)
                self.log.temporal_features.append(quarter_name)
            
            # Day of week
            dow_name = f"{col}_day_of_week"
            if dow_name not in df.columns:
                df[dow_name] = df[col].dt.dayofweek
                self.created_features.append(dow_name)
                self.log.temporal_features.append(dow_name)
            
            # Is weekend
            weekend_name = f"{col}_is_weekend"
            if weekend_name not in df.columns:
                df[weekend_name] = df[col].dt.dayofweek.isin([5, 6]).astype(int)
                self.created_features.append(weekend_name)
                self.log.temporal_features.append(weekend_name)
            
            # Is month end
            month_end_name = f"{col}_is_month_end"
            if month_end_name not in df.columns:
                df[month_end_name] = df[col].dt.is_month_end.astype(int)
                self.created_features.append(month_end_name)
                self.log.temporal_features.append(month_end_name)
        
        print(f"   ✓ Created {len(self.log.temporal_features)} temporal features")
        return df
    
    def _create_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create domain features from dominant categories in insights.
        
        For each dominant category value:
        - Create binary indicator: is_{category_value}
        """
        dominant_categories = self.insights.get('dominant_categories', [])
        
        # Also check insights for category patterns
        insights_list = self.insights.get('insights', [])
        for insight in insights_list:
            if isinstance(insight, dict):
                text = insight.get('text', '')
                source = insight.get('source', '')
                
                # Check if insight mentions dominant category
                if 'dominant' in text.lower() or 'majority' in text.lower():
                    # Try to extract column and value
                    if source and source in df.columns:
                        dominant_categories.append({
                            'column': source,
                            'value': df[source].mode().iloc[0] if len(df[source].mode()) > 0 else None
                        })
        
        for dom_cat in dominant_categories:
            col = dom_cat.get('column')
            value = dom_cat.get('value')
            
            if col and value and col in df.columns:
                # Sanitize feature name
                safe_value = str(value).replace(' ', '_').replace('-', '_')[:20]
                feat_name = f"is_{col}_{safe_value}"
                
                if feat_name not in df.columns:
                    df[feat_name] = (df[col] == value).astype(int)
                    self.created_features.append(feat_name)
                    self.log.domain_features.append(feat_name)
        
        print(f"   ✓ Created {len(self.log.domain_features)} domain features")
        return df
    
    def _apply_transformations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply numeric transformations for skewed distributions.
        
        For columns with |skewness| > threshold:
        - Apply log transform: col_log = log(col + shift)
        - Apply sqrt transform: col_sqrt = sqrt(col + shift)
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Exclude target and already created features
        exclude_cols = self.created_features.copy()
        if self.target_column:
            exclude_cols.append(self.target_column)
        
        numeric_cols = [c for c in numeric_cols if c not in exclude_cols]
        
        for col in numeric_cols:
            try:
                skewness = df[col].skew()
                
                if abs(skewness) > self.skewness_threshold:
                    # Shift value for handling zeros and negatives
                    min_val = df[col].min()
                    shift = 1 - min_val if min_val <= 0 else 0
                    
                    # Log transform
                    log_name = f"{col}_log"
                    if log_name not in df.columns:
                        df[log_name] = np.log1p(df[col] + shift)
                        self.created_features.append(log_name)
                        self.log.transformations.append({
                            'original': col,
                            'new': log_name,
                            'method': 'log',
                            'skewness': float(skewness)
                        })
                    
                    # Sqrt transform
                    sqrt_name = f"{col}_sqrt"
                    if sqrt_name not in df.columns:
                        df[sqrt_name] = np.sqrt(df[col] + shift)
                        self.created_features.append(sqrt_name)
                        self.log.transformations.append({
                            'original': col,
                            'new': sqrt_name,
                            'method': 'sqrt',
                            'skewness': float(skewness)
                        })
            except Exception as e:
                continue
        
        print(f"   ✓ Applied {len(self.log.transformations)} transformations")
        return df
    
    def _encode_categoricals(
        self, 
        df: pd.DataFrame,
        target: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Smart categorical encoding based on cardinality.
        
        - cardinality < 10: One-hot encoding
        - 10 <= cardinality <= 100: Frequency encoding
        - cardinality > 100: Target encoding (with CV)
        """
        # Get categorical columns
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Exclude columns that might be IDs or dates
        exclude_patterns = ['id', 'date', 'time', 'name', 'description', 'text']
        cat_cols = [
            c for c in cat_cols 
            if not any(p in c.lower() for p in exclude_patterns)
        ]
        
        for col in cat_cols:
            cardinality = df[col].nunique()
            
            if cardinality < 10:
                # One-hot encoding
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df = pd.concat([df, dummies], axis=1)
                
                for dcol in dummies.columns:
                    self.created_features.append(dcol)
                
                self.log.encoding.append({
                    'column': col,
                    'method': 'one_hot',
                    'cardinality': cardinality,
                    'new_columns': list(dummies.columns)
                })
                
                # Drop original
                df = df.drop(columns=[col])
                
            elif cardinality <= 100:
                # Frequency encoding
                freq_map = df[col].value_counts(normalize=True)
                freq_name = f"{col}_freq"
                df[freq_name] = df[col].map(freq_map)
                self.created_features.append(freq_name)
                
                self.log.encoding.append({
                    'column': col,
                    'method': 'frequency',
                    'cardinality': cardinality,
                    'new_columns': [freq_name]
                })
                
                # Drop original
                df = df.drop(columns=[col])
                
            else:
                # High cardinality: target encoding or frequency if no target
                if target is not None and len(target) == len(df):
                    try:
                        from sklearn.preprocessing import TargetEncoder
                        
                        encoder = TargetEncoder(cv=5)
                        te_name = f"{col}_target_enc"
                        df[te_name] = encoder.fit_transform(
                            df[[col]], target
                        ).flatten()
                        self.created_features.append(te_name)
                        
                        self.log.encoding.append({
                            'column': col,
                            'method': 'target_encoding',
                            'cardinality': cardinality,
                            'new_columns': [te_name]
                        })
                    except ImportError:
                        # Fall back to frequency encoding
                        freq_map = df[col].value_counts(normalize=True)
                        freq_name = f"{col}_freq"
                        df[freq_name] = df[col].map(freq_map)
                        self.created_features.append(freq_name)
                        
                        self.log.encoding.append({
                            'column': col,
                            'method': 'frequency',
                            'cardinality': cardinality,
                            'new_columns': [freq_name],
                            'note': 'TargetEncoder not available'
                        })
                else:
                    # No target, use frequency encoding
                    freq_map = df[col].value_counts(normalize=True)
                    freq_name = f"{col}_freq"
                    df[freq_name] = df[col].map(freq_map)
                    self.created_features.append(freq_name)
                    
                    self.log.encoding.append({
                        'column': col,
                        'method': 'frequency',
                        'cardinality': cardinality,
                        'new_columns': [freq_name],
                        'note': 'No target provided'
                    })
                
                # Drop original
                df = df.drop(columns=[col])
        
        print(f"   ✓ Encoded {len(self.log.encoding)} categorical columns")
        return df
    
    def _extract_text_features(
        self, 
        df: pd.DataFrame,
        max_features: int = 500,
        min_df: int = 2,
        max_df: float = 0.95
    ) -> pd.DataFrame:
        """
        Extract TF-IDF features from text columns.
        
        Auto-detects text columns based on:
        - Object dtype
        - High unique ratio (>50%) OR average string length > 50
        
        Args:
            df: Input DataFrame
            max_features: Maximum number of TF-IDF features per column
            min_df: Minimum document frequency
            max_df: Maximum document frequency
            
        Returns:
            DataFrame with TF-IDF features added
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        # Check if we are in inference mode (vectorizers already fitted)
        is_inference = len(self.tfidf_vectorizers) > 0
        
        target_columns = []
        
        if is_inference:
            # In inference, use columns we have vectorizers for
            # (provided they exist in the current dataframe)
            target_columns = [col for col in self.tfidf_vectorizers.keys() if col in df.columns]
            if not target_columns:
                return df
            print(f"   📝 Applying pre-fitted TF-IDF to: {target_columns}")
        else:
            # In training, detect text columns
            for col in df.columns:
                if df[col].dtype == 'object':
                    # Check if it looks like free text
                    unique_ratio = df[col].nunique() / len(df)
                    avg_length = df[col].astype(str).str.len().mean()
                    
                    # Text column: many unique values OR long average string length
                    if unique_ratio > 0.5 or avg_length > 50:
                        target_columns.append(col)
                        
            if not target_columns:
                print("   ⚠️ No text columns detected for TF-IDF")
                self.log.text_features = {
                    'enabled': False,
                    'reason': 'no_text_columns_detected'
                }
                return df
            
            print(f"   📝 Detected text columns: {target_columns}")
        
        tfidf_features_created = []
        source_columns = []
        
        for col in target_columns:
            try:
                # Fill NaN with empty string
                text_data = df[col].fillna('').astype(str)
                
                # Skip if all empty
                if text_data.str.strip().str.len().sum() == 0:
                    continue
                
                if is_inference:
                    # TRANSFORM ONLY (Inference)
                    vectorizer = self.tfidf_vectorizers[col]
                    tfidf_matrix = vectorizer.transform(text_data)
                else:
                    # FIT & TRANSFORM (Training)
                    vectorizer = TfidfVectorizer(
                        max_features=max_features,
                        min_df=min_df,
                        max_df=max_df,
                        stop_words='english',
                        ngram_range=(1, 2)  # Unigrams and bigrams
                    )
                    tfidf_matrix = vectorizer.fit_transform(text_data)
                    # Store vectorizer for inference
                    self.tfidf_vectorizers[col] = vectorizer
                
                # Create feature names
                feature_names = [f"tfidf_{col}_{name}" for name in vectorizer.get_feature_names_out()]
                
                # Convert to DataFrame
                tfidf_df = pd.DataFrame(
                    tfidf_matrix.toarray(),
                    columns=feature_names,
                    index=df.index
                )
                
                # Add to main DataFrame
                df = pd.concat([df, tfidf_df], axis=1)
                
                # Drop original text column
                df = df.drop(columns=[col])
                
                # Track created features
                tfidf_features_created.extend(feature_names)
                if not is_inference:
                    self.created_features.extend(feature_names)
                source_columns.append(col)
                
                mode_str = "Applied" if is_inference else "Created"
                print(f"   ✓ {mode_str} {len(feature_names)} TF-IDF features from '{col}'")
                
            except Exception as e:
                print(f"   ⚠️ TF-IDF extraction failed for '{col}': {e}")
                continue
        
        # Log text feature extraction (update log even in inference if needed, but primarily for training)
        if not is_inference:
            self.log.text_features = {
                'enabled': len(tfidf_features_created) > 0,
                'method': 'tfidf',
                'source_columns': source_columns,
                'max_features': max_features,
                'features_created': tfidf_features_created,
                'total_features': len(tfidf_features_created)
            }
        
        return df
    
    def get_creation_log(self) -> Dict:
        """Return the feature creation log."""
        return self.log.to_dict()
    
    def save_creation_log(self, output_path: str):
        """Save feature creation log to JSON file (best-effort, never raises)."""
        try:
            from pathlib import Path
            import json as _json
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                if hasattr(self.log, 'to_json'):
                    f.write(self.log.to_json())
                else:
                    _json.dump(self.log, f, indent=4, default=str)
            print(f"   💾 Saved feature creation log: {output_path}")
        except Exception as e:
            print(f"   ⚠️ Warning: Could not save creation log to {output_path}: {e}")
