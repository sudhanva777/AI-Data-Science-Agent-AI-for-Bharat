"""
Multivariate Analyzer - Clustering, PCA, Feature Interactions
"""
import pandas as pd
import numpy as np
from typing import Dict, Any
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

from .base_analyzer import BaseAnalyzer
from ..config.eda_config import AnalysisResult


class MultivariateAnalyzer(BaseAnalyzer):
    """
    Performs multivariate analysis:
    - Principal Component Analysis (PCA)
    - Clustering (K-Means)
    - Feature interactions
    """
    
    def __init__(self, config):
        super().__init__(name="MultivariateAnalyzer", config=config)
    
    def execute(
        self, 
        data: pd.DataFrame,
        context: Dict[str, Any]
    ) -> AnalysisResult:
        """
        Execute multivariate analysis
        
        Args:
            data: Input DataFrame
            context: Analysis context
            
        Returns:
            AnalysisResult with multivariate analysis
        """
        self.log_info("Running multivariate analysis...")
        
        results = {}
        insights = []
        
        # Get numeric columns only
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        target_col = context.get("target_info", {}).get("target_column")
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
        
        if len(numeric_cols) < 2:
            self.log_warning("Insufficient numeric features for multivariate analysis")
            return AnalysisResult(
                analyzer_name="MultivariateAnalyzer",
                analysis_type="multivariate",
                results={"error": "Insufficient numeric features"},
                insights=[],
                warnings=["Less than 2 numeric features available"]
            )
        
        # Prepare data (remove missing values)
        df_numeric = data[numeric_cols].dropna()
        
        if len(df_numeric) < 10:
            self.log_warning("Insufficient samples for multivariate analysis")
            return AnalysisResult(
                analyzer_name="MultivariateAnalyzer",
                analysis_type="multivariate",
                results={"error": "Insufficient samples"},
                insights=[],
                warnings=["Less than 10 complete samples available"]
            )
        
        # 1. PCA Analysis
        if self.config.enable_pca and len(numeric_cols) >= 2:
            self.log_info("  - Running PCA...")
            pca_results = self._perform_pca(df_numeric, numeric_cols)
            results["pca"] = pca_results
            insights.extend(self._generate_pca_insights(pca_results))
        
        # 2. Clustering Analysis
        if self.config.enable_clustering and len(numeric_cols) >= 2:
            self.log_info("  - Running clustering...")
            cluster_results = self._perform_clustering(df_numeric)
            results["clustering"] = cluster_results
            insights.extend(self._generate_clustering_insights(cluster_results))
        
        self.log_info(f"Multivariate analysis complete")
        
        return AnalysisResult(
            analyzer_name="MultivariateAnalyzer",
            analysis_type="multivariate",
            results=results,
            insights=insights,
            metadata={"n_features": len(numeric_cols)}
        )
    
    def _perform_pca(self, data: pd.DataFrame, feature_names: list) -> Dict[str, Any]:
        """Perform PCA analysis"""
        # Standardize data
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        
        # Fit PCA
        n_components = min(len(feature_names), len(data))
        pca = PCA(n_components=n_components)
        pca.fit(data_scaled)
        
        # Calculate cumulative explained variance
        cumsum_variance = np.cumsum(pca.explained_variance_ratio_)
        
        # Find number of components for 90% variance
        n_components_90 = np.argmax(cumsum_variance >= 0.90) + 1
        n_components_95 = np.argmax(cumsum_variance >= 0.95) + 1
        
        # Get component loadings
        loadings = pd.DataFrame(
            pca.components_.T,
            columns=[f"PC{i+1}" for i in range(n_components)],
            index=feature_names
        )
        
        # Top features per component
        top_features_per_pc = {}
        for i in range(min(3, n_components)):
            pc_name = f"PC{i+1}"
            abs_loadings = loadings[pc_name].abs().sort_values(ascending=False)
            top_features_per_pc[pc_name] = abs_loadings.head(5).to_dict()
        
        return {
            "n_components": n_components,
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "cumulative_variance": cumsum_variance.tolist(),
            "n_components_90pct": int(n_components_90),
            "n_components_95pct": int(n_components_95),
            "total_variance_explained_by_top3": float(cumsum_variance[min(2, n_components-1)]),
            "top_features_per_component": top_features_per_pc
        }
    
    def _perform_clustering(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Perform K-Means clustering"""
        # Standardize data
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        
        # Try different numbers of clusters (2-6)
        inertias = []
        silhouette_scores = []
        k_range = range(2, min(7, len(data)))
        
        best_k = 3
        best_score = -1
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(data_scaled)
            inertias.append(kmeans.inertia_)
            
            # Simple cluster quality metric (lower is better)
            cluster_counts = pd.Series(labels).value_counts()
            balance_score = cluster_counts.std() / cluster_counts.mean()
            
            if balance_score < best_score or best_score == -1:
                best_score = balance_score
                best_k = k
        
        # Fit final model
        kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        labels = kmeans_final.fit_predict(data_scaled)
        
        # Cluster sizes
        cluster_sizes = pd.Series(labels).value_counts().to_dict()
        
        return {
            "optimal_k": best_k,
            "inertias": inertias,
            "cluster_sizes": cluster_sizes,
            "n_samples": len(data)
        }
    
    def _generate_pca_insights(self, pca_results: Dict) -> list:
        """Generate insights from PCA"""
        insights = []
        
        variance_90 = pca_results["n_components_90pct"]
        total_features = pca_results["n_components"]
        
        reduction_pct = (1 - variance_90 / total_features) * 100
        
        insights.append(
            f"Dimensionality Reduction: {variance_90} components (out of {total_features}) "
            f"explain 90% of variance - potential {reduction_pct:.1f}% reduction"
        )
        
        # Check if first PC dominates
        first_pc_var = pca_results["explained_variance_ratio"][0]
        if first_pc_var > 0.5:
            insights.append(
                f"First principal component explains {first_pc_var*100:.1f}% of variance - "
                f"strong dominant pattern in data"
            )
        
        return insights
    
    def _generate_clustering_insights(self, cluster_results: Dict) -> list:
        """Generate insights from clustering"""
        insights = []
        
        optimal_k = cluster_results["optimal_k"]
        cluster_sizes = cluster_results["cluster_sizes"]
        
        insights.append(
            f"Clustering: {optimal_k} natural clusters identified in the data"
        )
        
        # Check for imbalance
        sizes = list(cluster_sizes.values())
        if max(sizes) > 3 * min(sizes):
            insights.append(
                f"Cluster imbalance detected - largest cluster is {max(sizes)} samples, "
                f"smallest is {min(sizes)} samples"
            )
        
        return insights
