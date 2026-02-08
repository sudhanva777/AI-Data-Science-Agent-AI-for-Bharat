"""
AI Data Science Employee - Visualization Generator

Generates essential plots for project presentation and portfolio.
Run after completing the main pipeline.

Usage (metadata-driven - recommended):
    python generate_plots.py --run outputs/run_YYYYMMDD_HHMMSS

Usage (manual mode):
    python generate_plots.py --data datasets/your_data.csv --target target_column
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set clean style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def load_run_metadata(run_dir: str) -> dict:
    """
    Load run context from metadata file.
    This is the single source of truth for the run.
    """
    metadata_path = Path(run_dir) / "run_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"run_metadata.json not found in {run_dir}. "
            "Use --data and --target for manual mode, or run the pipeline first."
        )
    
    with open(metadata_path, 'r') as f:
        return json.load(f)


def ensure_output_dir(output_dir: str) -> str:
    """Create output directory if it doesn't exist."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return output_dir


def plot_target_distribution(df: pd.DataFrame, target_col: str, output_dir: str) -> str:
    """
    Plot 1: Target Variable Distribution
    Essential for any classification/regression project.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if df[target_col].nunique() <= 10:
        # Classification: bar chart
        counts = df[target_col].value_counts()
        counts.plot(kind='bar', ax=ax, color=sns.color_palette("husl", len(counts)), edgecolor='black')
        ax.set_title(f'Target Distribution: {target_col}', fontsize=14, fontweight='bold')
        ax.set_xlabel(target_col, fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        
        # Add percentage labels
        total = len(df)
        for i, (idx, val) in enumerate(counts.items()):
            ax.text(i, val + total*0.01, f'{val/total*100:.1f}%', ha='center', fontsize=10)
    else:
        # Regression: histogram
        ax.hist(df[target_col].dropna(), bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        ax.axvline(df[target_col].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df[target_col].mean():.2f}')
        ax.axvline(df[target_col].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df[target_col].median():.2f}')
        ax.set_title(f'Target Distribution: {target_col}', fontsize=14, fontweight='bold')
        ax.set_xlabel(target_col, fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.legend()
    
    plt.tight_layout()
    save_path = f"{output_dir}/01_target_distribution.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {save_path}")
    return save_path


def plot_feature_correlations(df: pd.DataFrame, target_col: str, output_dir: str, top_n: int = 10) -> str:
    """
    Plot 2: Top Feature Correlations with Target
    Shows which features are most predictive.
    """
    # Select numeric columns only
    numeric_df = df.select_dtypes(include=[np.number])
    
    if target_col not in numeric_df.columns:
        print(f"⚠️ Target '{target_col}' is not numeric, skipping correlation plot")
        return None
    
    # Calculate correlations with target
    correlations = numeric_df.corr()[target_col].drop(target_col).abs().sort_values(ascending=True)
    top_features = correlations.tail(top_n)
    
    if len(top_features) == 0:
        print("⚠️ No numeric features for correlation plot")
        return None
    
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ['#e74c3c' if x > 0.5 else '#3498db' if x > 0.3 else '#95a5a6' for x in top_features.values]
    
    top_features.plot(kind='barh', ax=ax, color=colors, edgecolor='black')
    ax.set_title(f'Top {top_n} Feature Correlations with Target', fontsize=14, fontweight='bold')
    ax.set_xlabel('Absolute Correlation', fontsize=12)
    ax.axvline(0.5, color='red', linestyle='--', alpha=0.7, label='Strong (>0.5)')
    ax.axvline(0.3, color='orange', linestyle='--', alpha=0.7, label='Moderate (>0.3)')
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    save_path = f"{output_dir}/02_feature_correlations.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {save_path}")
    return save_path


def plot_model_performance(metrics: dict, model_name: str, run_id: str, output_dir: str) -> str:
    """
    Plot 3: Model Performance Summary
    Displays key metrics from the trained model.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Model info card
    ax1 = axes[0]
    ax1.axis('off')
    
    info_text = f"""
    ╔════════════════════════════════════╗
    ║     MODEL EVALUATION REPORT        ║
    ╠════════════════════════════════════╣
    ║  Run ID:     {run_id[:20] if len(run_id) > 20 else run_id}
    ║  Model:      {model_name}
    ╚════════════════════════════════════╝
    """
    ax1.text(0.5, 0.5, info_text, transform=ax1.transAxes, fontsize=12,
             fontfamily='monospace', verticalalignment='center', horizontalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    ax1.set_title('Model Information', fontsize=14, fontweight='bold')
    
    # Right: Metrics bar
    ax2 = axes[1]
    if metrics:
        metric_names = list(metrics.keys())
        metric_values = [min(v, 1.0) if isinstance(v, (int, float)) else 0 for v in metrics.values()]
        
        bars = ax2.bar(metric_names, metric_values, color='steelblue', edgecolor='black')
        ax2.set_ylim(0, 1.1)
        ax2.set_title('Model Metrics', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Score', fontsize=12)
        
        # Add value labels
        for bar, val in zip(bars, metric_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                    f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    save_path = f"{output_dir}/03_model_performance.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {save_path}")
    return save_path


def plot_feature_engineering_summary(preprocessing: dict, output_dir: str) -> str:
    """
    Plot 4: Feature Engineering Summary
    Shows what features were created by the pipeline.
    """
    categories = {
        'Created': preprocessing.get('features_created', 0),
        'Selected': preprocessing.get('features_selected', 0)
    }
    
    # Filter out zero counts
    categories = {k: v for k, v in categories.items() if v > 0}
    
    if not categories:
        print("⚠️ No feature engineering data to plot")
        return None
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = sns.color_palette("Set2", len(categories))
    bars = ax.bar(categories.keys(), categories.values(), color=colors, edgecolor='black')
    
    ax.set_title('Feature Engineering Summary', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Features', fontsize=12)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.5,
                f'{int(height)}', ha='center', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    save_path = f"{output_dir}/04_feature_engineering.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {save_path}")
    return save_path


def run_metadata_driven(run_dir: str):
    """
    Run visualization in metadata-driven mode.
    All context is loaded from run_metadata.json.
    """
    print(f"\n📂 Loading run context from: {run_dir}")
    
    # Load metadata - single source of truth
    meta = load_run_metadata(run_dir)
    
    run_id = meta.get('run_id', 'unknown')
    data_path = meta['data']['source_path']
    target_col = meta['data']['target_column']
    model_name = meta['model']['name']
    metrics = meta.get('metrics', {})
    preprocessing = meta.get('preprocessing', {})
    
    print(f"   Run ID:     {run_id}")
    print(f"   Dataset:    {data_path}")
    print(f"   Target:     {target_col}")
    print(f"   Model:      {model_name}")
    
    # Create plots directory inside run directory
    output_dir = ensure_output_dir(f"{run_dir}/plots")
    
    # Load data
    if not Path(data_path).exists():
        print(f"⚠️ Original data not found: {data_path}")
        print("   Generating plots without target distribution...")
        df = None
    else:
        df = pd.read_csv(data_path)
        print(f"   Loaded:     {df.shape[0]} rows × {df.shape[1]} columns")
    
    # Generate plots
    print("\n🎨 Generating plots...\n")
    plots_created = []
    
    # Plot 1: Target distribution (if data available)
    if df is not None and target_col in df.columns:
        p1 = plot_target_distribution(df, target_col, output_dir)
        if p1: plots_created.append(p1)
    
    # Plot 2: Feature correlations (if data available)
    if df is not None:
        p2 = plot_feature_correlations(df, target_col, output_dir)
        if p2: plots_created.append(p2)
    
    # Plot 3: Model performance (from metadata)
    p3 = plot_model_performance(metrics, model_name, run_id, output_dir)
    if p3: plots_created.append(p3)
    
    # Plot 4: Feature engineering summary (from metadata)
    p4 = plot_feature_engineering_summary(preprocessing, output_dir)
    if p4: plots_created.append(p4)
    
    # Update metadata with plot paths
    meta['artifacts']['plots'] = [str(Path(p).name) for p in plots_created]
    with open(f"{run_dir}/run_metadata.json", 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"\n✓ Updated run_metadata.json with plot paths")
    
    return plots_created


def run_manual_mode(data_path: str, target_col: str, output_dir: str):
    """
    Run visualization in manual mode (backward compatible).
    """
    output_dir = ensure_output_dir(output_dir)
    
    # Load data
    if not Path(data_path).exists():
        print(f"❌ Data file not found: {data_path}")
        return []
    
    df = pd.read_csv(data_path)
    print(f"✓ Loaded data: {df.shape[0]} rows × {df.shape[1]} columns")
    
    if target_col not in df.columns:
        print(f"❌ Target column '{target_col}' not found")
        print(f"   Available columns: {list(df.columns)}")
        return []
    
    # Generate plots
    print("\n🎨 Generating plots...\n")
    plots_created = []
    
    p1 = plot_target_distribution(df, target_col, output_dir)
    if p1: plots_created.append(p1)
    
    p2 = plot_feature_correlations(df, target_col, output_dir)
    if p2: plots_created.append(p2)
    
    # Try to load evaluation report from default location
    report_path = Path("outputs/evaluation_report.json")
    if report_path.exists():
        with open(report_path, 'r') as f:
            report = json.load(f)
        p3 = plot_model_performance(
            report.get('metrics', {}),
            report.get('model_name', 'Unknown'),
            report.get('run_id', 'unknown'),
            output_dir
        )
        if p3: plots_created.append(p3)
    
    return plots_created


def main():
    parser = argparse.ArgumentParser(
        description='Generate visualization plots for AI DS Employee',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Metadata-driven (recommended):
    python generate_plots.py --run outputs/run_20260208_085657

  Manual mode:
    python generate_plots.py --data datasets/data.csv --target target_col
        """
    )
    
    # Metadata-driven mode
    parser.add_argument('--run', '-r', help='Path to run directory (metadata-driven mode)')
    
    # Manual mode (backward compatible)
    parser.add_argument('--data', '-d', help='Path to dataset (manual mode)')
    parser.add_argument('--target', '-t', help='Target column name (manual mode)')
    parser.add_argument('--output', '-o', default='plots', help='Output directory (manual mode only)')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 50)
    print("📊 AI Data Science Employee - Plot Generator")
    print("=" * 50)
    
    # Determine mode
    if args.run:
        # Metadata-driven mode
        plots_created = run_metadata_driven(args.run)
    elif args.data and args.target:
        # Manual mode
        plots_created = run_manual_mode(args.data, args.target, args.output)
    else:
        parser.print_help()
        print("\n❌ Error: Either --run OR (--data AND --target) must be provided")
        return
    
    print("\n" + "=" * 50)
    print(f"✅ Generated {len(plots_created)} plots")
    print("=" * 50)
    
    for p in plots_created:
        print(f"   📈 {p}")
    
    print("\n💡 These plots are ready for presentations and portfolio!\n")


if __name__ == "__main__":
    main()
