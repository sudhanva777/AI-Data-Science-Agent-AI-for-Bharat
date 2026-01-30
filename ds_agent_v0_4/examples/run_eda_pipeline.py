"""
Example: Running the v0.4 EDA Agent Pipeline

This script demonstrates how to use the EDA Agent to perform
comprehensive exploratory data analysis.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add modules to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules.v0_4_eda_agent.core.eda_controller import EDAControllerAgent
from modules.v0_4_eda_agent.config.eda_config import EDAConfig, AnalysisContext


def create_sample_dataset():
    """Create a sample dataset for demonstration"""
    np.random.seed(42)
    n_samples = 1000
    
    # Create synthetic customer churn dataset
    data = {
        'customer_id': range(1000, 1000 + n_samples),
        'age': np.random.randint(18, 80, n_samples),
        'income': np.random.lognormal(10.5, 0.5, n_samples),
        'account_tenure_months': np.random.randint(1, 120, n_samples),
        'num_products': np.random.choice([1, 2, 3, 4], n_samples, p=[0.5, 0.3, 0.15, 0.05]),
        'is_active_member': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
        'credit_score': np.random.randint(300, 850, n_samples),
        'balance': np.random.uniform(0, 250000, n_samples),
        'estimated_salary': np.random.uniform(20000, 200000, n_samples),
        'geography': np.random.choice(['USA', 'UK', 'Germany', 'France'], n_samples, 
                                     p=[0.4, 0.3, 0.2, 0.1]),
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'has_credit_card': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable (churn) with some logical dependencies
    churn_prob = 0.2  # base probability
    
    # Increase churn for certain conditions
    churn_scores = np.random.random(n_samples)
    churn_scores += (df['is_active_member'] == 0) * 0.3
    churn_scores += (df['num_products'] == 1) * 0.2
    churn_scores += (df['age'] > 60) * 0.15
    churn_scores += (df['account_tenure_months'] < 12) * 0.25
    churn_scores -= (df['balance'] > 100000) * 0.2
    
    df['churned'] = (churn_scores > churn_scores.median()).astype(int)
    
    # Add some missing values
    missing_mask = np.random.random(n_samples) < 0.05
    df.loc[missing_mask, 'income'] = np.nan
    
    missing_mask = np.random.random(n_samples) < 0.03
    df.loc[missing_mask, 'credit_score'] = np.nan
    
    # Add a timestamp column
    start_date = pd.Timestamp('2023-01-01')
    df['signup_date'] = [start_date + pd.Timedelta(days=int(x)) 
                         for x in np.random.randint(0, 365, n_samples)]
    
    return df


def run_eda_pipeline():
    """Run the complete EDA pipeline"""
    
    print("="*80)
    print("AI Data Science Employee - v0.4 EDA Agent Demo")
    print("="*80)
    print()
    
    # Step 1: Create or load dataset
    print("[1] Loading dataset...")
    df = create_sample_dataset()
    print(f"   Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
    print()
    
    # Step 2: Define business context
    print("[2] Defining business context...")
    context = AnalysisContext(
        domain="banking",
        project_goal="predict customer churn and identify key drivers",
        target_variable="churned",
        kpis=["churned", "account_tenure_months", "balance"],
        feature_priorities=["is_active_member", "num_products", "age", "account_tenure_months"],
        time_column="signup_date",
        business_rules={
            "min_account_tenure": 1,
            "max_products": 4
        },
        expected_relationships={
            "churned": ["is_active_member", "num_products", "account_tenure_months"],
            "balance": ["income", "estimated_salary"]
        },
        stakeholder_questions=[
            "What are the main drivers of customer churn?",
            "Are there distinct customer segments?",
            "How does tenure affect churn rate?",
            "Is there a relationship between number of products and retention?"
        ]
    )
    print("   Context defined:")
    print(f"   - Domain: {context.domain}")
    print(f"   - Goal: {context.project_goal}")
    print(f"   - Target: {context.target_variable}")
    print()
    
    # Step 3: Configure EDA settings
    print("[3] Configuring EDA settings...")
    config = EDAConfig(
        analysis_depth="comprehensive",
        correlation_threshold=0.5,
        enable_univariate=True,
        enable_bivariate=True,
        enable_multivariate=True,
        enable_time_series=True,
        enable_clustering=True,
        enable_pca=True,
        generate_hypotheses=True,  # Will use LLM if Ollama is available
        generate_narratives=True,
        save_plots=False,  # Set to True to save visualizations
        output_dir="./eda_outputs"
    )
    print("   Configuration set")
    print()
    
    # Step 4: Simulate previous module outputs (v0.1, v0.2, v0.3)
    print("[4] Simulating integration with v0.1-v0.3 modules...")
    
    # Mock v0.1 Data Profiler output
    v01_profile = {
        "dataset_name": "customer_churn",
        "n_rows": len(df),
        "n_columns": len(df.columns),
        "schema": df.dtypes.to_dict()
    }
    
    # Mock v0.2 Quality Gatekeeper output
    v02_quality = {
        "quality_score": 0.92,
        "quality_flags": [
            "5% missing values in income",
            "3% missing values in credit_score"
        ],
        "validation_passed": True
    }
    
    # Mock v0.3 Auto Cleaner output
    v03_cleaned_meta = {
        "transformations_applied": [
            "Imputed missing income values with median",
            "Imputed missing credit_score values with median"
        ],
        "rows_removed": 0,
        "columns_removed": 0
    }
    
    # Apply simulated cleaning
    df['income'].fillna(df['income'].median(), inplace=True)
    df['credit_score'].fillna(df['credit_score'].median(), inplace=True)
    
    print("   Integration data prepared")
    print()
    
    # Step 5: Initialize and run EDA Controller
    print("[5] Initializing EDA Controller Agent...")
    eda_controller = EDAControllerAgent(config=config)
    print("   Controller initialized")
    print()
    
    print("[6] Executing EDA Pipeline...")
    print("-" * 80)
    
    try:
        # Run the pipeline
        report = eda_controller.execute(
            data=df,
            context=context,
            v01_profile=v01_profile,
            v02_quality=v02_quality,
            v03_cleaned_meta=v03_cleaned_meta
        )
        
        print("-" * 80)
        print()
        
        # Step 6: Display results summary
        print("[7] EDA Results Summary")
        print("="*80)
        
        print("\n📊 ANALYSIS OVERVIEW:")
        print(f"   Execution time: {report['metadata']['execution_time_seconds']:.2f} seconds")
        
        if 'profile_summary' in report:
            print(f"\n📋 DATASET SUMMARY:")
            summary = report['profile_summary']
            print(f"   Shape: {summary['dataset_shape']['rows']} rows × "
                  f"{summary['dataset_shape']['columns']} columns")
            print(f"   Memory: {summary['dataset_shape']['memory_mb']:.2f} MB")
        
        print(f"\n🎯 TARGET ANALYSIS:")
        target_info = report['context']['target_info']
        print(f"   Target: {target_info['target_column']}")
        print(f"   Type: {target_info['target_type']}")
        if target_info.get('class_balance'):
            print(f"   Class balance: {target_info['class_balance']}")
        
        print(f"\n🔍 ANALYSES PERFORMED:")
        analyses = report['analyses']
        for analysis_type, result in analyses.items():
            if result and analysis_type != 'specialized':
                n_insights = len(result.insights) if hasattr(result, 'insights') else 0
                print(f"   ✓ {analysis_type.capitalize()}: {n_insights} insights")
        
        # Display top insights
        if report['insights']:
            print(f"\n💡 TOP INSIGHTS ({len(report['insights'])} total):")
            for i, insight in enumerate(report['insights'][:5], 1):
                priority = insight.get('priority_tier', 'medium')
                narrative = insight.get('narrative', 'No narrative')
                feature = insight.get('feature', 'General')
                print(f"\n   {i}. [{priority.upper()}] {feature}")
                print(f"      {narrative[:150]}...")
        
        # Display hypotheses
        if report['hypotheses']:
            print(f"\n🔬 GENERATED HYPOTHESES ({len(report['hypotheses'])} total):")
            for i, hypothesis in enumerate(report['hypotheses'][:5], 1):
                print(f"   {i}. {hypothesis}")
        
        # Display warnings
        if report['warnings']:
            print(f"\n⚠️  WARNINGS ({len(report['warnings'])} total):")
            for warning in report['warnings'][:5]:
                print(f"   • {warning}")
        
        print("\n" + "="*80)
        print(f"✅ EDA Report saved to: {config.output_dir}/")
        print("="*80)
        
        return report
        
    except Exception as e:
        print(f"\n❌ Pipeline failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    print("\n" + "🤖 "*20)
    print("Starting AI Data Science Employee - EDA Agent")
    print("🤖 "*20 + "\n")
    
    report = run_eda_pipeline()
    
    if report:
        print("\n✨ EDA Pipeline completed successfully!")
        print("\n💡 Next Steps:")
        print("   1. Review the generated report in ./eda_outputs/")
        print("   2. Examine top insights and hypotheses")
        print("   3. Use findings to guide feature engineering (v0.5)")
        print("   4. Prepare for automated modeling (v0.6)")
    else:
        print("\n❌ EDA Pipeline failed. Check errors above.")
    
    print("\n" + "🤖 "*20)
