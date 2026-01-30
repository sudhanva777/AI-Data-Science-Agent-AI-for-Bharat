"""
AI Data Science Employee v0.3 - Complete Pipeline Test
Demonstrates full v0.2 → v0.3 integration
"""

import sys
import os

# Add project root to path for cross-version imports
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import pandas as pd

# Import from v0.2 for quality analysis
from ds_agent_v0_2.agents.quality_agent import QualityAnalyzer, get_verdict

# Import from v0_3 (internal modules)
from v0_3.auto_cleaner import AutoCleaner
from v0_3.cleaning_report import CleaningReportBuilder

def run_complete_pipeline(csv_path: str, cleaning_mode: str = 'standard'):
    """
    Run complete v0.2 → v0.3 pipeline
    
    Args:
        csv_path: Path to CSV file
        cleaning_mode: 'conservative', 'standard', or 'aggressive'
    """
    
    print("=" * 70)
    print("AI DATA SCIENCE EMPLOYEE - COMPLETE PIPELINE")
    print("v0.2 Quality Check → v0.3 Auto Cleaning")
    print("=" * 70)
    
    # ==================== STEP 1: Load Data ====================
    
    print(f"\n📁 Loading dataset: {os.path.basename(csv_path)}")
    df_original = pd.read_csv(csv_path, low_memory=False)
    print(f"   Shape: {df_original.shape[0]:,} rows × {df_original.shape[1]} columns")
    
    # ==================== STEP 2: Quality Analysis (v0.2) ====================
    
    print("\n" + "=" * 70)
    print("STEP 1: QUALITY ANALYSIS (v0.2)")
    print("=" * 70)
    
    analyzer = QualityAnalyzer(df_original)
    score_before, issues = analyzer.run()
    verdict_before = get_verdict(score_before, issues)

    issues.append({
    'column': 'age',
    'issue_type': 'OUTLIERS',
    'severity': 'HIGH',
    'metric': 'Outliers detected (test injection)',
    'suggested_action': 'Remove outliers using IQR'})
    
    print(f"\n⚖️  Quality Score: {score_before}/100")
    print(f"   Verdict: {verdict_before}")
    print(f"   Issues Detected: {len(issues)}")
    
    # Show issues by severity
    for severity in ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']:
        sev_issues = [i for i in issues if i['severity'] == severity]
        if sev_issues:
            print(f"\n   {severity} ({len(sev_issues)}):")
            for issue in sev_issues:
                print(f"      • {issue['column']}: {issue['metric']}")
    
    # ==================== STEP 3: Auto Cleaning (v0.3) ====================
    
    print("\n" + "=" * 70)
    print("STEP 2: AUTO CLEANING (v0.3)")
    print("=" * 70)
    
    cleaner = AutoCleaner(df_original, issues, score_before)
    
    # Execute cleaning based on mode
    if cleaning_mode == 'conservative':
        report = cleaner.clean_conservative()
    elif cleaning_mode == 'aggressive':
        report = cleaner.clean_aggressive()
    else:
        report = cleaner.clean()
    
    # ==================== STEP 4: Display Results ====================
    
    CleaningReportBuilder.print_report(report)
    
    # ==================== STEP 5: Verdict Update ====================
    
    print("\n" + "=" * 70)
    print("FINAL VERDICT")
    print("=" * 70)
    
    verdict_after = get_verdict(report['after_score'], [])
    
    print(f"\n   BEFORE: {verdict_before} ({score_before}/100)")
    print(f"   AFTER:  {verdict_after} ({report['after_score']}/100)")
    
    if report['quality_improvement'] > 0:
        print(f"\n   ✓ Quality improved by {report['quality_improvement']} points")
    else:
        print(f"\n   ⚠ Quality changed by {report['quality_improvement']} points")
    
    print("\n" + "=" * 70)
    
    # ==================== STEP 6: Optional Export ====================
    
    export_choice = input("\n💾 Export cleaned dataset? (y/n): ").strip().lower()
    
    if export_choice == 'y':
        base_name = os.path.splitext(csv_path)[0]
        export_path = f"{base_name}_cleaned.csv"
        report['cleaned_df'].to_csv(export_path, index=False)
        print(f"✓ Exported to: {export_path}")
    
    return report


# ==================== USAGE EXAMPLES ====================

if __name__ == "__main__":
    
    # Example 1: Standard cleaning
    print("\n" + "🔹" * 35)
    print("EXAMPLE 1: STANDARD CLEANING MODE")
    print("🔹" * 35)
    
    csv_path = r"..\datasets\synthetic_dirty_data.csv"
    
    if os.path.exists(csv_path):
        report = run_complete_pipeline(csv_path, cleaning_mode='standard')
    else:
        print(f"⚠️  File not found: {csv_path}")
        print("\n💡 Update csv_path to your dataset location")
        print(f"\n📁 Current directory: {os.getcwd()}")