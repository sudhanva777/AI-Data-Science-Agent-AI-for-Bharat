"""
AI Data Science Employee - Unified Pipeline Runner
Fully automated pipeline: v0.1 → v0.2 → v0.3 → v0.4
Processes all CSV files in datasets/ folder automatically
"""

import os
import sys
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime
import traceback

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Add v0.3 folder to path (folder name contains dot, can't be imported as module)
V03_PATH = PROJECT_ROOT / "ds_agent_v0.3"
if str(V03_PATH) not in sys.path:
    sys.path.insert(0, str(V03_PATH))

# Import from each version
from ds_agent_v0_2.agents.quality_agent import QualityAnalyzer, get_verdict
from v0_3.auto_cleaner import AutoCleaner
from ds_agent_v0_4.modules.v0_4_eda_agent.core.eda_controller import EDAControllerAgent
from ds_agent_v0_4.modules.v0_4_eda_agent.config.eda_config import EDAConfig, AnalysisContext


class UnifiedPipeline:
    """
    Fully automated pipeline orchestrator
    Pipeline: v0.1 (Profile) → v0.2 (Quality) → v0.3 (Clean) → v0.4 (EDA)
    """
    
    def __init__(self):
        self.project_root = PROJECT_ROOT
        self.datasets_dir = PROJECT_ROOT / "datasets"
        self.output_dir = PROJECT_ROOT / "pipeline_outputs"
        self.output_dir.mkdir(exist_ok=True)
        
    def discover_raw_csv_files(self) -> List[Path]:
        """
        Discover raw CSV files in datasets/ folder
        Excludes *_cleaned.csv files
        
        Returns:
            List of raw CSV file paths
        """
        if not self.datasets_dir.exists():
            print(f"⚠️  datasets/ folder not found at: {self.datasets_dir}")
            return []
        
        all_csv_files = list(self.datasets_dir.glob("*.csv"))
        
        # Filter out cleaned files
        raw_csv_files = [
            f for f in all_csv_files 
            if not f.stem.endswith("_cleaned")
        ]
        
        return sorted(raw_csv_files)
    
    def process_single_file(
        self,
        csv_path: Path,
        cleaning_mode: str = 'standard',
        eda_depth: str = 'comprehensive'
    ) -> Dict:
        """
        Process a single CSV file through the complete pipeline
        
        Args:
            csv_path: Path to raw CSV file
            cleaning_mode: 'conservative', 'standard', or 'aggressive'
            eda_depth: 'quick', 'standard', or 'comprehensive'
            
        Returns:
            Pipeline results dictionary
        """
        
        print("\n" + "=" * 80)
        print("AI DATA SCIENCE EMPLOYEE - UNIFIED PIPELINE")
        print("=" * 80)
        print(f"\n📊 Dataset: {csv_path.name}")
        print(f"🔄 Pipeline: v0.1 (Profile) → v0.2 (Quality) → v0.3 (Clean) → v0.4 (EDA)")
        print("=" * 80)
        
        results = {
            'filename': csv_path.name,
            'csv_path': str(csv_path),
            'timestamp': datetime.now().isoformat(),
            'pipeline_stages': {},
            'success': False
        }
        
        try:
            # ==================== STAGE 1: Load Data ====================
            print("\n📁 STAGE 1: LOADING DATA")
            print("-" * 80)
            
            df_original = pd.read_csv(csv_path, low_memory=False)
            print(f"✓ Loaded: {df_original.shape[0]:,} rows × {df_original.shape[1]} columns")
            
            results['original_shape'] = df_original.shape
            
            # ==================== STAGE 2: Quality Analysis (v0.2) ====================
            print("\n🔍 STAGE 2: QUALITY ANALYSIS (v0.2)")
            print("-" * 80)
            
            analyzer = QualityAnalyzer(df_original)
            score_before, issues = analyzer.run()
            verdict_before = get_verdict(score_before, issues)
            
            print(f"\n⚖️  Quality Score: {score_before}/100")
            print(f"   Verdict: {verdict_before}")
            print(f"   Issues Detected: {len(issues)}")
            
            results['pipeline_stages']['v0.2_quality'] = {
                'score': score_before,
                'verdict': verdict_before,
                'issues_count': len(issues)
            }
            
            # ==================== STAGE 3: Auto Cleaning (v0.3) ====================
            print("\n🧹 STAGE 3: AUTO CLEANING (v0.3)")
            print("-" * 80)
            
            cleaned_csv_path = None
            
            if issues:
                cleaner = AutoCleaner(df_original, issues, score_before)
                
                if cleaning_mode == 'conservative':
                    cleaning_report = cleaner.clean_conservative()
                elif cleaning_mode == 'aggressive':
                    cleaning_report = cleaner.clean_aggressive()
                else:
                    cleaning_report = cleaner.clean()
                
                df_cleaned = cleaning_report['cleaned_df']
                score_after = cleaning_report['after_score']
                
                # Save cleaned CSV
                cleaned_filename = csv_path.stem + "_cleaned.csv"
                cleaned_csv_path = self.datasets_dir / cleaned_filename
                df_cleaned.to_csv(cleaned_csv_path, index=False)
                
                print(f"\n✓ Cleaning Complete:")
                print(f"   Before: {cleaning_report['original_shape']}")
                print(f"   After:  {cleaning_report['cleaned_shape']}")
                print(f"   Quality: {score_before:.1f} → {score_after:.1f} (+{cleaning_report['quality_improvement']:.1f})")
                print(f"   💾 Saved: {cleaned_filename}")
                
                results['pipeline_stages']['v0.3_cleaning'] = {
                    'mode': cleaning_mode,
                    'before_score': score_before,
                    'after_score': score_after,
                    'improvement': cleaning_report['quality_improvement'],
                    'actions_count': len(cleaning_report['actions_log']),
                    'cleaned_shape': cleaning_report['cleaned_shape'],
                    'cleaned_file': cleaned_filename
                }
            else:
                print("\n✓ No issues detected - data is already clean")
                df_cleaned = df_original.copy()
                score_after = score_before
                
                # Still save as cleaned for consistency
                cleaned_filename = csv_path.stem + "_cleaned.csv"
                cleaned_csv_path = self.datasets_dir / cleaned_filename
                df_cleaned.to_csv(cleaned_csv_path, index=False)
                print(f"   💾 Saved: {cleaned_filename}")
                
                results['pipeline_stages']['v0.3_cleaning'] = {
                    'mode': 'skipped',
                    'reason': 'no_issues_detected',
                    'cleaned_file': cleaned_filename
                }
            
            # ==================== STAGE 4: EDA (v0.4) ====================
            print("\n📊 STAGE 4: EXPLORATORY DATA ANALYSIS (v0.4)")
            print("-" * 80)
            print(f"   Analyzing cleaned data: {cleaned_csv_path.name}")
            
            # Create analysis context
            context = AnalysisContext(
                domain="general",
                project_goal=f"Automated EDA for {csv_path.stem}",
                target_variable=None,
                kpis=[]
            )
            
            # Configure EDA
            eda_config = EDAConfig(
                analysis_depth=eda_depth,
                generate_hypotheses=True,
                generate_narratives=True,
                enable_clustering=True,
                output_dir=str(self.output_dir / "eda_outputs")
            )
            
            # Run EDA on cleaned data
            eda_controller = EDAControllerAgent(config=eda_config)
            eda_report = eda_controller.execute(
                data=df_cleaned,
                context=context,
                v02_quality={'score': score_after, 'verdict': get_verdict(score_after, [])},
                v03_cleaned_meta={'improvement': score_after - score_before if issues else 0}
            )
            
            print(f"\n✓ EDA Complete:")
            print(f"   Hypotheses: {len(eda_report.get('hypotheses', []))}")
            print(f"   Insights: {len(eda_report.get('insights', []))}")
            print(f"   Warnings: {len(eda_report.get('warnings', []))}")
            
            results['pipeline_stages']['v0.4_eda'] = {
                'hypotheses_count': len(eda_report.get('hypotheses', [])),
                'insights_count': len(eda_report.get('insights', [])),
                'warnings_count': len(eda_report.get('warnings', [])),
                'execution_time': eda_report.get('metadata', {}).get('execution_time_seconds', 0)
            }
            
            # ==================== FINAL SUMMARY ====================
            print("\n" + "=" * 80)
            print("✅ PIPELINE COMPLETE")
            print("=" * 80)
            
            print(f"\n📈 Quality Journey:")
            print(f"   Original Score: {score_before}/100")
            if issues:
                print(f"   After Cleaning: {score_after}/100 (+{score_after - score_before:.1f})")
            print(f"   Final Verdict: {get_verdict(score_after, [])}")
            
            print(f"\n🎯 EDA Results:")
            print(f"   {len(eda_report.get('hypotheses', []))} testable hypotheses")
            print(f"   {len(eda_report.get('insights', []))} actionable insights")
            
            results['success'] = True
            results['final_score'] = score_after
            results['final_verdict'] = get_verdict(score_after, [])
            
            # Save summary
            self._save_pipeline_summary(results, csv_path.stem)
            
            return results
            
        except Exception as e:
            print(f"\n❌ Pipeline failed for {csv_path.name}: {e}")
            traceback.print_exc()
            results['success'] = False
            results['error'] = str(e)
            return results
    
    def run_automated_pipeline(
        self,
        cleaning_mode: str = 'standard',
        eda_depth: str = 'comprehensive'
    ) -> Dict:
        """
        Fully automated pipeline execution
        Discovers and processes all raw CSV files in datasets/
        
        Args:
            cleaning_mode: 'conservative', 'standard', or 'aggressive'
            eda_depth: 'quick', 'standard', or 'comprehensive'
            
        Returns:
            Summary of all processed files
        """
        
        print("\n" + "🚀" * 40)
        print("AI DATA SCIENCE EMPLOYEE - AUTOMATED PIPELINE")
        print("🚀" * 40)
        print(f"\n📂 Scanning: {self.datasets_dir}")
        
        # Discover raw CSV files
        raw_csv_files = self.discover_raw_csv_files()
        
        if not raw_csv_files:
            print("\n⚠️  No raw CSV files found in datasets/ folder")
            print("   Place your CSV files in datasets/ and run again")
            return {'success': False, 'error': 'No CSV files found'}
        
        print(f"\n✓ Found {len(raw_csv_files)} raw CSV file(s):")
        for csv_file in raw_csv_files:
            print(f"   • {csv_file.name}")
        
        # Process each file
        all_results = {
            'total_files': len(raw_csv_files),
            'successful': 0,
            'failed': 0,
            'file_results': [],
            'timestamp': datetime.now().isoformat()
        }
        
        for i, csv_file in enumerate(raw_csv_files, 1):
            print(f"\n\n{'='*80}")
            print(f"PROCESSING FILE {i}/{len(raw_csv_files)}")
            print(f"{'='*80}")
            
            result = self.process_single_file(
                csv_path=csv_file,
                cleaning_mode=cleaning_mode,
                eda_depth=eda_depth
            )
            
            all_results['file_results'].append(result)
            
            if result['success']:
                all_results['successful'] += 1
            else:
                all_results['failed'] += 1
        
        # Final summary
        print("\n\n" + "🎉" * 40)
        print("AUTOMATED PIPELINE COMPLETE")
        print("🎉" * 40)
        
        print(f"\n📊 Summary:")
        print(f"   Total Files: {all_results['total_files']}")
        print(f"   ✅ Successful: {all_results['successful']}")
        print(f"   ❌ Failed: {all_results['failed']}")
        
        print(f"\n📁 Outputs:")
        print(f"   Cleaned CSVs: {self.datasets_dir}")
        print(f"   EDA Reports: {self.output_dir / 'eda_outputs'}")
        print(f"   Summaries: {self.output_dir}")
        
        # Save overall summary
        self._save_overall_summary(all_results)
        
        return all_results
    
    def _save_pipeline_summary(self, results: Dict, filename_stem: str):
        """Save individual file pipeline summary"""
        import json
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_path = self.output_dir / f"pipeline_{filename_stem}_{timestamp}.json"
        
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"   💾 Summary: {summary_path.name}")
    
    def _save_overall_summary(self, all_results: Dict):
        """Save overall pipeline summary"""
        import json
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_path = self.output_dir / f"pipeline_summary_all_{timestamp}.json"
        
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, default=str)
        
        print(f"\n💾 Overall summary saved: {summary_path.name}")


def main():
    """
    Main entry point for automated pipeline
    No user input required - automatically processes all CSV files in datasets/
    """
    
    print("\n" + "="*80)
    print("AI DATA SCIENCE EMPLOYEE - AUTOMATED PIPELINE v0.4")
    print("="*80)
    print("\nPipeline: v0.1 (Profile) → v0.2 (Quality) → v0.3 (Clean) → v0.4 (EDA)")
    print("\nBehavior:")
    print("  • Scans datasets/ for raw CSV files")
    print("  • Excludes *_cleaned.csv files")
    print("  • Runs v0.2 quality analysis")
    print("  • Saves cleaned files as <name>_cleaned.csv")
    print("  • Runs v0.4 EDA only on cleaned files")
    print("  • Generates comprehensive reports")
    print("="*80)
    
    pipeline = UnifiedPipeline()
    
    # Run fully automated pipeline
    results = pipeline.run_automated_pipeline(
        cleaning_mode='standard',
        eda_depth='comprehensive'
    )
    
    # Exit with appropriate code
    if results.get('successful', 0) > 0:
        print("\n✅ Pipeline execution completed!")
        sys.exit(0)
    else:
        print("\n❌ Pipeline execution failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()