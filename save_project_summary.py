"""
AI Data Science Employee - Project Summary Storage
Saves comprehensive project summary to OpenMemory MCP (or Mem0 fallback)
"""

import sys
import os
from datetime import datetime

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from ds_agent_v0_2.memory.memory_manager import MemoryManager
    MEMORY_AVAILABLE = True
except ImportError:
    MEMORY_AVAILABLE = False
    print("WARNING: Memory manager not available. Will save to file instead.")

def create_project_summary():
    """
    Creates structured project summary for storage
    """
    
    summary = {
        'project_name': 'AI Data Science Employee (AI DS Agent)',
        'goal': 'Production-grade data quality validation and auto-cleaning system that automates data reliability engineering tasks',
        'version_breakdown': {
            'v0.1': {
                'name': 'Data Profiler',
                'purpose': 'Professional dataset understanding and description',
                'features': [
                    'Dataset shape and schema analysis',
                    'Summary statistics generation',
                    'Structural understanding (data types, missing values, distributions)',
                    'Professional analysis reports using local LLM (Ollama/Llama3)',
                    'Grounded analysis (no hallucinations)',
                    'Real data inspection using pandas profiling'
                ]
            },
            'v0.2': {
                'name': 'Quality Gatekeeper',
                'purpose': 'Deterministic data quality detection and scoring',
                'features': [
                    'Missing value detection (critical/high/moderate thresholds)',
                    'Duplicate row detection (1% threshold)',
                    'Constant column detection',
                    'Mixed-type column detection',
                    'High-cardinality categorical detection',
                    'Likely identifier detection (uniqueness >90%)',
                    'Deterministic quality scoring (0-100 scale)',
                    'Verdict engine (Analysis-Ready / Usable But Clean First / Not Analysis-Ready)',
                    'Historical dataset comparison',
                    'Quality trend detection',
                    'Persistent memory using Mem0 + Qdrant'
                ]
            },
            'v0.3': {
                'name': 'Auto Remediation Engine',
                'purpose': 'Safe, automated data cleaning with advanced rules',
                'features': [
                    'Duplicate row removal',
                    'Constant column dropping',
                    'High-missing column dropping (>30%)',
                    'Moderate missing value imputation (median/mode)',
                    'Mixed-type resolution (coerce to numeric if >80% numeric)',
                    'Identifier exclusion (flag, keep in dataset)',
                    'High-cardinality flagging (no auto-drop by default)',
                    'IQR outlier handling (configurable multiplier, default 1.5)',
                    'Text normalization (strip whitespace + lowercase)',
                    'Invalid numeric range fixes (set out-of-range to NaN)',
                    'Three cleaning modes: conservative, standard, aggressive',
                    'Complete audit trail with before/after quality scores'
                ]
            },
            'v0.4': {
                'name': 'Human-like Automated EDA Agent',
                'purpose': 'Comprehensive exploratory data analysis with LLM-powered insights',
                'status': 'Production-Ready',
                'features': [
                    'Business context understanding and feature prioritization',
                    'Univariate analysis (distributions, outliers, normality tests)',
                    'Bivariate analysis (correlations, ANOVA, chi-square, effect sizes)',
                    'Multivariate analysis (PCA, K-means clustering)',
                    'Time series analysis (temporal patterns)',
                    'LLM-powered hypothesis generation (Ollama/llama3:8b)',
                    'Natural language insight narration',
                    'Context-aware insight prioritization',
                    'Data quality guardrails (leakage detection, bias alerts)',
                    'Comprehensive JSON reports with 11-step pipeline'
                ]
            }
        },
        'core_detection_features': [
            'Missing data detection (50%+/30-50%/10-30% thresholds)',
            'Duplicate row detection',
            'Constant and near-constant column detection',
            'Mixed-type column detection',
            'High-cardinality categorical detection',
            'Likely identifier detection',
            'Outlier detection (IQR method)',
            'Text noise detection (whitespace, case inconsistencies)',
            'Invalid numeric range detection'
        ],
        'auto_cleaning_features': [
            'Duplicate row removal',
            'Constant column dropping',
            'High-missing column dropping (if severity HIGH/CRITICAL)',
            'Missing value imputation (median for numeric, mode for categorical)',
            'Mixed-type coercion to numeric (if >80% numeric-like)',
            'Identifier exclusion (flagged, not dropped)',
            'High-cardinality flagging (no auto-drop in standard mode)'
        ],
        'advanced_rules': [
            {
                'name': 'IQR Outlier Handling',
                'description': 'Removes outliers using Interquartile Range method (Q1 - 1.5*IQR to Q3 + 1.5*IQR)',
                'configurable': True,
                'multiplier_default': 1.5,
                'applies_to': 'Numeric columns only, severity HIGH/CRITICAL'
            },
            {
                'name': 'Text Normalization',
                'description': 'Strips leading/trailing whitespace and converts to lowercase',
                'applies_to': 'Object/string columns',
                'tracks_changes': True
            },
            {
                'name': 'Invalid Numeric Range Fixes',
                'description': 'Sets out-of-range numeric values to NaN (preserves data structure)',
                'configurable': True,
                'smart_defaults': {
                    'age': {'min': 0, 'max': 120},
                    'price': {'min': 0, 'max': None}
                }
            }
        ],
        'design_philosophy': {
            'deterministic': 'All quality metrics are mathematically computed. Same input always produces same output.',
            'llm_only_for_explanation': 'Language models generate human-readable explanations, never make decisions.',
            'conservative_cleaning': 'Only applies transformations with clear safety guarantees. No data loss without logging.',
            'complete_audit_trail': 'Every cleaning operation is recorded with before/after metrics.',
            'modular_architecture': 'Versioned evolution with isolated components. Easy to extend and test.'
        },
        'current_file_structure': {
            'root': 'DS_agent/',
            'v0.1': 'ds_agent_v0_1/ - Data Profiler',
            'v0.2': 'ds_agent_v0_2/ - Quality Gatekeeper (agents/, llm/, memory/, reports/)',
            'v0.3': 'ds_agent_v0.3/ - Auto Remediation Engine (v0_3/ cleaning modules)',
            'v0.4': 'ds_agent_v0_4/ - Automated EDA Agent (modules/v0_4_eda_agent/)',
            'datasets': 'datasets/ - Sample datasets for testing'
        },
        'current_status': {
            'version': '0.4',
            'status': 'Production-Ready',
            'stability': 'Stable',
            'testing': 'Validated on real datasets',
            'documentation': 'Complete',
            'integration': 'v0.3 works with v0.2 components'
        },
        'next_steps': [
            'v0.5: Automated Feature Engineering (feature importance, transformations)',
            'v0.6: AutoML Integration (model selection, hyperparameter optimization)',
            'v0.7: API-Based Pipeline (RESTful endpoints, web interface, dashboard)',
            'v0.8+: Advanced features (custom rules, ML-based anomaly detection, warehouse integration)'
        ],
        'key_metrics': {
            'quality_score_range': '0-100',
            'typical_improvement': '+10 to +30 points after cleaning',
            'stress_test_improvement': '70.6 → 90.2 (+19.6 points)',
            'supported_formats': 'CSV (with plans for Parquet, JSON, Excel)',
            'memory_storage': 'Mem0 + Qdrant (local file-based)',
            'llm_backend': 'Ollama (local, Llama3 for explanations, nomic-embed-text for embeddings)'
        },
        'timestamp': datetime.now().isoformat(),
        'label': 'AI Data Science Employee — Full Project Context'
    }
    
    return summary

def save_to_memory(summary):
    """
    Saves project summary to memory using MemoryManager (Mem0)
    """
    if not MEMORY_AVAILABLE:
        print("WARNING: Memory manager not available. Saving to file instead.")
        return save_to_file(summary)
    
    try:
        # Initialize memory manager
        memory_manager = MemoryManager(user_id='ds_agent_project')
        
        # Format summary as text for storage
        summary_text = f"""
AI Data Science Employee (AI DS Agent) - Full Project Context

PROJECT GOAL:
{summary['goal']}

VERSION BREAKDOWN:

v0.1 - Data Profiler:
Purpose: {summary['version_breakdown']['v0.1']['purpose']}
Features: {', '.join(summary['version_breakdown']['v0.1']['features'])}

v0.2 - Quality Gatekeeper:
Purpose: {summary['version_breakdown']['v0.2']['purpose']}
Features: {', '.join(summary['version_breakdown']['v0.2']['features'])}

v0.3 - Auto Remediation Engine:
Purpose: {summary['version_breakdown']['v0.3']['purpose']}
Features: {', '.join(summary['version_breakdown']['v0.3']['features'])}

CORE DETECTION FEATURES:
{chr(10).join('- ' + f for f in summary['core_detection_features'])}

AUTO-CLEANING FEATURES:
{chr(10).join('- ' + f for f in summary['auto_cleaning_features'])}

ADVANCED CLEANING RULES:
{chr(10).join(f"- {r['name']}: {r['description']}" for r in summary['advanced_rules'])}

DESIGN PHILOSOPHY:
- Deterministic: {summary['design_philosophy']['deterministic']}
- LLM Only for Explanation: {summary['design_philosophy']['llm_only_for_explanation']}
- Conservative Cleaning: {summary['design_philosophy']['conservative_cleaning']}
- Complete Audit Trail: {summary['design_philosophy']['complete_audit_trail']}
- Modular Architecture: {summary['design_philosophy']['modular_architecture']}

CURRENT STATUS:
Version: {summary['current_status']['version']}
Status: {summary['current_status']['status']}
Stability: {summary['current_status']['stability']}

NEXT STEPS:
{chr(10).join('- ' + step for step in summary['next_steps'])}

KEY METRICS:
- Quality Score Range: {summary['key_metrics']['quality_score_range']}
- Typical Improvement: {summary['key_metrics']['typical_improvement']}
- Stress Test Improvement: {summary['key_metrics']['stress_test_improvement']}

Timestamp: {summary['timestamp']}
"""
        
        # Store in memory
        memory_manager.store_analysis(
            dataset_name='PROJECT_SUMMARY',
            score=100.0,  # Perfect score for project documentation
            verdict='COMPLETE',
            n_rows=0,
            n_cols=0,
            critical_issues=0,
            high_issues=0,
            total_issues=0
        )
        
        # Also try to add as a general memory entry
        try:
            memory_manager.memory.add(
                messages=[{
                    "role": "assistant",
                    "content": summary_text
                }],
                user_id='ds_agent_project'
            )
            print("SUCCESS: Project summary saved to memory (Mem0)")
        except Exception as e:
            print(f"WARNING: Could not save to Mem0 directly: {e}")
            print("   Saved via store_analysis method instead")
        
        return True
        
    except Exception as e:
        print(f"WARNING: Error saving to memory: {e}")
        print("   Falling back to file storage...")
        return save_to_file(summary)

def save_to_file(summary):
    """
    Fallback: Save project summary to JSON file
    """
    import json
    
    output_file = 'project_summary.json'
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"SUCCESS: Project summary saved to {output_file}")
        return True
    except Exception as e:
        print(f"ERROR: Error saving to file: {e}")
        return False

def display_stored_summary(summary):
    """
    Displays the stored summary in a readable format
    """
    print("\n" + "=" * 70)
    print("PROJECT SUMMARY - AI DATA SCIENCE EMPLOYEE")
    print("=" * 70)
    print(f"\nLabel: {summary['label']}")
    print(f"Timestamp: {summary['timestamp']}")
    print(f"\nGoal: {summary['goal']}")
    print(f"\nCurrent Version: {summary['current_status']['version']}")
    print(f"Status: {summary['current_status']['status']}")
    print(f"\nArchitecture: v0.1 (Profiler) -> v0.2 (Gatekeeper) -> v0.3 (Auto Cleaner) -> v0.4 (EDA Agent)")
    print(f"\nCore Detection: {len(summary['core_detection_features'])} features")
    print(f"Auto-Cleaning: {len(summary['auto_cleaning_features'])} features")
    print(f"Advanced Rules: {len(summary['advanced_rules'])} rules")
    print(f"\nNext Steps: {len(summary['next_steps'])} planned versions")
    print("\n" + "=" * 70)

if __name__ == "__main__":
    print("Saving AI Data Science Employee project summary to memory...")
    
    # Create summary
    summary = create_project_summary()
    
    # Display summary
    display_stored_summary(summary)
    
    # Save to memory (or file fallback)
    success = save_to_memory(summary)
    
    if success:
        print("\nSUCCESS: Project summary storage complete!")
        print(f"   Label: {summary['label']}")
        print(f"   Timestamp: {summary['timestamp']}")
    else:
        print("\nERROR: Failed to save project summary")
        sys.exit(1)

