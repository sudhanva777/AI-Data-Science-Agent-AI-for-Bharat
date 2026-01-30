"""
AI Data Science Employee v0.2 - Main Entry Point
Production-grade data quality analysis system

USAGE:
    python main.py <path_to_csv>
    python main.py <path_to_csv> --user-id <custom_id>
    python main.py --batch <csv1> <csv2> <csv3>

PHILOSOPHY:
    - Compute facts, not opinions
    - LLM explains, never decides
    - Memory observes, never controls
"""

import sys
import os
import argparse
from ds_agent_v0_2.agents.master_agent import MasterAgent

def validate_csv_path(path: str) -> str:
    """
    Validate and normalize CSV path
    Supports both absolute and relative paths
    """
    # Convert to absolute path
    abs_path = os.path.abspath(path)
    
    # Check if file exists
    if not os.path.exists(abs_path):
        # Try relative to script directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        relative_path = os.path.join(script_dir, path)
        
        if os.path.exists(relative_path):
            return relative_path
        
        # File not found
        print(f"\n❌ File not found: {path}")
        print(f"\n💡 Searched in:")
        print(f"   1. Absolute: {abs_path}")
        print(f"   2. Relative: {relative_path}")
        print(f"\n📁 Current directory: {os.getcwd()}")
        print(f"📁 Script directory: {script_dir}")
        
        # Show nearby CSV files if any
        nearby_csvs = []
        for root, dirs, files in os.walk(script_dir):
            for file in files:
                if file.endswith('.csv'):
                    nearby_csvs.append(os.path.join(root, file))
        
        if nearby_csvs:
            print(f"\n📄 Found {len(nearby_csvs)} CSV file(s) nearby:")
            for csv in nearby_csvs[:5]:  # Show first 5
                rel_path = os.path.relpath(csv, script_dir)
                print(f"   - {rel_path}")
        
        sys.exit(1)
    
    return abs_path

def main():
    """Main execution entry point"""
    
    parser = argparse.ArgumentParser(
        description='AI Data Science Employee v0.2 - Data Quality Gatekeeper',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py data.csv
  python main.py ../datasets/data.csv
  python main.py "D:\\full\\path\\to\\data.csv"
  python main.py data.csv --user-id project_alpha
  python main.py --batch data1.csv data2.csv data3.csv
        """
    )
    
    parser.add_argument(
        'csv_path',
        nargs='?',
        help='Path to CSV file for analysis (absolute or relative)'
    )
    
    parser.add_argument(
        '--batch',
        nargs='+',
        help='Analyze multiple CSV files'
    )
    
    parser.add_argument(
        '--user-id',
        default='ds_agent_system',
        help='User ID for memory storage (default: ds_agent_system)'
    )
    
    args = parser.parse_args()
    
    # Initialize master agent
    agent = MasterAgent(user_id=args.user_id)
    
    # Batch mode
    if args.batch:
        print(f"\n🔄 Batch mode: Analyzing {len(args.batch)} files\n")
        
        # Validate all paths first
        validated_paths = []
        for path in args.batch:
            validated_paths.append(validate_csv_path(path))
        
        # Run batch analysis
        results = agent.batch_analyze(validated_paths)
        
        # Summary
        print("\n" + "=" * 70)
        print("BATCH ANALYSIS SUMMARY")
        print("=" * 70)
        for i, result in enumerate(results, 1):
            if 'error' not in result:
                print(f"{i}. {result['dataset_name']}: {result['score']}/100 - {result['verdict']}")
            else:
                print(f"{i}. ERROR: {result['error']}")
        print("=" * 70)
        
        return
    
    # Single file mode
    if not args.csv_path:
        parser.print_help()
        sys.exit(1)
    
    # Validate path
    csv_path = validate_csv_path(args.csv_path)
    
    # Run analysis
    result = agent.analyze_csv(csv_path)
    
    if 'error' in result:
        print(f"\n❌ Error: {result['error']}")
        sys.exit(1)

if __name__ == "__main__":
    main()