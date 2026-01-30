"""
AI Data Science Employee - Production Pipeline Runner
Automatically processes all CSV files in datasets/ folder with intelligent chunking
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
sys.path.insert(0, str(PROJECT_ROOT))

# Import pipeline function - handle folder naming with dots
sys.path.insert(0, str(PROJECT_ROOT / "ds_agent_v0.3"))
from agents.master_agent_v3 import run_full_pipeline


# ==================== CONFIGURATION ====================

class PipelineConfig:
    """Centralized configuration for pipeline execution"""
    
    # File size thresholds (in MB)
    CHUNK_THRESHOLD_MB = 100  # Files > 100MB will be chunked
    CHUNK_SIZE_ROWS = 50000   # Process 50K rows per chunk
    
    # Directory paths
    DATASETS_DIR = PROJECT_ROOT / "datasets"
    OUTPUT_DIR = PROJECT_ROOT / "cleaned_datasets"
    LOGS_DIR = PROJECT_ROOT / "pipeline_logs"
    
    # File patterns
    INPUT_PATTERN = "*.csv"
    OUTPUT_PREFIX = "cleaned_"
    
    # Processing options
    LOW_MEMORY = False  # Set True for very large files
    ENCODING = 'utf-8'
    ENCODING_FALLBACK = 'latin-1'


# ==================== UTILITIES ====================

class PipelineLogger:
    """Simple logging utility for pipeline execution"""
    
    def __init__(self, log_to_file: bool = True):
        self.log_to_file = log_to_file
        self.log_file = None
        
        if log_to_file:
            PipelineConfig.LOGS_DIR.mkdir(exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_file = PipelineConfig.LOGS_DIR / f"pipeline_run_{timestamp}.log"
    
    def log(self, message: str, level: str = "INFO"):
        """Log message to console and optionally to file"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted_msg = f"[{timestamp}] [{level}] {message}"
        
        print(formatted_msg)
        
        if self.log_file:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(formatted_msg + '\n')
    
    def info(self, message: str):
        self.log(message, "INFO")
    
    def warning(self, message: str):
        self.log(message, "WARNING")
    
    def error(self, message: str):
        self.log(message, "ERROR")
    
    def success(self, message: str):
        self.log(message, "SUCCESS")


def get_file_size_mb(filepath: Path) -> float:
    """Get file size in megabytes"""
    return filepath.stat().st_size / (1024 * 1024)


def should_use_chunking(filepath: Path) -> bool:
    """Determine if file should be processed in chunks"""
    size_mb = get_file_size_mb(filepath)
    return size_mb > PipelineConfig.CHUNK_THRESHOLD_MB


# ==================== CORE PROCESSING ====================

class DatasetProcessor:
    """Handles processing of individual CSV files"""
    
    def __init__(self, logger: PipelineLogger):
        self.logger = logger
    
    def read_csv_safe(self, filepath: Path) -> Optional[pd.DataFrame]:
        """
        Safely read CSV with encoding fallback
        Returns None if read fails
        """
        try:
            return pd.read_csv(
                filepath,
                low_memory=PipelineConfig.LOW_MEMORY,
                encoding=PipelineConfig.ENCODING
            )
        except UnicodeDecodeError:
            self.logger.warning(f"UTF-8 failed, trying {PipelineConfig.ENCODING_FALLBACK}")
            try:
                return pd.read_csv(
                    filepath,
                    low_memory=PipelineConfig.LOW_MEMORY,
                    encoding=PipelineConfig.ENCODING_FALLBACK
                )
            except Exception as e:
                self.logger.error(f"Failed to read file with fallback encoding: {e}")
                return None
        except Exception as e:
            self.logger.error(f"Failed to read CSV: {e}")
            return None
    
    def process_small_file(self, filepath: Path) -> Optional[pd.DataFrame]:
        """
        Process small file (load entirely into memory)
        """
        self.logger.info(f"Processing as small file: {filepath.name}")
        
        df = self.read_csv_safe(filepath)
        if df is None:
            return None
        
        self.logger.info(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        try:
            # Run full pipeline
            cleaned_df = run_full_pipeline(df)
            self.logger.success(f"  Cleaned: {cleaned_df.shape[0]:,} rows × {cleaned_df.shape[1]} columns")
            return cleaned_df
        except Exception as e:
            self.logger.error(f"  Pipeline failed: {e}")
            self.logger.error(traceback.format_exc())
            return None
    
    def process_large_file(self, filepath: Path) -> Optional[pd.DataFrame]:
        """
        Process large file using chunking strategy
        Accumulates cleaned chunks and returns combined result
        """
        self.logger.info(f"Processing as large file (chunked): {filepath.name}")
        self.logger.info(f"  Chunk size: {PipelineConfig.CHUNK_SIZE_ROWS:,} rows")
        
        cleaned_chunks = []
        chunk_num = 0
        total_rows_processed = 0
        
        try:
            # Read file in chunks
            chunk_iterator = pd.read_csv(
                filepath,
                chunksize=PipelineConfig.CHUNK_SIZE_ROWS,
                low_memory=PipelineConfig.LOW_MEMORY,
                encoding=PipelineConfig.ENCODING
            )
            
            for chunk in chunk_iterator:
                chunk_num += 1
                total_rows_processed += len(chunk)
                
                self.logger.info(f"  Processing chunk {chunk_num} ({len(chunk):,} rows)...")
                
                try:
                    # Run pipeline on chunk
                    cleaned_chunk = run_full_pipeline(chunk)
                    cleaned_chunks.append(cleaned_chunk)
                    
                    self.logger.info(f"    ✓ Chunk {chunk_num} cleaned: {len(cleaned_chunk):,} rows retained")
                
                except Exception as e:
                    self.logger.error(f"    ✗ Chunk {chunk_num} failed: {e}")
                    # Continue processing other chunks
                    continue
            
            # Combine all cleaned chunks
            if cleaned_chunks:
                combined_df = pd.concat(cleaned_chunks, ignore_index=True)
                self.logger.success(
                    f"  Combined {len(cleaned_chunks)} chunks: "
                    f"{total_rows_processed:,} → {len(combined_df):,} rows"
                )
                return combined_df
            else:
                self.logger.error("  No chunks were successfully processed")
                return None
        
        except UnicodeDecodeError:
            self.logger.warning(f"  UTF-8 failed, retrying with {PipelineConfig.ENCODING_FALLBACK}")
            return self._process_large_file_fallback(filepath)
        
        except Exception as e:
            self.logger.error(f"  Chunked processing failed: {e}")
            self.logger.error(traceback.format_exc())
            return None
    
    def _process_large_file_fallback(self, filepath: Path) -> Optional[pd.DataFrame]:
        """Retry large file processing with fallback encoding"""
        cleaned_chunks = []
        chunk_num = 0
        
        try:
            chunk_iterator = pd.read_csv(
                filepath,
                chunksize=PipelineConfig.CHUNK_SIZE_ROWS,
                low_memory=PipelineConfig.LOW_MEMORY,
                encoding=PipelineConfig.ENCODING_FALLBACK
            )
            
            for chunk in chunk_iterator:
                chunk_num += 1
                self.logger.info(f"  Processing chunk {chunk_num} (fallback encoding)...")
                
                try:
                    cleaned_chunk = run_full_pipeline(chunk)
                    cleaned_chunks.append(cleaned_chunk)
                except Exception as e:
                    self.logger.error(f"    ✗ Chunk {chunk_num} failed: {e}")
                    continue
            
            if cleaned_chunks:
                return pd.concat(cleaned_chunks, ignore_index=True)
            return None
        
        except Exception as e:
            self.logger.error(f"  Fallback encoding also failed: {e}")
            return None
    
    def save_cleaned_file(self, df: pd.DataFrame, original_filepath: Path) -> bool:
        """
        Save cleaned dataframe to output directory
        Returns True if successful
        """
        try:
            # Create output directory if doesn't exist
            PipelineConfig.OUTPUT_DIR.mkdir(exist_ok=True)
            
            # Generate output filename
            output_filename = f"{PipelineConfig.OUTPUT_PREFIX}{original_filepath.name}"
            output_path = PipelineConfig.OUTPUT_DIR / output_filename
            
            # Save to CSV
            df.to_csv(output_path, index=False, encoding='utf-8')
            
            output_size_mb = get_file_size_mb(output_path)
            self.logger.success(f"  Saved: {output_path.name} ({output_size_mb:.2f} MB)")
            
            return True
        
        except Exception as e:
            self.logger.error(f"  Failed to save file: {e}")
            return False
    
    def process_file(self, filepath: Path) -> Dict:
        """
        Main entry point for processing a single file
        Returns processing summary
        """
        self.logger.info("=" * 70)
        self.logger.info(f"PROCESSING: {filepath.name}")
        
        file_size_mb = get_file_size_mb(filepath)
        self.logger.info(f"  Size: {file_size_mb:.2f} MB")
        
        summary = {
            'filename': filepath.name,
            'size_mb': file_size_mb,
            'success': False,
            'error': None
        }
        
        try:
            # Choose processing strategy
            if should_use_chunking(filepath):
                cleaned_df = self.process_large_file(filepath)
            else:
                cleaned_df = self.process_small_file(filepath)
            
            # Save if successful
            if cleaned_df is not None:
                if self.save_cleaned_file(cleaned_df, filepath):
                    summary['success'] = True
                    summary['output_rows'] = len(cleaned_df)
                    summary['output_cols'] = len(cleaned_df.columns)
            else:
                summary['error'] = "Processing returned None"
        
        except Exception as e:
            summary['error'] = str(e)
            self.logger.error(f"  Unexpected error: {e}")
            self.logger.error(traceback.format_exc())
        
        return summary


# ==================== PIPELINE ORCHESTRATOR ====================

class PipelineRunner:
    """Orchestrates processing of all files in datasets directory"""
    
    def __init__(self):
        self.logger = PipelineLogger(log_to_file=True)
        self.processor = DatasetProcessor(self.logger)
    
    def discover_files(self) -> List[Path]:
        """Find all CSV files in datasets directory"""
        datasets_dir = PipelineConfig.DATASETS_DIR
        
        if not datasets_dir.exists():
            self.logger.error(f"Datasets directory not found: {datasets_dir}")
            return []
        
        files = sorted(datasets_dir.glob(PipelineConfig.INPUT_PATTERN))
        self.logger.info(f"Discovered {len(files)} CSV file(s) in {datasets_dir}")
        
        return files
    
    def run(self):
        """Execute pipeline on all discovered files"""
        self.logger.info("=" * 70)
        self.logger.info("AI DATA SCIENCE EMPLOYEE - BATCH PIPELINE RUNNER")
        self.logger.info("=" * 70)
        
        # Discover files
        files = self.discover_files()
        
        if not files:
            self.logger.warning("No CSV files found. Exiting.")
            return
        
        # Process each file
        results = []
        for idx, filepath in enumerate(files, 1):
            self.logger.info(f"\n[{idx}/{len(files)}] Starting: {filepath.name}")
            summary = self.processor.process_file(filepath)
            results.append(summary)
        
        # Print final summary
        self._print_final_summary(results)
    
    def _print_final_summary(self, results: List[Dict]):
        """Print summary of all processing results"""
        self.logger.info("\n" + "=" * 70)
        self.logger.info("FINAL SUMMARY")
        self.logger.info("=" * 70)
        
        successful = [r for r in results if r['success']]
        failed = [r for r in results if not r['success']]
        
        self.logger.info(f"\nTotal files processed: {len(results)}")
        self.logger.success(f"  ✓ Successful: {len(successful)}")
        
        if failed:
            self.logger.error(f"  ✗ Failed: {len(failed)}")
            self.logger.info("\nFailed files:")
            for result in failed:
                error_msg = result.get('error', 'Unknown error')
                self.logger.error(f"  - {result['filename']}: {error_msg}")
        
        if successful:
            self.logger.info(f"\nCleaned datasets saved to: {PipelineConfig.OUTPUT_DIR}")
        
        self.logger.info("\n" + "=" * 70)


# ==================== MAIN ENTRY POINT ====================

def main():
    """Main entry point for pipeline execution"""
    try:
        runner = PipelineRunner()
        runner.run()
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()