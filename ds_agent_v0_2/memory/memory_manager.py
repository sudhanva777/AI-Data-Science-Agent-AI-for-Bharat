"""
AI Data Science Employee v0.2 - Memory Manager
Handles persistent storage of dataset analysis history using Mem0
CRITICAL: Stores only factual summaries, never raw data or hallucinations
FIXED: Uses local Ollama instead of OpenAI
"""

from mem0 import Memory
from typing import List, Dict, Optional
import json
from datetime import datetime
from ds_agent_v0_2.config import MEMORY_CONFIG

class MemoryManager:
    """
    Manages persistent memory for dataset analysis history
    PHILOSOPHY: Memory observes, never decides
    """
    
    def __init__(self, user_id: str = None):
        self.user_id = user_id or MEMORY_CONFIG['user_id']
        
        # Configure Mem0 to use local Ollama instead of OpenAI
        config = {
            "llm": {
                "provider": "ollama",
                "config": {
                    "model": "llama3",
                    "temperature": 0.2,
                    "ollama_base_url": "http://localhost:11434"
                }
            },
            "embedder": {
                "provider": "ollama",
                "config": {
                    "model": "nomic-embed-text"
                }
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "ds_agent_memory",
                    "path": "./qdrant_data"
                }
            }
        }
        
        try:
            self.memory = Memory.from_config(config)
        except Exception as e:
            print(f"⚠ Memory initialization with config failed: {e}")
            print("⚠ Falling back to basic memory (no persistence)")
            # Fallback to simple in-memory storage
            self.memory = None
            self.fallback_storage = []
    
    def store_analysis(self, 
                      dataset_name: str,
                      score: float,
                      verdict: str,
                      n_rows: int,
                      n_cols: int,
                      critical_issues: int,
                      high_issues: int,
                      total_issues: int) -> None:
        """
        Store factual summary of dataset analysis
        NO raw data, NO LLM output, ONLY computed facts
        """
        
        # Create factual summary
        timestamp = datetime.now().isoformat()
        
        summary = (
            f"[{timestamp}] Analyzed dataset '{dataset_name}': "
            f"{n_rows:,} rows × {n_cols} columns. "
            f"Quality score: {score}/100. "
            f"Verdict: {verdict}. "
            f"Issues: {critical_issues} critical, {high_issues} high, {total_issues} total."
        )
        
        # Store in Mem0 or fallback
        try:
            if self.memory:
                self.memory.add(
                    messages=[{"role": "assistant", "content": summary}],
                    user_id=self.user_id
                )
                print(f"✓ Stored analysis summary in memory")
            else:
                # Fallback storage
                self.fallback_storage.append({
                    'timestamp': timestamp,
                    'summary': summary,
                    'data': {
                        'dataset_name': dataset_name,
                        'score': score,
                        'verdict': verdict,
                        'n_rows': n_rows,
                        'n_cols': n_cols,
                        'critical_issues': critical_issues,
                        'high_issues': high_issues,
                        'total_issues': total_issues
                    }
                })
                print(f"✓ Stored in fallback memory (session only)")
        except Exception as e:
            print(f"⚠ Memory storage failed: {e}")
            print("⚠ Continuing without memory persistence")
    
    def get_analysis_history(self, limit: int = None) -> List[str]:
        """
        Retrieve past dataset analysis summaries
        Returns list of factual summaries only
        """
        
        limit = limit or MEMORY_CONFIG['max_history']
        
        try:
            if self.memory:
                memories = self.memory.get_all(user_id=self.user_id)
                
                if not memories or 'results' not in memories:
                    return []
                
                # Extract only the stored summaries
                summaries = []
                for mem in memories['results'][:limit]:
                    if 'memory' in mem:
                        summaries.append(mem['memory'])
                
                return summaries
            else:
                # Fallback: return from in-memory storage
                return [item['summary'] for item in self.fallback_storage[-limit:]]
            
        except Exception as e:
            print(f"⚠ Memory retrieval failed: {e}")
            return []
    
    def search_similar_datasets(self, query: str) -> List[str]:
        """
        Search for similar past analyses
        Used for comparison and trend detection
        """
        
        try:
            if self.memory:
                results = self.memory.search(
                    query=query,
                    user_id=self.user_id
                )
                
                if not results or 'results' not in results:
                    return []
                
                summaries = []
                for result in results['results']:
                    if 'memory' in result:
                        summaries.append(result['memory'])
                
                return summaries
            else:
                # Fallback: simple keyword search
                return [item['summary'] for item in self.fallback_storage if query.lower() in item['summary'].lower()]
            
        except Exception as e:
            print(f"⚠ Memory search failed: {e}")
            return []
    
    def parse_summary(self, summary: str) -> Optional[Dict]:
        """
        Parse stored summary back into structured data
        Used for comparison and trend analysis
        """
        
        try:
            # Extract key metrics from summary text
            parts = summary.split('. ')
            
            data = {}
            
            for part in parts:
                if 'Quality score:' in part:
                    score_str = part.split('Quality score:')[1].strip().split('/')[0]
                    data['score'] = float(score_str)
                
                elif 'Verdict:' in part:
                    data['verdict'] = part.split('Verdict:')[1].strip()
                
                elif 'Issues:' in part:
                    issue_parts = part.split('Issues:')[1].strip().split(',')
                    for ip in issue_parts:
                        if 'critical' in ip:
                            data['critical_issues'] = int(ip.split()[0])
                        elif 'high' in ip:
                            data['high_issues'] = int(ip.split()[0])
                        elif 'total' in ip:
                            data['total_issues'] = int(ip.split()[0])
                
                elif 'rows ×' in part:
                    row_col = part.split('rows ×')[0].strip().split()[-1]
                    data['n_rows'] = int(row_col.replace(',', ''))
            
            return data if data else None
            
        except Exception as e:
            print(f"⚠ Failed to parse summary: {e}")
            return None
    
    def get_recent_scores(self, limit: int = 10) -> List[float]:
        """
        Extract quality scores from recent analyses
        Used for trend detection
        """
        
        summaries = self.get_analysis_history(limit=limit)
        scores = []
        
        for summary in summaries:
            parsed = self.parse_summary(summary)
            if parsed and 'score' in parsed:
                scores.append(parsed['score'])
        
        return scores
    
    def clear_memory(self) -> None:
        """Clear all stored memories (use with caution)"""
        
        try:
            if self.memory:
                # Mem0 doesn't have direct clear_all, so we get and delete
                memories = self.memory.get_all(user_id=self.user_id)
                
                if memories and 'results' in memories:
                    for mem in memories['results']:
                        if 'id' in mem:
                            self.memory.delete(mem['id'])
                
                print("✓ Memory cleared")
            else:
                self.fallback_storage = []
                print("✓ Fallback memory cleared")
            
        except Exception as e:
            print(f"⚠ Memory clear failed: {e}")