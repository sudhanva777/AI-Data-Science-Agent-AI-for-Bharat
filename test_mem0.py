"""
Test mem0 Memory with Local Ollama Configuration
Uses the shared mem0_config for fully local operation (no OpenAI)
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.mem0_config import get_memory

def main():
    print("=" * 60)
    print("mem0 Local Test (Ollama + Qdrant)")
    print("=" * 60)
    
    # Get configured memory instance
    print("\n1. Initializing Memory with Ollama config...")
    memory = get_memory()
    print("   OK - Memory initialized")
    
    # Test add
    print("\n2. Adding memory...")
    memory.add(
        "I am working on an AI Data Science Employee project using Python",
        user_id="test_user"
    )
    print("   OK - Memory added")
    
    # Test search
    print("\n3. Searching memory...")
    results = memory.search(
        "What project am I working on?",
        user_id="test_user"
    )
    print(f"   Found {len(results.get('results', []))} results")
    
    if results.get('results'):
        print("\n4. Search Results:")
        for i, r in enumerate(results['results'], 1):
            print(f"   [{i}] {r.get('memory', 'N/A')}")
    
    print("\n" + "=" * 60)
    print("SUCCESS - mem0 is working with local Ollama!")
    print("=" * 60)

if __name__ == "__main__":
    main()
