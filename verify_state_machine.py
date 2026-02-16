import pandas as pd
import json
import shutil
from pathlib import Path
from autonomous_executor import AutonomousExecutor

# Setup
TEST_DIR = "./test_run_v2"
if Path(TEST_DIR).exists():
    shutil.rmtree(TEST_DIR)

# Dummy Data
df = pd.DataFrame({
    'feature1': [1, 2, 3, 4, 5],
    'feature2': [5, 4, 3, 2, 1],
    'target': [0, 1, 0, 1, 0]
})
df.to_csv('dummy_data.csv', index=False)

print("\n=== TEST RUN 1: Fresh Start ===")
executor = AutonomousExecutor(output_dir=TEST_DIR)
result = executor.execute('dummy_data.csv', 'target')
print(f"Run 1 Status: {result.get('status')}")

print("\n=== TEST RUN 2: Resume (Should Skip All) ===")
# Reuse same directory to test persistence
executor_resume = AutonomousExecutor(output_dir=TEST_DIR)
result_resume = executor_resume.execute('dummy_data.csv', 'target')
print(f"Run 2 Status: {result_resume.get('status')}")

# Verify JSON State
state_path = Path(TEST_DIR) / "execution_state.json"
if state_path.exists():
    with open(state_path) as f:
        state = json.load(f)
    print("\nFinal Persisted State:", json.dumps(state['steps'], indent=2))
    
    if state['steps']['automl'] == True:
        print("✅ SUCCESS: State persisted and steps marked complete.")
    else:
        print("❌ FAILURE: Steps not marked complete.")
else:
    print("❌ FAILURE: State file not found.")
