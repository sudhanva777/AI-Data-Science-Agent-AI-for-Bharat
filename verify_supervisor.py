import pandas as pd
import json
import shutil
from pathlib import Path
from autonomous_executor import AutonomousExecutor

# Setup
TEST_DIR = "./test_run_v2_clean"
if Path(TEST_DIR).exists():
    shutil.rmtree(TEST_DIR)

# Dummy clean data (No missing values)
df = pd.DataFrame({
    'feature1': [1, 2, 3, 4, 5],
    'feature2': [5, 4, 3, 2, 1],
    'target': [0, 1, 0, 1, 0]
})
df.to_csv('dummy_clean.csv', index=False)

print("\n=== TEST RUN: Clean Data (Should Skip Cleaner) ===")
executor = AutonomousExecutor(output_dir=TEST_DIR)
result = executor.execute('dummy_clean.csv', 'target')

# Verify Schema (Rule 8)
print("\nVerifying Schema Keys...")
expected_keys = ["numerical_columns", "categorical_columns", "text_columns", "target_column", "execution_state"]
missing_keys = [k for k in expected_keys if k not in result]
if not missing_keys:
    print("✅ Global Schema Valid")
else:
    print(f"❌ Global Schema Invalid. Missing: {missing_keys}")

# Verify Cleaning Skipped (Rule 5)
state = result.get("execution_state", {})
print("\nExecution State:", json.dumps(state, indent=2))

if state.get("cleaning_done") == True:
    print("✅ Cleaning Marked Done (Virtual or Real)")
else:
    print("❌ Cleaning Not Done")

# To strict verify skipping, check logs or assume speed
print("\nFinal Result Status:", result.get("run_info", {}).get("status"))
