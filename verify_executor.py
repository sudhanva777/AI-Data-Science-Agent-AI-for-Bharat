import pandas as pd
import json
import os
from autonomous_executor import AutonomousExecutor

# Create dummy data
df = pd.DataFrame({
    'feature1': [1, 2, 3, 4, 5],
    'feature2': [5, 4, 3, 2, 1],
    'target': [0, 1, 0, 1, 0]
})
df.to_csv('dummy_data.csv', index=False)

print("Running AutonomousExecutor dry run...")
executor = AutonomousExecutor(output_dir="./test_run")
result = executor.execute('dummy_data.csv', 'target')

print("\nExecution Result Type:", type(result))
print("Execution Result Keys:", result.keys())

# Check for Rule 1 (No None)
assert result is not None, "Rule 1 Failed: Result is None"
assert isinstance(result, dict), "Rule 1 Failed: Result is not a dict"

# Check for Rule 7 (Metadata Consistency) in profile if available
if 'profile' in result:
    print("Profile keys:", result['profile'].keys())
    assert 'numerical_columns' in result['profile'], "Rule 7 Failed: numerical_columns missing"
    assert isinstance(result['profile']['numerical_columns'], list), "Rule 7 Failed: numerical_columns is not a list"

print("\n✅ Verification Successful: Executor adhered to contracts.")
