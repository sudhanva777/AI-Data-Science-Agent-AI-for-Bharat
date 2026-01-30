"""
Test script for AI Data Science Employee v0.1
Tests with multiple CSV scenarios
"""

from ds_agent_v0_1.ds_agent import DataScienceEmployee
from ollama import generate
import pandas as pd
import numpy as np


def llama_inference(prompt: str) -> str:
    response = generate(
        model="llama3",
        prompt=prompt,
        options={
            "temperature": 0.3,
            "top_p": 0.9
        }
    )
    return response["response"]

def create_test_datasets():
    """Create diverse test CSV files"""
    
    print("Creating test datasets...\n")
    
    # 1. Clean sales data
    sales_data = {
        'order_id': range(1, 101),
        'customer': ['Customer_' + str(i % 20) for i in range(100)],
        'product': ['Product_' + str(i % 10) for i in range(100)],
        'quantity': [i % 50 + 1 for i in range(100)],
        'revenue': [100 + (i * 10) for i in range(100)]
    }
    pd.DataFrame(sales_data).to_csv('test_sales.csv', index=False)
    print("✅ Created: test_sales.csv (clean data)")
    
    # 2. Messy customer data with missing values
    customer_data = {
        'customer_id': range(1, 51),
        'name': ['Customer_' + str(i) if i % 5 != 0 else np.nan for i in range(50)],
        'email': ['user' + str(i) + '@example.com' if i % 7 != 0 else np.nan for i in range(50)],
        'age': [20 + (i % 60) if i % 3 != 0 else np.nan for i in range(50)],
        'signup_date': pd.date_range('2023-01-01', periods=50)
    }
    pd.DataFrame(customer_data).to_csv('test_customers.csv', index=False)
    print("✅ Created: test_customers.csv (data with missing values)")
    
    # 3. Product inventory data
    product_data = {
        'product_id': ['PROD' + str(i).zfill(3) for i in range(1, 26)],
        'category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Books'], 25),
        'price': np.random.uniform(10, 500, 25).round(2),
        'stock': np.random.randint(0, 100, 25),
        'rating': np.random.uniform(1, 5, 25).round(1)
    }
    pd.DataFrame(product_data).to_csv('test_products.csv', index=False)
    print("✅ Created: test_products.csv (categorical + numeric mix)\n")


def run_tests():
    """Run agent on all test datasets"""
    
    # Create test data
    create_test_datasets()
    
    # Initialize agent
    agent = DataScienceEmployee(llama_inference=llama_inference)
    
    # Test files
    test_files = [
        'test_sales.csv',
        'test_customers.csv',
        'test_products.csv'
    ]
    
    # Run analysis on each
    for csv_file in test_files:
        print("=" * 70)
        print(f"ANALYZING: {csv_file}")
        print("=" * 70)
        
        result = agent.analyze_dataset(csv_file)
        
        if result['status'] == 'success':
            print(f"\n✅ SUCCESS")
            print(f"Rows: {result['metadata']['rows']:,}")
            print(f"Columns: {result['metadata']['columns']}")
            print(f"Completeness: {result['metadata']['completeness']}%")
            print(f"\nAnalysis:\n{result['analysis']}")
        else:
            print(f"\n❌ FAILED")
            print(f"Error: {result['error']}")
            print(f"Suggestion: {result['suggestion']}")
        
        print("\n")


def test_error_handling():
    """Test error cases"""
    
    print("=" * 70)
    print("TESTING ERROR HANDLING")
    print("=" * 70)
    
    agent = DataScienceEmployee(llama_inference=llama_inference)
    
    # Test 1: Non-existent file
    print("\nTest 1: Non-existent file")
    result = agent.analyze_dataset('nonexistent.csv')
    print(f"Status: {result['status']}")
    print(f"Error: {result['error']}")
    
    # Test 2: Empty CSV
    print("\nTest 2: Empty CSV")
    pd.DataFrame().to_csv('empty.csv', index=False)
    result = agent.analyze_dataset('empty.csv')
    print(f"Status: {result['status']}")
    print(f"Error: {result['error']}")
    
    print("\n")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("AI DATA SCIENCE EMPLOYEE v0.1 - TEST SUITE")
    print("=" * 70 + "\n")
    
    # Run all tests
    run_tests()
    
    # Test error handling
    test_error_handling()
    
    print("=" * 70)
    print("TESTING COMPLETE")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Integrate your LLaMA inference function")
    print("2. Run: python test_ds_agent.py")
    print("3. Review outputs and iterate")