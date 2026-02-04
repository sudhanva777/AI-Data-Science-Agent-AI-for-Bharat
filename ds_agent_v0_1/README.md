# AI Data Science Employee v0.1

> [!NOTE]
> **Unified Pipeline Available**: This module has been integrated into the [Unified Pipeline](../README.md#unified-pipeline-runner-recommended). We recommend using `pipeline_runner.py` in the root directory for the complete experience (Profiling + Quality + Cleaning + EDA).

A local AI agent that performs professional data analysis like a human Data Scientist/Analyst.

## 🎯 What This Does

**Goal:** Client uploads CSV → AI analyzes it like a professional data scientist would

**v0.1 Capability:** Understand and describe datasets professionally

- Inspects actual data (columns, types, missing values, statistics)
- Generates human-quality analysis report
- Honest about limitations (no hallucinations)
- Non-technical client can understand the output
- Uses local Ollama LLaMA model for inference

## 🏗️ Architecture
```
User provides CSV
      ↓
Agent inspects REAL data (pandas profiling)
      ↓
LLM generates professional analysis (local LLaMA)
      ↓
Returns structured report
```

**Key principle:** Grounded in reality → No hallucinations → Professional output

## 📦 Installation
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install Ollama (if not already installed)
curl -fsSL https://ollama.ai/install.sh | sh  # Linux/Mac
# or download from https://ollama.ai for Windows

# Start Ollama server
ollama serve

# Pull LLaMA model
ollama pull llama3
```

## 🚀 Quick Start

### 1. Ensure Ollama is Running

The agent automatically checks if Ollama is ready and will guide you if setup is needed:

```bash
# Start Ollama server (if not running)
ollama serve

# Verify model is available
ollama list
```

### 2. Run Test Suite
```bash
python test_agent.py
```

This will:
- Create 3 test CSV files
- Run agent on each
- Test error handling
- Display results

### 3. Analyze Your Own Data
```python
from ds_agent import DataScienceEmployee
from ollama import generate

def llama_inference(prompt: str) -> str:
    response = generate(model='llama3', prompt=prompt)
    return response['response']

agent = DataScienceEmployee(llama_inference)
result = agent.analyze_dataset("your_data.csv")

if result['status'] == 'success':
    print(result['analysis'])
else:
    print(f"Error: {result['error']}")
```

## 📊 Example Output
```
======================================================================
AI DATA SCIENCE EMPLOYEE - ANALYSIS REPORT
======================================================================

File: sales_data.csv
Size: 10,000 rows × 8 columns
Completeness: 95%

======================================================================

📊 Dataset Overview
This appears to be a sales transaction dataset containing 10,000 records
across 8 columns. The data is 95% complete with minimal missing values
(500 cells), indicating good data quality overall.

📋 Column Descriptions
- order_id (identifier): Unique transaction identifier - not for
  statistical analysis
- customer_name (categorical): 856 unique customers, most frequent
  is "ABC Corp"
- product (categorical): 45 different products tracked
- category (categorical): 5 main product categories
- quantity (numeric): Order quantities ranging 1-50 items, average ~15
- price (numeric): Unit prices from $10-$5,000, median $420
- revenue (numeric): Total revenue per order, summing to $4.2M
- order_date (categorical): Dates spanning Jan 2023 - Dec 2024

🔍 Initial Observations
Revenue concentration appears in "ABC Corp" customer and Electronics
category. Date range covers 2 full years, enabling trend analysis.

💡 Recommendations
I recommend analyzing: (1) Revenue trends over time, (2) Customer
segmentation, (3) Product category performance comparison.

======================================================================
```

## 🎯 Success Criteria

v0.1 is successful when:

- ✅ Works with ANY CSV file
- ✅ Accurately describes rows, columns, data types
- ✅ Identifies missing values and data quality
- ✅ Output reads like a professional data analyst wrote it
- ✅ Non-technical person can understand it
- ✅ Agent doesn't hallucinate (only uses real data)

## Roadmap

- **v0.1** (Completed): Dataset understanding ✅
- **v0.2** (Completed): Answer analytical questions + code generation ✅
- **v0.3** (Completed): Data cleaning workflows ✅
- **v0.4** (Completed): EDA with visualizations and insights ✅
- **v0.5**: Automated Feature Engineering
- **v0.6**: AutoML Integration

## 🔧 Technical Details

- **No cloud APIs:** Uses local LLaMA model only
- **Storage:** All data processed in-memory (pandas)
- **Output:** Structured JSON response
- **Safety:** Text truncation, empty file handling, error recovery

## 📝 File Structure
```
.
├── ds_agent.py              # Core AI Data Science Employee
├── test_agent.py            # Test suite
├── requirements             # Dependencies
├── Reservoir_NameBasin_RegionLocatio.csv  # Sample dataset
└── README.md               # This file
```

## 🐛 Troubleshooting

**"Ollama is NOT ready" message appears:**
- Start Ollama server: `ollama serve`
- Pull required model: `ollama pull llama3`
- Check if Ollama is installed correctly

**File not found error:**
- Check CSV path is correct
- Ensure file exists in working directory

**Empty analysis:**
- Ollama integration may be broken
- Check model is returning text responses
- Verify network connection if using remote Ollama

## 📄 License

Prototype for demonstration. Use and modify as needed.

## 🤝 Next Steps

1. **TRY THE UNIFIED PIPELINE**: Go to the project root and run `python pipeline_runner.py` for the full experience.
2. Ensure Ollama is installed and running
3. Test with 3-5 different CSVs
4. Validate output quality