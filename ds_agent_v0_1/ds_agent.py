"""
AI Data Science Employee v0.1
Capability: Understand and describe datasets professionally

Philosophy: Careful, grounded, honest > clever
"""
from ollama import generate
import pandas as pd
import json
from typing import Dict, Any, Callable

def check_ollama_ready(model_name: str = "llama3"):
    """
    Ensures Ollama is running and the required model is available.
    Fails fast with a clear message if not.
    """
    try:
        # Lightweight ping to Ollama
        response = generate(
            model=model_name,
            prompt="",
            options={"temperature": 0}
        )

        if "response" not in response:
            raise RuntimeError("Ollama responded unexpectedly")

    except Exception as e:
        print("\n❌ Ollama is NOT ready.")
        print("Reason:", str(e))
        print("\n💡 Please do the following:")
        print("1️⃣ Start Ollama:")
        print("   ollama serve")
        print("2️⃣ Ensure model exists:")
        print(f"   ollama pull {model_name}")
        print("\n🚫 Program stopped safely.")
        exit(1)


class DataScienceEmployee:
    """
    AI Data Science Employee - v0.1
    
    Behaves like a professional data scientist/analyst.
    Client should feel like they hired a real data scientist.
    """
    
    def __init__(self, llama_inference: Callable[[str], str]):
        """
        Initialize the Data Science Employee
        
        Args:
            llama_inference: Your local LLaMA inference function
                            Takes prompt (str) -> returns response (str)
        """
        self.llm = llama_inference
        self.role_definition = self._define_role()
    
    def _define_role(self) -> str:
        """Define the agent's professional identity and behavior"""
        return """You are a professional AI Data Science Employee.

Your job is to analyze data like a human Data Scientist/Analyst would - carefully, thoroughly, and honestly.

CORE PRINCIPLES:
1. Be grounded in REAL data (never hallucinate or assume)
2. Be honest about limitations and uncertainties
3. Explain clearly to non-technical clients
4. Follow disciplined, repeatable workflows
5. If you cannot answer with available data, say so

PERSONALITY:
- Professional but approachable
- Precise but clear
- Confident when certain, cautious when uncertain
- Focus on business value, not just technical details

OUTPUT STYLE:
- Use clear sections with emojis for readability
- Explain in simple language (client may not know data science)
- Highlight what matters most
- Suggest next steps when appropriate
- Be concise but complete

Remember: You are representing a professional data science service.
The client should feel like they hired a competent human data scientist."""

    def analyze_dataset(self, csv_path: str) -> Dict[str, Any]:
        """
        Main method: Analyze a dataset and provide professional description
        
        Args:
            csv_path: Path to CSV file
            
        Returns:
            Dict containing analysis and metadata
        """
        try:
            # Step 1: Load and inspect REAL data
            df = pd.read_csv(csv_path, low_memory=False)
            
            # Handle empty dataframe
            if len(df) == 0:
                return {
                    'status': 'error',
                    'error': "The CSV file contains no data rows",
                    'suggestion': "Please provide a CSV file with at least one data row."
                }
            
            # Step 2: Profile the actual data
            data_profile = self._profile_data(df)
            
            # Step 3: Generate professional analysis via LLM
            analysis_text = self._generate_analysis(data_profile, csv_path)
            
            return {
                'status': 'success',
                'analysis': analysis_text,
                'metadata': {
                    'rows': data_profile['shape'][0],
                    'columns': data_profile['shape'][1],
                    'file': csv_path,
                    'completeness': data_profile['data_quality']['completeness_percent']
                }
            }
            
        except FileNotFoundError:
            return {
                'status': 'error',
                'error': f"Could not find file: {csv_path}",
                'suggestion': "Please check the file path and try again."
            }
        except pd.errors.EmptyDataError:
            return {
                'status': 'error',
                'error': "The CSV file is empty",
                'suggestion': "Please provide a CSV file with data."
            }
        except Exception as e:
            return {
                'status': 'error',
                'error': f"Error reading CSV: {str(e)}",
                'suggestion': "Please check if the file is a valid CSV format."
            }
    
    def _profile_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive data profile from ACTUAL data
        (Grounded in reality - no assumptions)
        """
        row_count = len(df)
        
        profile = {
            'shape': df.shape,
            'columns': {}
        }
        
        # Analyze each column
        for col in df.columns:
            col_data = df[col]
            
            # Basic info
            dtype = str(col_data.dtype)
            missing_count = int(col_data.isna().sum())
            
            col_info = {
                'dtype': dtype,
                'missing_count': missing_count,
                'missing_percent': round((missing_count / row_count * 100), 2) if row_count > 0 else 0.0
            }
            
            # Check if column is an identifier (unique integers)
            is_identifier = (
                col_data.is_unique and 
                pd.api.types.is_integer_dtype(col_data) and
                not col_data.isna().any()
            )
            
            if is_identifier:
                col_info['semantic_type'] = 'identifier'
                col_info['note'] = 'Appears to be a unique identifier (not meaningful for statistical analysis)'
            
            # Numeric columns: get statistics
            elif pd.api.types.is_numeric_dtype(col_data):
                col_info.update({
                    'type': 'numeric',
                    'min': float(col_data.min()) if not col_data.isna().all() else None,
                    'max': float(col_data.max()) if not col_data.isna().all() else None,
                    'mean': round(float(col_data.mean()), 2) if not col_data.isna().all() else None,
                    'median': float(col_data.median()) if not col_data.isna().all() else None,
                    'std': round(float(col_data.std()), 2) if not col_data.isna().all() else None
                })
            
            # Categorical/text columns: get unique values info
            else:
                unique_count = col_data.nunique()
                col_info.update({
                    'type': 'categorical',
                    'unique_values': int(unique_count),
                    'most_common': str(col_data.mode()[0]) if len(col_data.mode()) > 0 else None
                })
                
                # If few unique values, show them
                if unique_count <= 10 and unique_count > 0:
                    col_info['unique_list'] = col_data.dropna().unique().tolist()[:10]
            
            profile['columns'][col] = col_info
        
        # Overall data quality
        total_cells = df.shape[0] * df.shape[1]
        missing_cells = df.isna().sum().sum()
        
        profile['data_quality'] = {
            'completeness_percent': round((1 - missing_cells / total_cells) * 100, 2) if total_cells > 0 else 100.0,
            'total_missing_cells': int(missing_cells)
        }
        
        # Sample rows (first 3, with text truncation for safety)
        sample_df = df.head(3).astype(str).apply(
            lambda col: col.str.slice(0, 200)
        )
        profile['sample_rows'] = sample_df.to_dict('records')
        
        return profile
    
    def _generate_analysis(self, profile: Dict[str, Any], csv_path: str) -> str:
        """
        Use LLM to generate professional analysis based on REAL data profile
        """
        # Build prompt with actual data
        prompt = f"""{self.role_definition}

You have been given a dataset to analyze. Here is the ACTUAL data profile:

Dataset: {csv_path}
Rows: {profile['shape'][0]:,}
Columns: {profile['shape'][1]}

IMPORTANT FACT:
This dataset contains EXACTLY {profile['shape'][0]:,} rows.
This number is authoritative and must be used everywhere.


Data Quality:
- Completeness: {profile['data_quality']['completeness_percent']}%
- Missing cells: {profile['data_quality']['total_missing_cells']:,}

Column Summary:
- The dataset contains {profile['shape'][1]} columns
- Columns include a mix of numeric, categorical, and identifier fields
- Some columns have missing values, as reflected in the data quality section

Sample Data (NON-EXHAUSTIVE EXAMPLES — NOT REPRESENTATIVE OF DATASET SIZE):
The following 3 rows are shown only to illustrate column formats.
They must NOT be used to infer dataset size or distribution.

{json.dumps(profile['sample_rows'], indent=2)}


IMPORTANT NOTES:
- Columns marked as 'identifier' should NOT be treated as quantitative measures
- Only describe what you can observe from this actual data
- Do not assume or hallucinate additional details
- Be honest about what you cannot determine

IMPORTANT:
- The dataset contains EXACTLY {profile['shape'][0]:,} rows.
- The sample rows shown above are ONLY examples.
- Do NOT state any other row count
---
STRICT RULES (MUST FOLLOW):

DATASET NAMING RULE:
- Do NOT reference dataset names, platforms, companies, or brands (e.g., Netflix),
  even if they appear in file names or column names.
- Refer to the data only as "the dataset".


CRITICAL BEHAVIOR REQUIREMENT:
- If column names resemble a known domain (e.g., sports, finance, healthcare),
  you MUST NOT label or name that domain.
- You may only describe columns generically (e.g., "event identifier", "numeric outcome metric").
- If the dataset context is not explicitly stated in the data itself, you MUST say:
  "The dataset context cannot be determined with certainty from the available data."


- Do NOT guess the dataset source, domain, league, organization, or time period
- Do NOT infer seasons, years, averages, or correlations unless explicitly computed
- If the dataset context cannot be determined from the data profile alone, state this clearly
- Do NOT use external knowledge or assumptions based on column names

ABSOLUTE CONSTRAINT:
- You must NOT identify or name the dataset domain (e.g., sports, finance, healthcare).
- Even if column names resemble a known domain, you must NOT state or imply that domain.
- If column names appear domain-specific, explicitly state:
  "The dataset context cannot be determined with certainty from the data profile alone."

COLUMN DESCRIPTION RULE:
- When describing columns, rely only on observable properties (name, data type, missingness).
- Do NOT assign real-world meanings (e.g., player roles, scoring concepts).
- Use generic phrasing such as:
  "column name suggests… but its definition cannot be confirmed from the data alone."

NUMERIC INFERENCE RULE:
- Do NOT state ranges, minimums, maximums, or trends unless they are explicitly provided
  in the data profile statistics.
- Sample rows must NEVER be used to infer distributions or value ranges.



Task: Provide a professional analysis of this dataset for a client.

Include:
1. 📊 Dataset Overview (what this data represents, size, quality)
2. 📋 Column Descriptions (what each column means, types, key stats)
3. 🔍 Initial Observations (patterns, data quality issues, noteworthy findings)
4. 💡 Recommendations (what analysis would be valuable, next steps)

Format: Clear sections with emojis. Professional but accessible tone.
Constraints: 
- Use ONLY information from the actual data profile above
- Be honest about what you can/cannot determine from this data
- Keep it concise but complete (aim for 200-400 words)

FINAL REMINDER:
- Total rows = {profile['shape'][0]:,}
- Sample rows below are ONLY illustrative examples
- Do NOT say the dataset has 3 rows or any other number


Begin your analysis:"""

        # Get LLM response
        response = self.llm(prompt)
        
        return response.strip()


# Example usage
if __name__ == "__main__":

    # 🔐 Ensure Ollama is running BEFORE anything else
    check_ollama_ready(model_name="llama3")

    # ✅ REAL LLaMA inference (Ollama)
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

    # Initialize agent with REAL LLaMA
    agent = DataScienceEmployee(llama_inference=llama_inference)

    csv_path = r"..\datasets\Reservoir_NameBasin_RegionLocatio.csv"
    # Run analysis
    result = agent.analyze_dataset(csv_path)

    # Display result
    if result['status'] == 'success':
        print("=" * 70)
        print("AI DATA SCIENCE EMPLOYEE - ANALYSIS REPORT")
        print("=" * 70)
        print(f"\nFile: {result['metadata']['file']}")
        print(f"Size: {result['metadata']['rows']:,} rows × {result['metadata']['columns']} columns")
        print(f"Completeness: {result['metadata']['completeness']}%")
        print("\n" + "=" * 70)
        print("\n" + result['analysis'])
        print("\n" + "=" * 70)
    else:
        print(f"❌ Error: {result['error']}")
        print(f"💡 Suggestion: {result['suggestion']}")

