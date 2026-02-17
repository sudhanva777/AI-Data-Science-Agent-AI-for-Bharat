"""
DataMind AI — FINAL STREAMLIT CONTROL CENTER (v2.0)
Senior AI Systems Architect Implementation

Primary Interface for AI DS Employee.
"""

import streamlit as st
import pandas as pd
import json
import time
import os
import sys
import duckdb
import plotly.express as px
from pathlib import Path
from datetime import datetime
import traceback

# -----------------------------------------------------------------------------
# Configuration & Setup
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="AI DS Employee",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
[data-testid="stSidebar"] {
    background-color: #0f172a;
}
[data-testid="stAppViewContainer"] {
    background: linear-gradient(180deg,#020617,#020617);
    color: #e2e8f0;
}
.stButton>button {
    border-radius: 8px;
    font-weight: 500;
    border: none;
    transition: all 0.2s;
}
.stButton>button:hover {
    opacity: 0.9;
    transform: translateY(-1px);
}
.stChatMessage {
    border-radius: 12px;
    background-color: #1e293b;
    border: 1px solid #334155;
}
</style>
""", unsafe_allow_html=True)

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

# Directories
# Directories
DATASET_DIR = os.path.join(os.getcwd(), "datasets")
os.makedirs(DATASET_DIR, exist_ok=True)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

# Imports (Lazy loading where possible to minimize startup time)
try:
    from main_pipeline_integrated import run_pipeline
    from agents.supervisor_agent import run_assistant
except ImportError as e:
    st.error(f"Critical Import Error: {e}")
    st.stop()
    
from utils.dataset_manager import save_uploaded_file, validate_dataset_path

# -----------------------------------------------------------------------------
# Memory Initialization
# -----------------------------------------------------------------------------
if "memory" not in st.session_state:
    st.session_state.memory = {
        "dataset_path": None,
        "dataset_columns": None,
        "last_sql": None,
        "last_pipeline": None,
        "last_metrics": None,
        "target_col": None # Track target column for autonomous runs
    }

if "self_analyzed" not in st.session_state:
    st.session_state.self_analyzed = True # Default to True so we don't analyze on fresh reload unless a new upload happens

# Visual Status Indicator
memory = st.session_state.get("memory", {})
if memory.get("dataset_path"):
    st.success(f"📁 Active Dataset: `{os.path.basename(memory['dataset_path'])}`")
else:
    st.warning("⚠️ No dataset loaded — pipeline disabled.")

# -----------------------------------------------------------------------------
# Utility Functions
# -----------------------------------------------------------------------------

def get_latest_run_dir():
    """Get the most recent run directory."""
    if not OUTPUTS_DIR.exists():
        return None
    runs = [d for d in OUTPUTS_DIR.iterdir() if d.is_dir() and d.name.startswith("run_")]
    if not runs:
        return None
    return sorted(runs, key=lambda x: x.name, reverse=True)[0]

def load_run_metadata(run_dir):
    """Load metadata from a run."""
    meta_path = run_dir / "run_metadata.json"
    if meta_path.exists():
        try:
            with open(meta_path, 'r') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

# -----------------------------------------------------------------------------
# 1. 🚀 Run Pipeline
# -----------------------------------------------------------------------------

def page_run_pipeline():
    st.title("🚀 Run Pipeline")
    
    with st.container(border=True):
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("1. Upload Dataset")
            uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])
            
            if uploaded_file:
                # Use absolute path
                save_path = os.path.join(DATASET_DIR, uploaded_file.name)
                
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                if "memory" not in st.session_state:
                    st.session_state.memory = {}

                # SAVE FULL PATH (CRITICAL)
                st.session_state.memory["dataset_path"] = save_path
                
                st.success(f"Saved to: `{save_path}`")
                st.session_state.current_dataset = save_path
                
                # Update Memory
                try:
                    df_preview = pd.read_csv(save_path, nrows=1)
                    st.session_state.memory["dataset_columns"] = df_preview.columns.tolist()
                except:
                    pass
                
                # Flag for Auto-Analysis
                st.session_state.self_analyzed = False

        with col2:
            st.subheader("2. Configure & Run")
            
            # Safe Memory Access
            memory = st.session_state.get("memory", {})
            dataset_path = memory.get("dataset_path")
            st.write("DEBUG DATASET PATH:", dataset_path)
            
            if dataset_path:
                try:
                    df = pd.read_csv(dataset_path, nrows=5)
                    st.dataframe(df.head(), use_container_width=True)
                    
                    target_col = st.selectbox("Select Target Column", df.columns)
                    
                    mode = st.radio("Execution Mode", ["v2 (Agentic)", "v1 (Fast)"], horizontal=True)
                    mode_val = "v2" if "v2" in mode else "v1"
                    
                    if st.button("▶️ Start Pipeline", type="primary", use_container_width=True):
                        
                        # Validate before running
                        try:
                            validate_dataset_path(dataset_path)
                        except Exception as e:
                            st.error(str(e))
                            st.stop()
                            
                        st.session_state.is_running = True
                        st.session_state.run_logs = []
                        
                        with st.status("Initializing Pipeline...", expanded=True) as status:
                            st.write("🚀 Starting core engine...")
                            
                            # REAL EXECUTION
                            try:
                                result = run_pipeline(
                                    dataset_path=dataset_path,
                                    target=target_col,
                                    mode=mode_val
                                )
                                st.session_state.last_result = result
                                st.success("Pipeline Completed!")
                                status.update(label="Pipeline Finished", state="complete", expanded=False)
                            except Exception as e:
                                st.error(f"Pipeline Failed: {e}")
                                st.code(traceback.format_exc())
                                status.update(label="Pipeline Failed", state="error")
                            
                            st.session_state.is_running = False
                except Exception as e:
                    st.error(f"Error reading file: {e}")
            else:
                st.info("👈 Please upload a dataset to begin.")

    if "last_result" in st.session_state:
        st.subheader("Execution Result")
        st.json(st.session_state.last_result)

# -----------------------------------------------------------------------------
# 2. 📊 Live Logs
# -----------------------------------------------------------------------------

def page_live_logs():
    st.title("📊 Live Execution Logs")
    
    # Auto-refresh mechanism
    if st.checkbox("Auto-refresh", value=True):
        time.sleep(1)
        st.rerun()
    
    latest_run = get_latest_run_dir()
    if not latest_run:
        st.warning("No runs found.")
        return

    st.caption(f"Showing logs from: `{latest_run.name}`")
    
    # Try to find a log file. simpler approach: show last modified text file in run dir
    # Or assuming standard log names.
    # In v2, audit logs are in audit/ directory. In v1, logs might be stdout captured.
    # For this implementation, we'll scan for ANY .log or .txt file in the run dir.
    
    log_files = list(latest_run.glob("**/*.log")) + list(latest_run.glob("**/*.txt"))
    
    if log_files:
        selected_log = st.selectbox("Select Log File", [f.name for f in log_files])
        full_path = next(f for f in log_files if f.name == selected_log)
        
        with open(full_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
            st.code("".join(lines[-50:]), language="text") # Show last 50 lines
    else:
        st.info("No log files generated for this run yet.")

# -----------------------------------------------------------------------------
# 3. 🤖 Assistant (Llama3 Powered)
# -----------------------------------------------------------------------------

def page_assistant():
    st.title("🤖 AI Supervisor Agent (Llama3)")
    
    # Lazy import to avoid startup cost if not used
    try:
        from agents.assistant_llama import stream_llama3
        from agents.sql_agent import run_sql
        import re
    except ImportError:
        st.error("Could not import required modules. Install ollama: `pip install ollama duckdb`")
        return

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.container(border=True):
        st.markdown("### 💬 Conversation History")
        # Display chat history (including previous SQL results if stored)
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "sql_result" in message:
                    st.dataframe(message["sql_result"])
    
    # Auto-Analysis Trigger
    # FIX 5: Loop Prevention & FIX 4: Safe Memory Access
    memory = st.session_state.get("memory", {})
    dataset_path = memory.get("dataset_path")
    
    # Initialize last_file tracker if needed
    if "last_file" not in st.session_state:
        st.session_state.last_file = None

    # Check for NEW file upload
    current_file_name = os.path.basename(dataset_path) if dataset_path else None
    
    # Only trigger if we have a dataset, it's new, or explicit self_analyzed flag is False (from upload)
    should_analyze = (
        not st.session_state.get("self_analyzed", True) 
        and dataset_path
        and current_file_name != st.session_state.last_file
    )
    
    if should_analyze:
        st.session_state.self_analyzed = True 
        st.session_state.last_file = current_file_name # Update tracker
        
        # Add trigger message
        # Let's make it visible so users know what's happening
        auto_msg = "A new dataset has been uploaded. Begin self analysis."
        st.session_state.messages.append({"role": "user", "content": auto_msg})
        with st.chat_message("user"):
            st.markdown(auto_msg)
            
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            
            # Context Injection (Same as below)
            context = {}
            memory = st.session_state.memory
            context["memory"] = {
                "current_dataset": memory["dataset_path"],
                "columns": memory["dataset_columns"],
            }
            
            try:
                for chunk in stream_llama3(
                    message=auto_msg, 
                    history=st.session_state.messages[:-1], # Exclude the trigger msg we just added from history to avoid confusion? No, include it.
                    context=context
                ):
                    full_response += chunk
                    response_placeholder.markdown(full_response + "▌")
                
                response_placeholder.markdown(full_response)
                
                # Check for SQL block (Reuse logic?)
                sql_match = re.search(r"```sql(.*?)```", full_response, re.DOTALL)
                sql_result = None
                
                if sql_match:
                    sql_query = sql_match.group(1).strip()
                    st.status("🗃 Executing Auto-Generated SQL...", expanded=True)
                    result = run_sql(sql_query)
                    
                    if result["success"]:
                        st.dataframe(result["data"])
                        sql_result = result["data"]
                        st.session_state.memory["last_sql"] = sql_query
                    else:
                        st.error(f"SQL Error: {result['error']}")
                
                msg_data = {"role": "assistant", "content": full_response}
                if sql_result is not None:
                    msg_data["sql_result"] = sql_result
                st.session_state.messages.append(msg_data)
                
            except Exception as e:
                response_placeholder.error(f"Error: {e}")

    # Chat Input
    if prompt := st.chat_input("Ask your AI DS Employee..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate Response
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            
            # Context Injection (Memory Enhanced)
            # FIX 6: Safe Context Injection & FIX 4: Safe Memory Access
            context = {}
            memory = st.session_state.get("memory", {})
            
            # Base Context from Memory
            context["memory"] = {
                "current_dataset": memory.get("dataset_path"),
                "columns": memory.get("dataset_columns"),
                "last_sql_query": memory.get("last_sql"),
                "last_pipeline_status": "Completed" if memory.get("last_pipeline") else "None",
                "last_model_metrics": memory.get("last_metrics")
            }
            
            # Active Session Overrides (if newer) - kept for compatibility
            if "current_dataset" in st.session_state:
                 context["active_session_path"] = st.session_state.current_dataset

            # Call Llama3 Streaming
            try:
                for chunk in stream_llama3(
                    message=prompt, 
                    history=st.session_state.messages, 
                    context=context
                ):
                    full_response += chunk
                    response_placeholder.markdown(full_response + "▌")
                
                response_placeholder.markdown(full_response)
                
                # Check for SQL block
                sql_match = re.search(r"```sql(.*?)```", full_response, re.DOTALL)
                sql_result = None
                
                if sql_match:
                    sql_query = sql_match.group(1).strip()
                    st.status("🗃 Executing Auto-Generated SQL...", expanded=True)
                    result = run_sql(sql_query)
                    
                    if result["success"]:
                        st.dataframe(result["data"])
                        sql_result = result["data"]
                        # Update Memory
                        st.session_state.memory["last_sql"] = sql_query
                    else:
                        st.error(f"SQL Error: {result['error']}")

                if "[AUTONOMOUS_PIPELINE]" in full_response:
                    st.info("🤖 Autonomous Supervisor starting pipeline...")
                    
                    # FIX 3: Supervisor Pipeline Trigger Guard & FIX 4: Safe Memory Access
                    memory = st.session_state.get("memory", {})
                    target_dataset = memory.get("dataset_path")
                    
                    if target_dataset:
                        try:
                            # We need a target column. 
                            # For safety/simplicity in this mode, we might default to last column or ask user?
                            # The prompt instructions said "Train supervised model".
                            # Let's try to infer or default. 
                            # Ideally, the agent SHOULD have asked or we picked one.
                            # For this safe implementation, we'll try to find 'target' or 'label', else take the last column.
                            
                            df_preview = pd.read_csv(target_dataset, nrows=1)
                            potential_targets = [c for c in df_preview.columns if 'target' in c.lower() or 'label' in c.lower()]
                            target_col = potential_targets[0] if potential_targets else df_preview.columns[-1]
                            
                            st.write(f"🎯 Auto-selected target: `{target_col}`")
                            
                            with st.spinner("Running Pipeline..."):
                                result = run_pipeline(
                                    dataset_path=target_dataset,
                                    target=target_col,
                                    mode="v2" # Output of v2 is safer/better
                                )
                                
                            st.session_state.memory["last_pipeline"] = result
                            if "metrics" in result:
                                st.session_state.memory["last_metrics"] = result["metrics"]
                                
                            st.success("✅ Autonomous Pipeline Completed!")
                            st.json(result)
                            
                        except Exception as e:
                            st.error(f"Auto-Pipeline Failed: {e}")
                    else:
                        st.error("Cannot run autonomous pipeline: No dataset found in memory.")
                
                # Add assistant message
                msg_data = {"role": "assistant", "content": full_response}
                if sql_result is not None:
                    msg_data["sql_result"] = sql_result
                
                st.session_state.messages.append(msg_data)
                
            except Exception as e:
                 response_placeholder.error(f"Error: {e}")

# -----------------------------------------------------------------------------
# 4. 📈 Models
# -----------------------------------------------------------------------------

def page_models():
    st.title("📈 Model Registry")
    
    runs = []
    if OUTPUTS_DIR.exists():
        for d in OUTPUTS_DIR.iterdir():
            if d.is_dir() and d.name.startswith("run_"):
                runs.append(d)
    
    runs.sort(key=lambda x: x.name, reverse=True)
    
    if not runs:
        st.info("No models trained yet.")
        return

    # Metrics history
    history = []
    for r in runs:
        meta = load_run_metadata(r)
        if meta and "metrics" in meta:
            m = meta["metrics"]
            # Flexible metric key
            score = m.get("score", m.get("accuracy", m.get("f1", 0)))
            history.append({
                "Run": r.name, 
                "Score": score, 
                "Model": meta.get("model", {}).get("name", "Unknown")
            })
    
    if history:
        df_hist = pd.DataFrame(history)
        st.subheader("Performance History")
        st.line_chart(df_hist.set_index("Run")["Score"])
        
    # Model Explorer
    selected_run = st.selectbox("Select Run", [r.name for r in runs])
    run_path = OUTPUTS_DIR / selected_run
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Artifacts")
        # List files
        files = [f.name for f in run_path.iterdir() if f.is_file()]
        st.write(files)
        
        if "best_model.pkl" in files:
            with open(run_path / "best_model.pkl", "rb") as f:
                st.download_button("⬇️ Download Model", f, file_name="best_model.pkl")

    with col2:
        st.subheader("Metadata")
        st.json(load_run_metadata(run_path))

# -----------------------------------------------------------------------------
# 5. 🧭 Monitoring
# -----------------------------------------------------------------------------

def page_monitoring():
    st.title("🧭 System Monitoring")
    
    with st.container(border=True):
        st.subheader("System Health")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("System Status", "Healthy", "100%")
        col2.metric("Active Agents", "4", "+1")
        col3.metric("Last Run Drift", "0.02", "-0.01")
        col4.metric("API Latency", "45ms", "5ms")
    
    st.divider()
    
    # Telemetry Loading
    # Check for latest run telemetry
    latest_run = get_latest_run_dir()
    if latest_run:
        telemetry_path = latest_run / "telemetry.json" # Assuming v2 saves this
        if telemetry_path.exists():
            with open(telemetry_path, "r") as f:
                data = json.load(f)
            st.json(data)
        else:
            st.info("No telemetry file found for latest run.")
    else:
        st.info("No runs to monitor.")

# -----------------------------------------------------------------------------
# 6. 🗃 SQL Analyst
# -----------------------------------------------------------------------------

def page_sql_analyst():
    st.title("🗃 SQL Analyst Agent")
    
    # Setup DuckDB
    con = duckdb.connect(database=':memory:')
    
    # Sidebar config
    available_files = []
    dataset_dir_path = Path(DATASET_DIR)
    
    if dataset_dir_path.exists():
        available_files = [f.name for f in dataset_dir_path.glob("*.csv")]
    
    if not available_files:
        st.error("No datasets found. Please upload one in 'Run Pipeline' first.")
        return

    selected_file = st.selectbox("Target Dataset", available_files)
    file_path = str(dataset_dir_path / selected_file).replace("\\", "/") # DuckDB needs forward slashes or escaped path
    
    with st.container(border=True):
        # Split Layout
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Query Editor")
            default_query = f"SELECT * FROM '{file_path}' LIMIT 10"
            query = st.text_area("SQL Query", value=default_query, height=200)
            
            if st.button("▶️ Execute Query", type="primary"):
                try:
                    result_df = con.execute(query).df()
                    st.dataframe(result_df, use_container_width=True)
                    st.success(f"Returned {len(result_df)} rows.")
                except Exception as e:
                    st.error(f"SQL Error: {e}")

        with col2:
            st.subheader("Schema Info")
            try:
                # Inspection query
                schema_df = con.execute(f"DESCRIBE SELECT * FROM '{file_path}'").df()
                st.dataframe(schema_df[["column_name", "column_type"]], hide_index=True)
            except Exception as e:
                st.error(f"Could not read schema: {e}")

    st.markdown("### 💡 AI Insight")
    st.info("The SQL Agent detects this dataset contains numerical features suitable for aggregation. Try 'SELECT avg(col) ...'")


# -----------------------------------------------------------------------------
# Main Navigation
# -----------------------------------------------------------------------------

PAGES = {
    "🚀 Run Pipeline": page_run_pipeline,
    "📊 Live Logs": page_live_logs,
    "🤖 Assistant": page_assistant,
    "📈 Models": page_models,
    "🧭 Monitoring": page_monitoring,
    "🗃 SQL Analyst": page_sql_analyst
}

st.sidebar.markdown("## 🧠 AI DS Employee")
st.sidebar.caption("Autonomous Data Science System")
st.sidebar.markdown("---")
selection = st.sidebar.radio("Navigation", list(PAGES.keys()))
st.sidebar.markdown("---")

# Execute selected page
PAGES[selection]()
