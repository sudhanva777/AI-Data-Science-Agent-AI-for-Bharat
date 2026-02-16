"""
AI Data Science Employee - Streamlit Dashboard

Production-quality dashboard for the metadata-driven AutoML system.
Read-only interaction with pipeline outputs.

Pages:
    1. Run Pipeline - Upload CSV, trigger training
    2. View Results - Browse runs, metrics, plots
    3. Inference - Make predictions via API

Usage:
    streamlit run dashboard/app.py
"""

import streamlit as st
import json
import subprocess
import sys
import requests
from pathlib import Path
from datetime import datetime
import pandas as pd
import time

# =============================================================================
# Configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATASETS_DIR = PROJECT_ROOT / "datasets"
PIPELINE_SCRIPT = PROJECT_ROOT / "main_pipeline_integrated.py"
API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="AI DS Employee Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# Utility Functions
# =============================================================================

def get_all_runs():
    """Get all run directories sorted by date (newest first)."""
    if not OUTPUTS_DIR.exists():
        return []
    
    runs = []
    for run_dir in OUTPUTS_DIR.iterdir():
        if run_dir.is_dir() and run_dir.name.startswith("run_"):
            metadata_path = run_dir / "run_metadata.json"
            if metadata_path.exists():
                try:
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    runs.append({
                        "run_id": run_dir.name,
                        "path": run_dir,
                        "metadata": metadata
                    })
                except Exception:
                    pass
    
    # Sort by timestamp (newest first)
    runs.sort(key=lambda x: x["metadata"].get("timestamp", ""), reverse=True)
    return runs


def load_run_metadata(run_path: Path) -> dict:
    """Load metadata from a run directory."""
    metadata_path = run_path / "run_metadata.json"
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            return json.load(f)
    return {}


def get_run_plots(run_path: Path) -> list:
    """Get all plot files from a run."""
    plots_dir = run_path / "plots"
    if not plots_dir.exists():
        return []
    return list(plots_dir.glob("*.png"))


# =============================================================================
# Page: Run Pipeline
# =============================================================================

def page_run_pipeline():
    st.header("🚀 Run Pipeline")
    st.markdown("Upload a dataset and trigger the ML pipeline.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # File upload
        uploaded_file = st.file_uploader(
            "Upload CSV Dataset",
            type=["csv"],
            help="Upload a CSV file to train a model"
        )
        
        if uploaded_file:
            # Preview data
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"✓ Loaded {len(df)} rows × {len(df.columns)} columns")
                
                with st.expander("Preview Data", expanded=False):
                    st.dataframe(df.head(10), use_container_width=True)
                
                # Target column selection
                target_col = st.selectbox(
                    "Select Target Column",
                    options=df.columns.tolist(),
                    help="Choose the column to predict"
                )
                
                # Reset file position
                uploaded_file.seek(0)
                
            except Exception as e:
                st.error(f"Error reading file: {e}")
                return
    
    with col2:
        st.markdown("### Pipeline Options")

        # ── Mode Selector (v1/v2 co-existence) ──
        exec_mode = st.radio(
            "Execution Mode",
            options=["v1 (Legacy)", "v2 (Supervised)"],
            help="v1: Direct pipeline execution. v2: Supervised orchestration with safety guards, telemetry, and confidence validation.",
            index=0,
        )
        mode = "v1" if "v1" in exec_mode else "v2"

        if mode == "v2":
            st.info("🛡️ v2 mode: IntentParser → ConfidenceValidator → SupervisorRouter")

        use_rl = st.checkbox("Use RL Optimization", value=True, disabled=(mode == "v2"))
        
        st.markdown("---")
        
        # Run button
        if uploaded_file and st.button("▶️ Run Pipeline", type="primary", use_container_width=True):
            # Save uploaded file
            DATASETS_DIR.mkdir(exist_ok=True)
            temp_path = DATASETS_DIR / f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            
            with open(temp_path, 'wb') as f:
                f.write(uploaded_file.getvalue())
            
            st.info(f"🔄 Starting pipeline (mode={mode})...")
            
            with st.spinner("Training in progress..."):
                try:
                    if mode == "v1":
                        # ── v1: Legacy subprocess execution ──
                        cmd = [
                            sys.executable,
                            str(PIPELINE_SCRIPT),
                            str(temp_path),
                            "--target", target_col,
                            "--output", str(OUTPUTS_DIR)
                        ]
                        
                        if not use_rl:
                            cmd.append("--no-rl")
                        
                        result = subprocess.run(
                            cmd,
                            capture_output=True,
                            text=True,
                            timeout=300
                        )
                        
                        if result.returncode == 0:
                            st.success("✅ Pipeline completed successfully!")
                            
                            run_dir_line = [
                                line for line in result.stdout.splitlines()
                                if "run_" in line and ("Output" in line or "output" in line)
                            ]
                            if run_dir_line:
                                st.info(f"📁 {run_dir_line[-1].strip()}")
                            
                            with st.expander("Pipeline Output", expanded=True):
                                st.code(result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
                            
                            st.balloons()
                        else:
                            st.error("❌ Pipeline failed")
                            with st.expander("Error Details"):
                                st.code(result.stderr)

                    elif mode == "v2":
                        # ── v2: Supervised execution via pipeline_router ──
                        sys.path.insert(0, str(PROJECT_ROOT))
                        from pipeline_router import run_pipeline

                        result = run_pipeline(
                            data_path=str(temp_path),
                            target_column=target_col,
                            mode="v2",
                        )

                        status = result.get("status", "unknown")

                        if status == "clarification_needed":
                            st.warning("🤔 v2 needs clarification:")
                            for q in result.get("questions", []):
                                st.write(f"  • {q}")
                        elif status == "dataset_quality_too_low":
                            st.error("❌ Dataset quality too low for v2")
                            for c in result.get("concerns", []):
                                st.write(f"  ⚠️ {c}")
                        elif "error" in status:
                            st.error(f"❌ Pipeline failed: {status}")
                        else:
                            st.success(f"✅ v2 Pipeline completed! (status: {status})")
                            elapsed = result.get("elapsed_seconds", 0)
                            st.metric("Elapsed Time", f"{elapsed:.1f}s")

                            with st.expander("Execution Details", expanded=True):
                                st.json(result)

                            # Show telemetry summary
                            telemetry = result.get("telemetry", {})
                            if telemetry:
                                st.markdown("### 📊 Telemetry")
                                st.json(telemetry)

                            st.balloons()

                except subprocess.TimeoutExpired:
                    st.error("⏱️ Pipeline timed out (5 min limit)")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
                    with st.expander("Traceback"):
                        import traceback
                        st.code(traceback.format_exc())


# =============================================================================
# Page: View Results
# =============================================================================

def page_view_results():
    st.header("📊 View Results")
    
    runs = get_all_runs()
    
    if not runs:
        st.warning("No runs found. Run the pipeline first.")
        return
    
    # Run selector
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### Runs")
        
        for i, run in enumerate(runs):
            metadata = run["metadata"]
            model_name = metadata.get("model", {}).get("name", "Unknown")
            score = metadata.get("metrics", {}).get("score", 0)
            timestamp = metadata.get("timestamp", "")[:10]
            
            label = f"**{run['run_id']}**\n\n{model_name} | {score:.3f}"
            
            if st.button(
                f"📁 {run['run_id'][:20]}...",
                key=f"run_{i}",
                use_container_width=True
            ):
                st.session_state.selected_run = run
    
    # Default selection
    if "selected_run" not in st.session_state and runs:
        st.session_state.selected_run = runs[0]
    
    with col2:
        if "selected_run" in st.session_state:
            run = st.session_state.selected_run
            metadata = run["metadata"]
            
            # Header
            st.markdown(f"### {run['run_id']}")
            st.caption(f"Timestamp: {metadata.get('timestamp', 'N/A')}")
            
            # Metrics
            st.markdown("#### 📈 Metrics")
            metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
            
            with metrics_col1:
                score = metadata.get("metrics", {}).get("score", 0)
                st.metric("Score", f"{score:.4f}")
            
            with metrics_col2:
                model_name = metadata.get("model", {}).get("name", "N/A")
                st.metric("Model", model_name)
            
            with metrics_col3:
                timing = metadata.get("timing", {}).get("total_seconds", 0)
                st.metric("Time", f"{timing:.1f}s")
            
            # Details tabs
            tab1, tab2, tab3 = st.tabs(["📋 Details", "🖼️ Plots", "📄 Raw Metadata"])
            
            with tab1:
                col_a, col_b = st.columns(2)
                
                with col_a:
                    st.markdown("**Data**")
                    data_info = metadata.get("data", {})
                    st.write(f"- Source: `{Path(data_info.get('source_path', 'N/A')).name}`")
                    st.write(f"- Target: `{data_info.get('target_column', 'N/A')}`")
                    st.write(f"- Samples: {data_info.get('n_samples', 'N/A')}")
                    st.write(f"- Features: {data_info.get('n_features', 'N/A')}")
                
                with col_b:
                    st.markdown("**Preprocessing**")
                    prep = metadata.get("preprocessing", {})
                    st.write(f"- Features Created: {prep.get('features_created', 0)}")
                    st.write(f"- Features Selected: {prep.get('features_selected', 0)}")
                    
                    text_feat = prep.get("text_features", {})
                    if text_feat.get("enabled"):
                        st.write(f"- TF-IDF: ✓ ({text_feat.get('total_features', 0)} features)")
            
            with tab2:
                plots = get_run_plots(run["path"])
                
                if plots:
                    # Display plots in grid
                    cols = st.columns(2)
                    for i, plot_path in enumerate(plots):
                        with cols[i % 2]:
                            st.image(str(plot_path), caption=plot_path.stem)
                else:
                    st.info("No plots available. Run generate_plots.py to create visualizations.")
                    
                    if st.button("Generate Plots"):
                        with st.spinner("Generating plots..."):
                            result = subprocess.run(
                                [sys.executable, str(PROJECT_ROOT / "generate_plots.py"), 
                                 "--run", str(run["path"])],
                                capture_output=True,
                                text=True
                            )
                            if result.returncode == 0:
                                st.success("Plots generated!")
                                st.rerun()
                            else:
                                st.error(f"Failed: {result.stderr}")
            
            with tab3:
                st.json(metadata)


# =============================================================================
# Page: Inference
# =============================================================================

def page_inference():
    """
    Inference page - accepts RAW input features.
    
    WHY RAW INPUTS?: The API now uses InferenceBundle which applies
    the SAME preprocessing as training. Users provide raw data,
    just like they would for training.
    """
    st.header("🎯 Inference")
    st.markdown("Make predictions using the trained model. **Provide raw input values** - preprocessing is applied automatically.")
    
    # Check API health
    api_status = check_api_health()
    
    if not api_status["healthy"]:
        st.error(f"❌ API not available at {API_URL}")
        st.info("Start the API server: `python api_server.py`")
        return
    
    st.success(f"✓ API connected | Model: {api_status.get('model_name', 'Unknown')}")
    
    # Get raw columns from latest run metadata
    runs = get_all_runs()
    raw_cols = []
    target_col = ""
    if runs:
        data_info = runs[0]["metadata"].get("data", {})
        # Use raw_columns if available (production), fallback to feature_columns (legacy)
        raw_cols = data_info.get("raw_columns", data_info.get("feature_columns", []))
        target_col = data_info.get("target_column", "")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Input Features (Raw)")
        
        if raw_cols:
            st.caption(f"Expecting {len(raw_cols)} columns from training data (excluding target: `{target_col}`)")
            
            # Show schema info
            with st.expander("📋 Expected Schema", expanded=False):
                st.write("The following columns are expected:")
                st.code("\n".join(raw_cols[:20]) + ("\n..." if len(raw_cols) > 20 else ""))
            
            # Input mode selection
            input_mode = st.radio(
                "Input Mode",
                ["Form (sample columns)", "JSON (all columns)"],
                horizontal=True
            )
            
            features = {}
            
            if input_mode == "Form (sample columns)":
                st.caption("Enter values for sample columns:")
                # Show first 8 columns for quick input
                for col in raw_cols[:8]:
                    features[col] = st.text_input(
                        col,
                        value="",
                        key=f"raw_{col}",
                        help=f"Enter value for {col}"
                    )
                
                if len(raw_cols) > 8:
                    st.warning(f"⚠️ {len(raw_cols) - 8} more columns expected. Use JSON mode for complete input.")
            else:
                # JSON input for all columns
                sample_json = {col: "" for col in raw_cols[:5]}
                json_input = st.text_area(
                    "Features (JSON)",
                    value=json.dumps(sample_json, indent=2),
                    height=200,
                    help="Enter all raw feature values as JSON"
                )
                try:
                    features = json.loads(json_input)
                except json.JSONDecodeError:
                    st.error("Invalid JSON")
                    features = {}
        else:
            st.warning("No schema found. Enter features as JSON:")
            json_input = st.text_area(
                "Features (JSON)",
                value='{"column1": "value1", "column2": 123}',
                height=150
            )
            try:
                features = json.loads(json_input)
            except json.JSONDecodeError:
                st.error("Invalid JSON")
                features = {}
        
        # Predict button
        if st.button("🔮 Predict", type="primary", use_container_width=True):
            if features:
                # Clean empty string values
                clean_features = {k: v for k, v in features.items() if v != ""}
                
                if not clean_features:
                    st.error("Please provide at least one feature value")
                else:
                    with st.spinner("Making prediction..."):
                        result = make_prediction(clean_features)
                        st.session_state.prediction_result = result
    
    with col2:
        st.markdown("### Prediction Result")
        
        if "prediction_result" in st.session_state:
            result = st.session_state.prediction_result
            
            if result.get("success"):
                st.success("Prediction successful!")
                
                # Display prediction
                pred = result.get("prediction")
                st.metric("Prediction", pred)
                
                # Display probabilities if available
                probs = result.get("probability")
                if probs:
                    st.markdown("**Probabilities:**")
                    prob_df = pd.DataFrame({
                        "Class": [f"Class {i}" for i in range(len(probs))],
                        "Probability": probs
                    })
                    st.bar_chart(prob_df.set_index("Class"))
                
                st.caption(f"Model: {result.get('model_name', 'N/A')}")
            else:
                st.error(f"Prediction failed: {result.get('error', 'Unknown error')}")


def check_api_health():
    """Check if the API is healthy."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        if response.ok:
            data = response.json()
            return {
                "healthy": True,
                "model_loaded": data.get("components", {}).get("model_loaded", False),
                "model_name": "Loaded"
            }
    except Exception:
        pass
    return {"healthy": False}


def make_prediction(features: dict):
    """Make a prediction via the API."""
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json={"features": features},
            timeout=10
        )
        
        if response.ok:
            data = response.json()
            return {
                "success": True,
                "prediction": data.get("prediction"),
                "probability": data.get("probability"),
                "model_name": data.get("model_name")
            }
        else:
            return {
                "success": False,
                "error": response.json().get("detail", response.text)
            }
    except Exception as e:
        return {"success": False, "error": str(e)}


# =============================================================================
# Main App
# =============================================================================

def main():
    # Sidebar navigation
    st.sidebar.title("🤖 AI DS Employee")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigation",
        ["🚀 Run Pipeline", "📊 View Results", "🎯 Inference"],
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Outputs: {OUTPUTS_DIR}")
    
    # Page routing
    if page == "🚀 Run Pipeline":
        page_run_pipeline()
    elif page == "📊 View Results":
        page_view_results()
    elif page == "🎯 Inference":
        page_inference()


if __name__ == "__main__":
    main()
