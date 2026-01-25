🤖 AI Data Science Employee
Agentic Data Quality Validation & Auto-Cleaning System

An end-to-end modular AI system that automates:

✅ Data profiling
✅ Data quality validation & scoring
✅ Deterministic auto-cleaning
✅ Transparent cleaning reports
✅ Agent-based pipeline orchestration

Built with a production-style, versioned architecture.

🚀 Project Overview

AI Data Science Employee simulates a real-world data reliability engineer by:

• Detecting data quality issues
• Scoring dataset readiness
• Automatically remediating safe issues
• Re-analyzing cleaned data
• Producing full audit trails

The system evolves through multiple versions:

v0.1 → Data Profiler
v0.2 → Quality Gatekeeper
v0.3 → Auto Remediation Agent

🏗️ Architecture Evolution
🔹 v0.1 — Data Profiler

Dataset shape & schema analysis

Summary statistics

Structural understanding

🔹 v0.2 — Quality Gatekeeper

Missing value detection

Duplicate detection

Mixed-type columns

Cardinality issues

Likely identifier detection

Deterministic quality scoring

Verdict engine

🔹 v0.3 — Auto Remediation Agent

Safe automated cleaning

Duplicate row removal

High-missing column dropping

Constant column removal

Missing value imputation

Mixed-type resolution

Cleaning action reports

Before/after quality comparison

📊 Example Result (Stress Test)

Synthetic dirty dataset:

Before cleaning:
Quality Score → 70.6 / 100 ❌ Not Analysis-Ready

After auto-cleaning:
Quality Score → 90.2 / 100 ✅ Analysis-Ready

Actions Performed:

Dropped high-missing columns

Removed constant columns

Imputed missing values

Flagged risky features

Excluded identifier columns

▶️ How to Run (v0.3)
cd ds_agent_v0.3
python test_v03_pipeline.py

🧠 Design Principles

✔ Deterministic logic (no hallucinations)
✔ LLMs only for explanations, not decisions
✔ Safe conservative cleaning
✔ Full audit trail
✔ Modular & extensible architecture

🔮 Future Roadmap

v0.4 Automated EDA Agent

Outlier detection & remediation

Schema enforcement

Data drift monitoring

API-based pipeline

🛠 Tech Stack

Python

Pandas

Modular Agent Architecture

Deterministic Rule Engine

📌 Why This Project Matters

This system reflects real-world data platform practices used in:

• ML pipelines
• Data reliability engineering
• Automated data quality tools

It demonstrates strong skills in:

✔ Data engineering
✔ System design
✔ Automation
✔ Applied AI architecture
