📊 AI Data Science Employee — Agentic Data Quality & Auto Cleaning System

An end-to-end modular AI system that automates:

• Data profiling
• Data quality validation
• Deterministic auto-cleaning
• Scoring & reporting
• Agent-based orchestration

Built as a production-style evolving pipeline.

🧠 Project Philosophy

✔ Deterministic logic for reliability (no hallucinations)
✔ LLMs only for explanation, not decision-making
✔ Full audit trail of cleaning actions
✔ Safe and conservative defaults
✔ Modular, versioned architecture

🏗️ Architecture Evolution
🔹 v0.1 — Data Profiler

Dataset structure analysis

Basic statistics

Schema understanding

🔹 v0.2 — Quality Gatekeeper

Missing values detection

Duplicates detection

Mixed types

Cardinality issues

Deterministic quality scoring

Verdict engine

🔹 v0.3 — Auto Remediation Agent

Safe automated cleaning

Duplicate removal

Missing value handling

Constant column removal

Mixed-type resolution

Cleaning reports

Before/after quality comparison

🚀 Key Features

✅ Automated data quality scoring
✅ Safe deterministic auto-cleaning
✅ Modular agent pipeline
✅ Transparent audit reports
✅ Stress-tested on synthetic dirty datasets

📈 Example Result

Dirty synthetic dataset:

Quality Score: 70.6/100 → 90.2/100 after auto-cleaning

Actions:

Dropped high-missing columns

Removed constant columns

Imputed missing values

Flagged risky features

Improved dataset readiness

▶️ How to Run (v0.3)
cd ds_agent_v0.3
python test_v03_pipeline.py

🔮 Future Roadmap

v0.4 Automated EDA Agent

Outlier detection & remediation

Data drift monitoring

Schema enforcement

📌 Tech Stack

Python, Pandas, Modular Architecture, Agentic Pipelines