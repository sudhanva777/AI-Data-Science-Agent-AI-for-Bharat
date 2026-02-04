import os
import sys
import subprocess
import traceback
from pathlib import Path

# Add project root to path for shared imports
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ollama
from shared.mem0_config import get_memory

def section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

results = {}

# -----------------------------
# TEST 1 — Data Science Stack
# -----------------------------

def test_ds_stack():
    section("TEST 1: Python Data Science Stack")

    try:
        import numpy, pandas, scipy, sklearn, statsmodels, matplotlib

        print("numpy:", numpy.__version__)
        print("pandas:", pandas.__version__)
        print("scipy:", scipy.__version__)
        print("sklearn:", sklearn.__version__)
        print("statsmodels:", statsmodels.__version__)
        print("matplotlib:", matplotlib.__version__)

        print("OK DS stack OK")
        results["DS_STACK"] = "PASS"

    except Exception:
        traceback.print_exc()
        results["DS_STACK"] = "FAIL"


# -----------------------------
# TEST 2 — Ollama LLM
# -----------------------------

def test_ollama():
    section("TEST 2: Ollama LLM Connection")

    try:
        res = ollama.chat(
            model="llama3",
            messages=[{"role": "user", "content": "Reply only: Ollama working"}]
        )

        reply = res["message"]["content"]
        print("LLM reply:", reply)

        if "working" in reply.lower():
            print("OK Ollama OK")
            results["OLLAMA"] = "PASS"
        else:
            print("WARN Unexpected LLM reply")
            results["OLLAMA"] = "PARTIAL"

    except Exception:
        traceback.print_exc()
        results["OLLAMA"] = "FAIL"


# -----------------------------
# TEST 3 — Memory System (Local Ollama)
# -----------------------------

def test_memory():
    section("TEST 3: Memory System (mem0 + Ollama)")

    try:
        # Use shared config - fully local, no OpenAI
        mem = get_memory()

        mem.add(
            "Memory system is operational and connected",
            user_id="health_check"
        )

        res = mem.search(
            "operational",
            user_id="health_check"
        )

        print("Memory search output:")
        print(res)

        if res:
            print("OK Memory system OK")
            results["MEMORY"] = "PASS"
        else:
            print("WARN Memory empty but no error")
            results["MEMORY"] = "PARTIAL"

    except Exception as e:
        error_msg = str(e)
        if "ollama" in error_msg.lower() or "connection" in error_msg.lower():
            print("WARN Ollama not running - start with: ollama serve")
            results["MEMORY"] = "FAIL (Ollama)"
        else:
            traceback.print_exc()
            results["MEMORY"] = "FAIL"


# -----------------------------
# TEST 4 — Find and Run Pipeline
# -----------------------------

def find_pipeline_file():
    possible = [
        "main.py",
        "run_pipeline.py",
        "unified_pipeline.py",
        "pipeline_runner.py"
    ]

    for f in possible:
        if os.path.exists(f):
            return f

    return None


def test_pipeline():
    section("TEST 4: AI Data Science Employee Pipeline")

    try:
        pipeline_file = find_pipeline_file()

        if not pipeline_file:
            print("❌ No pipeline file found")
            results["PIPELINE"] = "FAIL"
            return

        print(f"Running pipeline: {pipeline_file}")

        # IMPORTANT: force venv python
        proc = subprocess.run(
            [sys.executable, pipeline_file],
            capture_output=True,
            text=True
        )

        print(proc.stdout)

        if proc.returncode == 0:
            print("✅ Pipeline executed successfully")
            results["PIPELINE"] = "PASS"
        else:
            print("⚠ Pipeline returned non-zero code")
            print(proc.stderr)
            results["PIPELINE"] = "PARTIAL"

    except Exception as e:
        traceback.print_exc()
        results["PIPELINE"] = "FAIL"


# -----------------------------
# FINAL REPORT
# -----------------------------

def final_report():
    section("FINAL SYSTEM HEALTH REPORT")

    for k, v in results.items():
        print(f"{k:<12}: {v}")

    if all(v == "PASS" for v in results.values()):
        print("\n🎉 SYSTEM 101% HEALTHY — EVERYTHING WORKING PERFECTLY")
    else:
        print("\n⚠ SOME COMPONENTS NEED ATTENTION")


# -----------------------------
# RUN ALL TESTS
# -----------------------------

if __name__ == "__main__":
    test_ds_stack()
    test_ollama()
    test_memory()
    test_pipeline()
    final_report()
