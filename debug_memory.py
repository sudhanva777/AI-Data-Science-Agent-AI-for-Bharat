
import sys
import traceback
from dotenv import load_dotenv
from mem0 import Memory

# Redirect stdout/stderr to file
log_file = open("debug_log.txt", "w", encoding="utf-8")
sys.stdout = log_file
sys.stderr = log_file

load_dotenv()

print("Testing Memory...")
try:
    mem = Memory()
    print("Memory initialized.")
    
    print("Adding memory...")
    mem.add(
        "Memory system is operational and connected",
        user_id="health_check"
    )
    print("Memory added.")

    print("Searching memory...")
    res = mem.search(
        "operational",
        user_id="health_check"
    )
    print(f"Result: {res}")

except Exception:
    traceback.print_exc()

finally:
    log_file.close()
