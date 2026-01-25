from mem0 import MemoryClient
from dotenv import load_dotenv
import os

load_dotenv()

client = MemoryClient(
    api_key=os.getenv("MEM0_API_KEY")
)

query = "What AI project am I working on?"

filters = {
    "OR": [
        {"user_id": "sudhanva"}
    ]
}

results = client.search(
    query,
    version="v2",
    filters=filters
)

print(results)
