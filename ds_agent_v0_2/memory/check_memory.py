from ds_agent_v0_2.memory.memory_manager import MemoryManager

memory = MemoryManager()
history = memory.get_analysis_history(limit=5)

print("📚 Stored Analyses:")
for i, summary in enumerate(history, 1):
    print(f"\n{i}. {summary}")

scores = memory.get_recent_scores()
print(f"\n📊 Recent Scores: {scores}")