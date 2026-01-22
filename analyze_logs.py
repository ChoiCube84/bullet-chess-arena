import json
import os
import glob
from collections import Counter

files = glob.glob("match_*.json")
findings = {
    "rag_refusals": [],
    "hallucinations": [],
    "timeouts": [],
    "clock_issues": [],
    "parsing_failures": [],
}

for filepath in files:
    try:
        with open(filepath, "r") as f:
            data = json.load(f)
    except Exception as e:
        findings["parsing_failures"].append(f"{filepath}: {str(e)}")
        continue

    # data is a list of moves
    if not isinstance(data, list):
        # It might be that the file is empty or different structure, but based on example it is a list
        findings["parsing_failures"].append(f"{filepath}: Root is not a list")
        continue

    for move in data:
        agent = move.get("agent", "")
        thought = move.get("thought", "")
        action = move.get("action", "")
        time_rem = move.get("time_remaining", 0)

        # Check RAG Refusals
        if isinstance(thought, str) and "provided documents do not contain" in thought:
            findings["rag_refusals"].append(
                f"{filepath} (Move {move.get('move_number')}): {agent} refused RAG"
            )

        # Check Hallucinations
        # "Random choice" is a fallback for LLMs usually, unless it is a RandomBot.
        is_bot = "Random" in agent

        thought_lower = str(thought).lower() if thought else ""

        if not is_bot:
            if "random choice" in thought_lower or "fallback" in thought_lower:
                findings["hallucinations"].append(
                    f"{filepath} (Move {move.get('move_number')}): {agent} fallback/random choice"
                )

            # Check for invalid move declarations if they appear in logs
            if "invalid" in thought_lower or "illegal" in thought_lower:
                findings["hallucinations"].append(
                    f"{filepath} (Move {move.get('move_number')}): {agent} invalid move logged"
                )

        # Check API Timeouts
        if "timeout" in thought_lower:
            findings["timeouts"].append(
                f"{filepath} (Move {move.get('move_number')}): {agent} API timeout"
            )

        # Check Clock Issues
        # Simple check: time remaining shouldn't be negative unless flagged
        if isinstance(time_rem, (int, float)) and time_rem < 0:
            findings["clock_issues"].append(
                f"{filepath} (Move {move.get('move_number')}): {agent} negative time {time_rem}"
            )


print("--- SUMMARY STATS ---")
for category, items in findings.items():
    print(f"Category: {category} (Count: {len(items)})")

print("\n--- DETAILED FINDINGS ---")

# Print everything except hallucinations first
for category in ["rag_refusals", "timeouts", "clock_issues", "parsing_failures"]:
    items = findings[category]
    if items:
        print(f"\nCategory: {category}")
        for item in items:
            print(f"  - {item}")

# Print hallucinations summary
if findings["hallucinations"]:
    print(f"\nCategory: hallucinations (Total: {len(findings['hallucinations'])})")
    print("  (Showing first 20 examples)")
    for item in findings["hallucinations"][:20]:
        print(f"  - {item}")

    # Analyze which agents are hallucinating
    agent_counts = Counter()
    for item in findings["hallucinations"]:
        # Extract agent name roughly
        # Format: filepath (Move X): AGENT fallback...
        try:
            parts = item.split(": ")
            if len(parts) >= 2:
                agent_part = parts[1].split(" ")[0]
                agent_counts[agent_part] += 1
        except:
            pass

    print("\n  Hallucinations by Agent:")
    for agent, count in agent_counts.most_common():
        print(f"    - {agent}: {count}")
