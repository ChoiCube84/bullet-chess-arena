import re

def local_llm_parse(text, legal_moves):
    thought = text
    move_uci = None
    # LocalLLMAgent regex
    match = re.search(
        r"Action:\s*(?:\*\*)?([a-zA-Z0-9\-\+#]+)(?:\*\*)?", text, re.IGNORECASE
    )
    candidate_move = None
    if match:
        candidate_move = match.group(1).strip()
        thought = text[: match.start()].strip()
    else:
        words = text.split()
        if words:
            candidate_move = words[-1].strip(".,*`'\"")
            thought = text
    
    if candidate_move:
        clean_candidate = (
            candidate_move.replace("-", "")
            .replace(" ", "")
            .replace("x", "")
            .replace("+", "")
            .replace("#", "")
        )
        if clean_candidate.lower() in legal_moves:
            move_uci = clean_candidate.lower()
        else:
            # Simplified fallback for reproduction
            if candidate_move.lower() == "nc3" and "b1c3" in legal_moves:
                move_uci = "b1c3"
            elif candidate_move.lower() == "o-o" and "e1g1" in legal_moves:
                move_uci = "e1g1"
            else:
                move_uci = None
    return thought, move_uci

def vlm_parse(text, legal_moves):
    thought = text
    move_uci = None
    # VLMAgent regex
    match = re.search(
        r"Action:\s*([a-h][1-8][\s-]?[a-h][1-8][qrbn]?)", text, re.IGNORECASE
    )
    if match:
        raw_move = match.group(1).lower()
        move_uci = raw_move.replace("-", "").replace(" ", "")
        thought = text[: match.start()].strip()
    
    if move_uci not in legal_moves:
        move_uci = None
        
    return thought, move_uci

# Test cases
legal_moves = ["e2e4", "e7e8q", "e1g1", "b1c3"]

test_cases = [
    "Action: e2e4",
    "Action: e2-e4",
    "Action: e2 e4",
    "Action: **e2e4**",
    "Action: e7e8q",
    "Action: e7e8=q",
    "Action: e7-e8=Q",
    "Action: O-O",
    "Action: e1g1",
    "Action: b1c3",
    "Action: Nc3",
    "e2e4",
    "I play e2e4.",
    "Action: e2e4.",
    "Action: e2e4!",
    "Action: e2 - e4",
    "Action: e7e8 q",
]

print(f"{'Input':<25} | {'LocalLLM':<10} | {'VLM':<10}")
print("-" * 50)
for tc in test_cases:
    l_thought, l_move = local_llm_parse(tc, legal_moves)
    v_thought, v_move = vlm_parse(tc, legal_moves)
    print(f"{tc:<25} | {str(l_move):<10} | {str(v_move):<10}")

