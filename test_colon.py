import re

def local_llm_parse(text):
    match = re.search(r"Action:\s*(?:\*\*)?([a-zA-Z0-9\-\+#]+)(?:\*\*)?", text, re.IGNORECASE)
    return match.group(1) if match else None

def postech_parse(text):
    match = re.search(r"Action[:\s]*([a-zA-Z0-9\-\+#]+)", text, re.IGNORECASE)
    return match.group(1) if match else None

print(f"Action e2e4 | Local: {local_llm_parse('Action e2e4')} | Postech: {postech_parse('Action e2e4')}")
