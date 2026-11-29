import re
from idaho.pick3.pick3_llm_ticket_model import Pick3LLM, Pick3Tokenizer

model = Pick3LLM.from_pretrained("curia007/pick3_llm_model")
tokenizer = Pick3Tokenizer()

MAX_LEN = 128

def query(full_text: str):
    # Pull out day/night draws like "day 123" or "night: 4 5 6"
    draws = re.findall(r"(day|night)\D*(\d)\D*(\d)\D*(\d)", full_text, re.I)
    if not draws:
        raise ValueError("No Pick 3 draws found in the text")

    # Build the token sequence (adjust to match your training format)
    tokens = ["<BOS>"]
    for period, a, b, c in draws:
        tokens += [f"<{period.upper()}>", a, b, c, "<SEP>"]
    tokens.append("<PRED>")

    tokens = tokens[-MAX_LEN:]  # keep the most recent draws
    # ...encode with tokenizer and run generation here
