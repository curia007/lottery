"""Save identical-prompt generations for a base, adapter, or fused model."""
import argparse
import json
from pathlib import Path

from inference import answer, open_model
from prepare import messages_from


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--test", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--exact", action="store_true", help="score only tasks with one canonical answer")
    a = p.parse_args()
    if a.max_tokens < 1:
        p.error("--max-tokens must be positive")
    rows = [messages_from(json.loads(line)) for line in
            a.test.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        p.error("test dataset is empty")
    if a.out.exists():
        p.error("--out must be a new file")
    model, tokenizer = open_model(a.model, a.adapter)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    hits = 0
    with a.out.open("x", encoding="utf-8") as output:
        for i, messages in enumerate(rows, 1):
            prompt, expected = messages[:-1], messages[-1]["content"]
            actual = answer(model, tokenizer, prompt, a.max_tokens)
            record = dict(id=i, messages=prompt, expected=expected, actual=actual)
            if a.exact:
                record["match"] = actual == expected
                hits += record["match"]
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} responses to {a.out}")
    if a.exact:
        print(f"Exact matches: {hits}/{len(rows)}")


if __name__ == "__main__":
    main()
