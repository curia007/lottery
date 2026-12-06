"""Check that formatted conversations fit the chosen model's training budget."""
import argparse
import json
from pathlib import Path

from prepare import messages_from


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--max-seq-length", required=True, type=int)
    a = p.parse_args()
    if a.max_seq_length < 2:
        p.error("--max-seq-length must be at least 2")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=False)
    problems = []
    for split in ("train", "valid", "test"):
        path = a.data / f"{split}.jsonl"
        lengths = []
        with path.open(encoding="utf-8") as dataset:
            for number, line in enumerate(dataset, 1):
                if not line.strip():
                    continue
                messages = messages_from(json.loads(line))
                tokens = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
                prompt = tokenizer.apply_chat_template(
                    messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False)
                lengths.append(len(tokens))
                if len(tokens) > a.max_seq_length or len(tokens) <= len(prompt):
                    problems.append(f"{path.name}:{number}: full={len(tokens)}, prompt={len(prompt)}")
        if not lengths:
            p.exit(1, f"{path}: empty split\n")
        print(f"{split}: {len(lengths)} examples, max {max(lengths)} tokens")
    if problems:
        p.exit(1, f"{len(problems)} rows over budget or without a completion:\n"
               + "\n".join(problems[:10]) + "\n")


if __name__ == "__main__":
    main()
