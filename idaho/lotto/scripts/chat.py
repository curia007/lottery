"""Try a model locally, with an optional adapter or a one-shot prompt."""
import argparse
from pathlib import Path

from inference import answer, open_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--prompt")
    p.add_argument("--system", default="You are a helpful technical assistant.")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--context-budget", type=int, default=4096)
    a = p.parse_args()
    if not 0 < a.max_tokens < a.context_budget:
        p.error("max tokens must be positive and lower than the context budget")
    model, tokenizer = open_model(a.model, a.adapter)
    start = [{"role": "system", "content": a.system}] if a.system else []
    messages = start[:]
    while True:
        try:
            prompt = a.prompt if a.prompt is not None else input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt == "/exit":
            break
        if prompt == "/reset" and a.prompt is None:
            messages = start[:]
            continue
        if not prompt:
            if a.prompt is not None:
                p.error("prompt cannot be empty")
            continue
        pending = messages + [{"role": "user", "content": prompt}]
        try:
            response = answer(model, tokenizer, pending, a.max_tokens, limit=a.context_budget)
            if not response:
                raise ValueError("The model did not generate a response.")
        except ValueError as exc:
            if a.prompt is not None:
                p.exit(1, f"{exc}\n")
            print(exc)
            continue
        print(response if a.prompt is not None else f"Model: {response}")
        if a.prompt is not None:
            break
        messages = pending + [{"role": "assistant", "content": response}]


if __name__ == "__main__":
    main()
