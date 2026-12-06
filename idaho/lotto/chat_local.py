"""Load the pinned base and trained LoRA weights for local chat."""
import argparse
import re
from pathlib import Path
import sys
from exact_base import BASE, REVISION, snapshot_download

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "tools"))
from inference import answer, open_model
from idaho import SYSTEM, NOTE

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--prompt", help="single prompt; omit for interactive chat")
p.add_argument("--base-dir", help="existing local copy of the pinned base")
p.add_argument("--adapter", default=str(root/"models/idaho_pick_lottos_v1"), help="local adapter directory")
args = p.parse_args()
base = args.base_dir or snapshot_download(repo_id=BASE, revision=REVISION)
model, tok = open_model(base, args.adapter)
messages = [{"role":"system","content":SYSTEM}]
while True:
    try:
        prompt = args.prompt if args.prompt is not None else input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if prompt == "/exit":
        break
    if args.prompt is None and prompt == "/reset":
        messages = messages[:1]
        continue
    if not prompt:
        if args.prompt is not None:
            p.error("provide a nonempty prompt")
        continue
    if re.search(r"\b(?:win(?:ning)? numbers?|odds|predict|due)\b", prompt, re.I):
        print(NOTE, flush=True)
        if args.prompt is not None:
            break
        continue
    pending = messages + [{"role":"user","content":prompt}]
    try:
        output = answer(model, tok, pending, max_tokens=128, limit=4096)
        if not output:
            raise ValueError("No text generated.")
    except ValueError as exc:
        if args.prompt is not None:
            p.exit(1, f"{exc}\n")
        print(exc)
        continue
    if re.search(r"(\d)\1{7,}", output):
        print("The experimental model produced a repetitive answer. Use the companion ranker or the official history for numbers.", flush=True)
        if args.prompt is not None:
            break
        continue
    print(output, flush=True)
    if args.prompt is not None:
        break
    messages = pending + [{"role":"assistant","content":output}]
