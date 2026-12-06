"""Check a fused MLX folder and write an upload-ready model card. Never uploads."""
import argparse
import json
from pathlib import Path
import re


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--base-model", required=True, help="owner/model identifier for the exact base")
    p.add_argument("--revision", required=True, help="40-character base model commit SHA")
    p.add_argument("--license", required=True, help="Verify redistribution terms first, e.g. apache-2.0")
    p.add_argument("--stats-report", type=Path, help="backtest JSON for documenting actual results")
    a = p.parse_args()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", a.base_model) or not re.fullmatch(r"[a-fA-F0-9]{40}", a.revision):
        p.error("supply a Hub owner/model ID and 40-character base commit SHA")
    if not re.fullmatch(r"[a-z0-9.-]+", a.license):
        p.error("use a Hugging Face license identifier")
    path = a.model_dir
    try:
        json.loads((path / "config.json").read_text(encoding="utf-8"))
        tok = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
        if not (tok.get("chat_template") or (path / "chat_template.jinja").is_file()):
            p.error("the fused model is missing a chat template")
        if not any((path / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "vocab.json")):
            p.error("tokenizer vocabulary files not found")
        shards = list(path.glob("*.safetensors"))
        if not shards or all(f.name == "adapters.safetensors" for f in shards):
            p.error("standalone model weights not found; run mlx_lm.fuse")
        index = path / "model.safetensors.index.json"
        if index.exists():
            names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            if names - {f.name for f in shards}:
                p.error("one or more weight shards referenced by the index are missing")
        evidence = "No digit-ranker backtest was attached to this model card."
        if a.stats_report:
            r = json.loads(a.stats_report.read_text(encoding="utf-8"))
            lines = []
            for group, details in r["segments"].items():
                mode = details["selected_on_validation"]
                test = details["test"]
                lines.append(f"- {group}: validation choice **{mode}**; test per-digit log loss "
                             f"{test[mode]['digit_log_loss']:.6f} vs. "
                             f"{test['uniform']['digit_log_loss']:.6f} uniform.")
            evidence = "\n".join(lines)
        card = f"""---
library_name: mlx
pipeline_tag: text-generation
base_model: {a.base_model}
license: {a.license}
tags:
- mlx
- qlora
- conversational
---

# Idaho Draw History Chat

MLX-format chat model for explaining verified Idaho Pick 3 and Pick 4 draw data.
Base revision: `{a.revision}`. Fine-tuning uses date-separated chat examples
derived from historical draws. Statistical rankings are computed by a separate
local engine; model text is not an official result or a reliable prediction.

## Load

Install MLX-LM on a compatible computer and run
`mlx_lm.chat --model YOUR_ACCOUNT/YOUR_REPO`. For live history or rankings, pass
verified data from the companion engine in the conversation. The Hub repository
stores files; it does not start an inference service or fetch draws.

## Historical ranker evaluation

{evidence}

These numbers evaluate the separate statistical ranker, not the chat model.
Evaluate the chat model on held-out conversations for data fidelity and
instruction following before sharing it.

## Data and limits

Historical sources: [Pick 3](https://www.idaholottery.com/drawgame/history/pick-3)
and [Pick 4](https://www.idaholottery.com/drawgame/history/pick-4). Conflicting
date/draw rows are withheld. Historical patterns do not change the odds of an
independent fair draw. The model can make mistakes; trust official results,
not generated numbers. No training data or credentials should be in this repo.
Keep any base-model notices required by its license.
"""
        card_path = path / "README.md"
        if card_path.exists():
            prev = card_path.read_text(encoding="utf-8")
            if not (path / "BASE_MODEL_README.md").exists():
                (path / "BASE_MODEL_README.md").write_text(prev, encoding="utf-8")
        card_path.write_text(card, encoding="utf-8")
        print(f"Model folder checked and model card written: {card_path}")
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
