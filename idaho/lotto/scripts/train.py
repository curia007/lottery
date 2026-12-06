"""Run MLX-LM LoRA training with conservative defaults and saved run metadata."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="local model snapshot path or Hub ID")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--adapter", required=True, type=Path, help="new output directory")
    p.add_argument("--iters", type=positive, default=300)
    p.add_argument("--layers", type=positive, default=8)
    p.add_argument("--max-seq-length", type=positive, default=1024)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--eval-every", type=positive, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-all-tokens", action="store_true")
    a = p.parse_args()
    if not 0 < a.lr < 1:
        p.error("--lr must be between 0 and 1")
    for split in ("train", "valid", "test"):
        path = a.data / f"{split}.jsonl"
        if not path.is_file() or not path.stat().st_size:
            p.error(f"missing or empty split: {path}")
    if a.adapter.exists():
        p.error(f"choose a new adapter directory: {a.adapter}")
    # Use this project's environment rather than an unrelated global CLI.
    cli = shutil.which("mlx_lm.lora")
    if not cli:
        p.error("activate the project venv and install requirements.txt")
    interval = min(a.eval_every, a.iters)
    cmd = [cli, "--model", a.model, "--train", "--data", str(a.data),
           "--adapter-path", str(a.adapter), "--iters", str(a.iters),
           "--num-layers", str(a.layers), "--batch-size", "1",
           "--max-seq-length", str(a.max_seq_length), "--learning-rate", str(a.lr),
           "--seed", str(a.seed), "--val-batches", "1" if a.iters <= 20 else "-1",
           "--steps-per-report", str(min(interval, 10)), "--steps-per-eval", str(interval),
           "--save-every", str(interval)]
    if not a.train_all_tokens:
        cmd.append("--mask-prompt")
    a.adapter.mkdir(parents=True, exist_ok=False)
    (a.adapter / "run.json").write_text(json.dumps(
        {"command": cmd, "mlx_lm": importlib.metadata.version("mlx-lm")}, indent=2) + "\n",
        encoding="utf-8")
    subprocess.run(cmd, check=True)
    if not (a.adapter / "adapters.safetensors").is_file():
        p.exit(1, "Training ended without an adapter file. Check the training log.\n")


if __name__ == "__main__":
    main()
