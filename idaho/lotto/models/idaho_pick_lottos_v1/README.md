---
license: apache-2.0
base_model: mlx-community/Qwen2.5-0.5B-Instruct-4bit
base_model_relation: adapter
library_name: mlx
pipeline_tag: text-generation
language:
- en
tags:
- mlx
- lora
- lora
- conversational
---

# Idaho Draw History Chat MLX Adapter

An experimental MLX LoRA adapter for the public Qwen2.5 0.5B Instruct 4-bit
checkpoint. It is trained to explain supplied Idaho Pick 3 and Pick 4 historical
results and experimental rankings. It does not fetch current results or reliably
predict future draws. Always verify lottery results against the official source.

**Base checkpoint:** `mlx-community/Qwen2.5-0.5B-Instruct-4bit` at `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`.

**Files:** `adapters.safetensors` and `adapter_config.json` are loaded together.
This is not a standalone model and is not a PEFT/Transformers adapter. Use MLX-LM
0.32.2 and download both the exact base revision and this adapter repository.

## Load locally

```python
from huggingface_hub import snapshot_download
from mlx_lm import load, generate

base = snapshot_download("mlx-community/Qwen2.5-0.5B-Instruct-4bit", revision="a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3")
adapter = snapshot_download("YOUR_ACCOUNT/idaho-draw-history-chat-mlx")
model, tokenizer = load(base, adapter_path=adapter)
messages = [
    {"role": "system", "content": "Explain only verified supplied draw data."},
    {"role": "user", "content": "Can historical cold digits improve the odds?"},
]
tokens = tokenizer.apply_chat_template(
    messages, tokenize=True, return_dict=False, add_generation_prompt=True
)
print(generate(model, tokenizer, prompt=tokens, max_tokens=96))
```

## Training and evaluation

32 optimizer updates with MLX-LM (LoRA on a dequantized copy of the pinned base), rank 8,
4 adapted layers, seed 42, and learning rate
0.00015. Training only supervises the final assistant completion.
The date-separated corpus contains 1,020 training, 220 validation, and 216 test
examples derived from official draws through December 1, 2026. The short run samples
from that training split; it does not complete a full epoch.
The base weights were dequantized for CPU training; the adapter is checked against the pinned quantized checkpoint.

On the same small validation sample, masked completion loss was 2.780 before training and 0.057 at the late validation check. This is not final-test accuracy.
On a small held-out generation spot-check, 0/4 responses included all expected numeric fields. This automated check does not rule out incorrect extra details or certify accuracy.

Keep numerical rankings outside the language model. On the separate digit
ranker's held-out test, frequency, hot, cold and mixed did not outperform a
uniform baseline in any of the four game/session groups.

## Sources

[Idaho Pick 3](https://www.idaholottery.com/drawgame/history/pick-3) and
[Idaho Pick 4](https://www.idaholottery.com/drawgame/history/pick-4).
Conflicting duplicate dates/sessions were excluded. Spot checks found incomplete or incorrect number copying and repetitive output; do not deploy it as a source of truth. The adapter is not affiliated
with the Idaho Lottery.
