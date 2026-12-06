# Idaho Draw History Chat for MLX

This package contains the trained MLX LoRA **adapter**, not another copy of the public base model. Only the `model/` folder needs to be uploaded to a Hugging Face **model** repository. The base model is downloaded separately at a pinned revision. The other files run the model or the companion historical ranker.

## Chat on an Apple Silicon Mac

From this extracted folder, using native Python 3.11 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python chat_local.py
```

The first model load needs the public base checkpoint (approximately 266 MiB on disk). To try it against a question without opening interactive chat:

```bash
python chat_local.py --prompt "Do cold Pick 3 digits have better odds next time?"
```

This is an experimental checkpoint, not a source of verified lottery facts. It made errors when copying supplied numbers and can get stuck repeating text. For numbers and odds, use the separate deterministic ranker or the official site, not the chat model. For historical rankings, use the separate deterministic ranker:

```bash
python tools/idaho.py ask --model tools/ranker.json --count 5 "Show me mixed Pick 4 Night rankings"
```

This ranker snapshot uses the official results available through Dec 1, 2026. Refresh via `python tools/idaho.py fetch` and `python tools/idaho.py train-stats`, then use `runs/idaho-stats/ranker.json`. Rankings are experimental, not odds or reliable predictions. The uniform baseline beat all four historical methods on held-out draws.

## Upload the trained adapter on Hugging Face

Use the Hugging Face website's upload view or the CLI below. Upload the contents of **model/** at the repository root, not the whole ZIP. The example creates a private repository. If a repository with that name already exists, check ownership and visibility before uploading or choose a new name.

```bash
hf auth login
REPO=YOUR_ACCOUNT/idaho-draw-history-chat-mlx
hf repos create "$REPO" --repo-type model --private
hf upload "$REPO" ./model . --repo-type model
```

Hugging Face hosts the files; the adapter is for MLX-LM and does not become a browser-hosted chat service just because it is uploaded. Set the exact base and point `--adapter-path` at a **local** folder containing the downloaded weights and JSON configuration.

## Optional standalone model

Run `bash fuse_local.sh` from the activated environment. This merges the adapter into a complete independent MLX checkpoint under `fused/`, which is much larger than this ZIP. Test it with `mlx_lm.chat --model ./fused`. To share the standalone model instead, use a separate Hugging Face model repo and upload the complete fused folder. Keep the tokenizer, template, config, and all weight files together. Copy the license notice and model card concept to the fused folder; describe it as fused rather than as an adapter. For the local OpenAI-compatible endpoint:

```bash
mlx_lm.server --model ./fused --host 127.0.0.1 --port 8080
```

Use `/v1/chat/completions` and provide verified data in any prompt about draw history. Binding to localhost keeps the development server off the public network.

References: [Hugging Face upload guide](https://huggingface.co/docs/huggingface_hub/guides/upload), [MLX-LM training and fusion](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/LORA.md).

### Verified export results
The standalone fusion was created and loaded on the cloud CPU. The fused smoke test generated a reply but copied the supplied digits incorrectly. The adapter also missed at least one required numeric field in each of four held-out checks. The included report records the test outputs. Start with a private repo and keep the ranker separate from the experimental chat checkpoint.
