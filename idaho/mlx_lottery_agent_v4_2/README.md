# MLX Lottery Chat Agent V4

Local research prototype for seven Idaho Lottery games. No historical records or trained weights are bundled. Statistical rankings are not reliable predictions of independent random drawings.

## Install (Apple Silicon)

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-apple.txt
python -m pytest -q
```

For CPU-only testing use `requirements.txt` and `--skip-mlx`. Run commands from the project root.

## Repository and training

```sh
python repository.py fetch --all
python repository.py validate --all
python main.py train --epochs 40
python main.py ask 'Show Pick 3 night statistics'
python main.py ask 'Gimme five box picks for pick three tonight'
python main.py chat
```

`repository.py update --game mega_millions` merges and deduplicates the complete returned table; it is incremental at storage level, not a delta HTTP request. `python main.py update` fetches and retrains stale groups. Schedule that command using macOS launchd or cron, with the absolute venv Python path and project working directory. Do not run overlapping updates. No schedule is installed automatically. Raw HTML, JSONL, backups and checksums are written under repository/. The seven endpoint URLs were opened successfully via web retrieval on 2026-12-06. Live Python HTTP ingestion and complete table parsing still require local verification; rows whose number count does not match the game are skipped with a `Skipping unexpected row` warning on stderr. Same-draw conflicts (one date and draw with different numbers on the source page) are skipped, with every row for that draw excluded, and reported with a `Skipping conflicting draw` warning on stderr. No pagination discovery is implemented. Full means all rows returned in the HTML table, not guaranteed complete history. Older rule eras are archived with broad range checks and excluded from training; exact historical era validation and gap auditing are not implemented. Review game rules in GAMES before use. Multipliers and Double Play are excluded.

## Models

Nine groups, 27 candidate fits, plus uniform baselines. Chronological 70/15/15 split after 30 warmup draws. Training-only scaling, validation checkpoint selection, binary marginal log loss (not joint ticket likelihood). For ball games the target is a multi-hot vector of white balls and one-hot bonus; for digit games position-specific one-hot vectors. Features include rolling mean/std/min/max, frequencies, trends, lags, elapsed days and draw gaps. Best trained candidate is retained even when uniform wins. Predictions are heuristic rankings; any-order digit scores aggregate permutations under an independence approximation. Ball tickets use weighted sampling without replacement and heuristic ranking, not exhaustive search or calibrated odds. Hot/cold use last 30 draws; mixed blends model and baseline. Statistics return vectors in position/digit order for Pick games and ascending ball order then bonus for others. Models trained on old datasets are flagged stale. Only load trusted local joblib files. Training and serving concurrently is not supported.

## Qwen3 and oMLX

The default grammar mode requires no LLM. For a local Qwen3 server, in a separate terminal:

```sh
python -m mlx_lm.server --model mlx-community/Qwen3-4B-4bit --port 8080
```

Then `python main.py chat --llm`. Alternatively set `LLM_URL` to your oMLX OpenAI-compatible base URL ending in /v1 and `LLM_MODEL` to the exact served model ID. The agent validates the returned JSON and calls local engines. No custom base tokenizer is required; the grammar handles common English colloquialisms and text transcriptions, not audio or full multilingual speech. Qwen and oMLX integration are untested here; server flags may vary with installed version. LLM mode is an intent parser, not an unrestricted general-purpose assistant. Commands return structured JSON, not LLM-generated prose. Multi-game requests are handled one game at a time. Updates and training are CLI-only.

## LoRA and Hugging Face export

```sh
python training/prepare.py
python -m mlx_l lora --model mlx-community/Qwen3-4B-4bit --train --data training/chat_data --adapter-path models/chat_adapters --iters 200
python -m mlx_lm fuse --model mlx-community/Qwen3-4B-4bit --adapter-path models/chat_adapters --save-path models/chat_export
hf upload YOUR_ACCOUNT/lottery-chat models/chat_export .
```

Generated synthetic chat examples are a starter dataset, not a robust language evaluation. Review and expand before training. The fused export uses the base model tokenizer; inspect output and license before publishing. The numerical models and router remain separate from the exported LLM. Check installed MLX-LM CLI help for version-specific flags. No training, export or upload has been performed.

## REST and React

```sh
uvicorn server:app --host 127.0.0.1 --port 8000
# optionally set USE_LLM=1 before starting uvicorn
# separate terminal:
cd ui
npm install
npm run dev
```

Open the local URL printed by Vite. API implements nonstreaming `/v1/chat/completions`, `/v1/models`, `/health`; it is a subset of OpenAI compatibility, not a full implementation. No authentication; bind to localhost only. UI dependencies and browser operation are not tested here.

## Generic CSV engine (retained V3)

`python train.py --config config.json` and `python predict.py --config config.json --input data/training_data.csv --output predictions.csv`. See config.json and generic_engine.py for numeric feature/target options. This is the original V3 implementation, not newly runtime-tested.

## Verification

Python compilation and four unit tests passed in x86_64 Linux. Synthetic chat dataset generation passed. Apple MLX training, live scraping, Qwen inference, LoRA, export and React browser testing require local execution. This is a source-code prototype, not a deployed or fully validated product.

## Idaho Cash correction (V4.1)

Idaho Cash is a standalone daily 5/45 game, not Cash for Life or Millionaire for Life. Official history: https://www.idaholottery.com/drawgame/history/idaho-cash . Records contain date and num1 through num5 only; five unique integers 1–45, no bonus ball. The model uses 45 output indicators and the uniform marginal baseline is 5/45. Cash for Life requests are rejected rather than routed to Idaho Cash. Refresh with `python repository.py fetch --game idaho_cash` and retrain with `python main.py train --game idaho_cash --epochs 200`.
