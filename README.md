# Idaho Lottery MLX & Transformer Prediction Suite

## Overview

This project provides a comprehensive lottery analytics, web scraping, machine learning prediction, Transformer LLM fine-tuning, and REST service framework for Idaho Lottery and multi-state lottery games using Python and Apple's **MLX** machine learning framework.

Key capabilities include:

* **Automated Web Scraping:** Real-time historical draw scraping and CSV dataset generation across all games.
* **Apple Silicon MLX Deep Learning:** High-performance neural network architectures for probability distribution estimation and ticket scoring.
* **Autoregressive Transformer LLMs:** Fine-tune causal Transformer models on sequential lottery draw histories with local `.safetensors` model persistence and remote model loading.
* **Unified Multi-Game Winner Predictor:** Quick-run unified CLI tool (`idaho/pick3/next_winners.py`) for multi-game ticket ranking.
* **Specialized Ball Analyzers:** Deep statistical and neural models for Millionaire Ball (Extra 1–5), Mega Ball (1–24), and Star Ball (1–10).
* **Pattern & Tensor Dynamics:** Intra-draw consecutive runs, back-to-back draw repeats, odd/even and high/low distributions, and pair co-occurrence matrices.
* **Strict Duplicate Protection:** Guaranteed unique white ball generation and deduplicated ticket candidate pools.
* **REST API & Daily Scheduling:** FastAPI web endpoints and APScheduler automation.
* **Automated Unit Testing:** Full `unittest` test suite covering LLMs, pattern generators, and match predictors.

### Supported Games

* **Idaho Pick 3** (Digits 0–9 across 3 positions, Day/Night/Combo draws)
* **Idaho Pick 4** (Digits 0–9 across 4 positions, Exact/Any/Boxed number selection)
* **Idaho Cash** (5 of 45 white balls)
* **Lotto America** (5 of 52 white balls + 1 Star Ball 1–10)
* **Mega Millions** (5 of 70 white balls + 1 Mega Ball 1–24)
* **Millionaire for Life** (5 of 58 white balls + 1 Millionaire Ball 1–5)

---

# Project Structure

```text
.
├── idaho/
│   ├── pick3/
│   │   ├── scrape_idaho_pick3.py            # Historical draw scraper (CSV output)
│   │   ├── scrape_idaho_pick3_jsonl.py      # Historical draw scraper (JSONL output)
│   │   ├── train_pick_3.py                  # MLX sequence training pipeline & validation
│   │   ├── evaluate_pick3_mlx.py            # MLX batch evaluation & accuracy metrics on JSONL
│   │   ├── pick3_hf_model.py                # Hugging Face Hub & PyTorch/Transformers bridge
│   │   ├── upload_to_hf_hub.py              # Checkpoint packaging & Hugging Face Hub uploader
│   │   ├── pick3_mlx_ticket_model.py        # MLX ticket model (Exact, 6-way, 3-way, Combo)
│   │   ├── next_winners.py                  # Unified CLI for Idaho Cash, Pick 3, and Pick 4
│   │   ├── pick3_llm_ticket_model.py        # Autoregressive Transformer LLM & fine-tuning (JSONL or CSV input)
│   │   ├── train_casual_llm.py              # Casual-text fine-tuning for pick3_llm_casual
│   │   ├── pick3_mlx_model.py               # MLX neural network probability model
│   │   ├── pick3_mlx_model_with_top.py      # MLX model with top candidate filtering
│   │   ├── consective_numbers_mlx.py        # Consecutive patterns & number counts
│   │   ├── pick3_csv_web_service.py         # FastAPI REST service
│   │   ├── scheduler.py                     # Daily scraping job scheduler
│   │   ├── models/                          # Saved local Pick 3 LLM weights
│   │   │   ├── pick3_llm_model/             # Base Pick 3 LLM (digit and draw vocabulary)
│   │   │   └── pick3_llm_casual/            # Casual-text model trained from DailyDialog
│   │   └── data/
│   │       ├── idaho_pick3_history.csv
│   │       ├── idaho_pick3_last_picks.jsonl
│   │       └── number_counts.csv
│   ├── pick4/
│   │   ├── scrape_idaho_pick4.py            # Historical draw scraper
│   │   ├── pick4_mlx_number_select_model.py # MLX model with Exact/Any/Boxed selection
│   │   ├── pick4_mlx_ticket_model.py        # MLX ticket scoring model
│   │   ├── consective_numbers_mlx.py        # Consecutive patterns & frequency analysis
│   │   └── data/
│   │       ├── idaho_pick4_history.csv
│   │       └── number_counts.csv
│   └── idaho_cash/
│       ├── scrape_idaho_cash.py             # Historical draw scraper
│       ├── idaho_cash_mlx_ticket_model.py   # MLX ticket ranking model
│       ├── generate_next_idaho_cash_mlx.py  # Next draw generator (Model, Balanced, Hot, Mixed)
│       ├── generate_number_counts.py        # Statistical hit and consecutive repeats counter
│       └── data/
│           ├── idaho_cash_history.csv
│           └── number_counts.csv
├── lotto_america/
│   ├── scrape_lotto_america.py              # Historical draw scraper
│   ├── lotto_america_mlx_ticket_model.py    # MLX ticket model & Star Ball predictor
│   └── data/
│       └── lotto_america_history.csv
├── mega_millions/
│   ├── scrape_mega_millions.py              # Historical draw scraper
│   ├── mega_millions_mlx_ticket_model.py    # MLX ticket ranking model
│   ├── megaball_count.py                    # Mega Ball frequency analysis & predictor
│   └── data/
│       └── mega_millions_history.csv
├── millionaire_life/
│   ├── scrape_millionaire_life.py           # Historical draw scraper
│   ├── millionaire_life_mlx_ticket_model.py # MLX ticket model with Extra number support
│   ├── millionaire_life_llm_ticket_model.py # Transformer LLM with Millionaire Ball spotlight
│   ├── predict_extra_mlx.py                 # MLX neural predictor for Millionaire Ball
│   ├── predict_5_extra.py                   # Multi-step Extra ball sequence predictor
│   ├── patterns/
│   │   ├── generate_next_millionaire_life_mlx.py # Next winner generator (No duplicate white balls)
│   │   ├── predict_millionaire_match_mlx.py      # Match-optimized predictor (Extra + White Ball)
│   │   ├── millionaire_patterns_mlx.py          # Tensor pattern analysis & pair co-occurrence
│   │   ├── generate_patterns_mlx.py             # Pattern generation utilities
│   │   └── consective_numbers_mlx.py            # Consecutive hits analysis
│   ├── notebooks/
│   │   └── FindingTheNextWinner.ipynb       # Interactive analysis and visualization notebook
│   ├── models/                              # Saved local Millionaire Life LLM weights
│   └── data/
│       ├── millionaire_life_history.csv
│       └── number_counts.csv
├── models/                                  # Pretrained base & fine-tuned LLM checkpoints
│   ├── pick3_llm_model/
│   │   ├── config.json
│   │   └── model.safetensors
│   └── millionaire_life_llm_model/
│       ├── config.json
│       └── model.safetensors
├── tests/                                   # Automated unit and integration test suite
│   ├── test_pick3_llm.py
│   ├── test_pick3_casual_llm.py
│   ├── test_pick3_hf_model.py
│   ├── test_pick3_process.py
│   ├── test_millionaire_life_llm.py
│   ├── test_generate_next_millionaire_life_mlx.py
│   ├── test_millionaire_patterns_mlx.py
│   └── test_predict_millionaire_match_mlx.py
├── main.py
├── LICENSE
└── README.md
```

---

# Requirements & Installation

## Python Version

Python 3.11+ is required.

```bash
python --version
```

## Install Dependencies

```bash
pip install pandas numpy requests beautifulsoup4 fastapi uvicorn safetensors apscheduler huggingface_hub "urllib3<2"
```

### Apple Silicon MLX

MLX requires macOS on Apple Silicon (M1/M2/M3/M4):

```bash
pip install mlx
```

---

# Unified Multi-Game Winner Predictor

Use `idaho/pick3/next_winners.py` at the project root as a quick unified interface to train and rank the next best possible winning tickets across games using MLX neural networks and statistical gap analysis:

```bash
# Idaho Cash (default: 5 tickets)
python next_winners.py --game idaho_cash --tickets 10

# Pick 3
python next_winners.py --game pick3 --tickets 5 --epochs 200

# Pick 4
python next_winners.py --game pick4 --tickets 10 --window 20
```

---

# Idaho Pick 3

## 1. Scrape History

Scrape historical draws into `idaho/pick3/data/idaho_pick3_history.csv`:

```bash
python idaho/pick3/scrape_idaho_pick3.py
```

Scrape historical draws into JSONL format `idaho/pick3/data/idaho_pick3_last_picks.jsonl`:

```bash
python idaho/pick3/scrape_idaho_pick3_jsonl.py
```

## 2. MLX Ticket Model

Train an MLX neural network and rank tickets using composite scoring:

```bash
# Night draw predictions (Exact order)
python idaho/pick3/pick3_mlx_ticket_model.py \
    --csv idaho/pick3/data/idaho_pick3_history.csv \
    --draw Night \
    --tickets 10

# Day draw predictions
python idaho/pick3/pick3_mlx_ticket_model.py \
    --csv idaho/pick3/data/idaho_pick3_history.csv \
    --draw Day \
    --tickets 10

# Any-Order / Boxed predictions
python idaho/pick3/pick3_mlx_ticket_model.py \
    --csv idaho/pick3/data/idaho_pick3_history.csv \
    --draw both \
    --ticket-type any \
    --tickets 10

# 6-Way predictions (3 distinct digits)
python idaho/pick3/pick3_mlx_ticket_model.py \
    --csv idaho/pick3/data/idaho_pick3_history.csv \
    --draw both \
    --ticket-type 6-way \
    --tickets 10

# 3-Way predictions (1 pair + 1 single digit)
python idaho/pick3/pick3_mlx_ticket_model.py \
    --csv idaho/pick3/data/idaho_pick3_history.csv \
    --draw both \
    --ticket-type 3-way \
    --tickets 10

# Combined Day and Night training
python idaho/pick3/pick3_mlx_ticket_model.py \
    --csv idaho/pick3/data/idaho_pick3_history.csv \
    --draw combo \
    --tickets 10
```

### Advanced Options:
* `--exclude-recent N`: Exclude tickets drawn in the last `N` drawings.
* `--weights model,freq,overdue,pair`: Customize score weighting (e.g. `0.5,0.2,0.2,0.1`).
* `--seed N`: Set random seed for reproducible runs.
* `--output FILE`: Save ranked results to a CSV file.

## 3. Autoregressive Transformer LLM Fine-Tuning

Instantiate a Transformer Language Model, fine-tune autoregressively on Pick 3 draw sequences, and generate ranked winning tickets:

```bash
# Combine Day and Night draws to predict next winning tickets (default: --draw combo)
# Default input is idaho/pick3/data/idaho_pick3_last_picks.jsonl; --csv also accepts a CSV history file
python idaho/pick3/pick3_llm_ticket_model.py \
    --csv idaho/pick3/data/idaho_pick3_last_picks.jsonl \
    --draw combo \
    --tickets 5 \
    --epochs 8

# Fine-tune local model and generate Night winning tickets
python idaho/pick3/pick3_llm_ticket_model.py \
    --csv idaho/pick3/data/idaho_pick3_history.csv \
    --draw Night \
    --tickets 5 \
    --epochs 8

# Specify custom local model directory or remote model specification
python idaho/pick3/pick3_llm_ticket_model.py \
    --remote-model remote://lottery-ai/pick3-transformer-base \
    --local-model-dir models/pick3_llm_model \
    --draw combo \
    --ticket-type any \
    --tickets 10 \
    --output idaho/pick3/data/pick3_llm_predictions.csv
```

### Casual-Text Pick 3 Model (`pick3_llm_casual`)

`train_casual_llm.py` extends the base `pick3_llm_model` with a WordPiece vocabulary and ASCII fallback. It keeps the 75 Pick 3 token IDs and fine-tunes on dialog data (DailyDialog Parquet or JSONL files with a `dialog` list per row). The base weights always load from `idaho/pick3/models/pick3_llm_model/`.

```bash
# Train into a new folder so the bundled pick3_llm_casual model is not overwritten
.venv/bin/python3 idaho/pick3/train_casual_llm.py \
    --train-file data/dailydialog/train-0000.parquet \
    --valid-file data/dailydialog/validation-0000.parquet \
    --output-dir idaho/pick3/models/pick3_llm_casual_run1 \
    --epochs 3 \
    --batch-size 32 \
    --block-size 128 \
    --lr 1e-3 \
    --seed 1234
```

* `--output-dir` defaults to `idaho/pick3/models/pick3_llm_casual`, which overwrites the bundled model. Use a new folder for experiments.
* Parquet input needs `pandas` and `pyarrow` in the virtual environment.
* The script prints the vocabulary and window counts, the validation loss per epoch, the save location, and sample replies. Redirect output with `| tee train_casual.log` to keep a log.
* Replies from this checkpoint are still low quality. See the model card in `idaho/pick3/models/pick3_llm_casual/README.md`.

### Pick 3 Sequence Analyzer (Gradio)

Run the interactive sequence analyzer from the repository root:

```bash
python idaho/pick3/hugging_face/pick3_process.py
```

It loads the bundled local checkpoint from `idaho/pick3/models/pick3_llm_model/` or `models/pick3_llm_model/` without contacting Hugging Face. Set `PICK3_HF_MODEL` to override the model with a local checkpoint directory or a compatible Hugging Face model ID. For private Hub models, provide access with the `HF_TOKEN` environment variable. Excel reports are written to `idaho/pick3/hugging_face/generated/`. Launch uses `share=True`, so Gradio also prints a public `gradio.live` URL alongside the local server.

## 4. MLX Training Pipeline (train_pick_3.py)

Train or fine-tune an autoregressive Transformer model on historical Pick 3 draw sequences from JSONL (or CSV) using MLX on Apple Silicon:

```bash
# Train on historical JSONL dataset with default parameters
python train_pick_3.py

# Train with custom epochs, batch size, learning rate, and validation split
python train_pick_3.py \
    --jsonl idaho/pick3/data/idaho_pick3_last_picks.jsonl \
    --model-dir models/pick3_llm_model \
    --epochs 10 \
    --batch-size 32 \
    --lr 1e-3 \
    --val-split 0.1 \
    --history-json idaho/pick3/data/training_history.json

# Train and generate top predicted tickets for next draw
python train_pick_3.py \
    --epochs 5 \
    --predict \
    --tickets 5 \
    --draw Night \
    --output-tickets idaho/pick3/data/pick3_train_predictions.csv
```

## 5. MLX Batch Sequence Evaluation on JSONL

Evaluate cross-entropy loss, token prediction accuracy, and exact draw match rates across batches using `mlx.core` and historical JSONL data (`idaho_pick3_last_picks.jsonl`):

```bash
# Evaluate model across batches with default window and batch size
python idaho/pick3/evaluate_pick3_mlx.py

# Custom batch size, history window, and JSON metric export
python idaho/pick3/evaluate_pick3_mlx.py \
    --jsonl idaho/pick3/data/idaho_pick3_last_picks.jsonl \
    --model-dir models/pick3_llm_model \
    --window-size 10 \
    --batch-size 64 \
    --output-json idaho/pick3/data/eval_metrics.json
```

## 6. Consecutive Numbers & Statistical Analysis

Analyze consecutive pattern repeats, slot-wise repeats, and generate `idaho/pick3/data/number_counts.csv`:

```bash
python idaho/pick3/consective_numbers_mlx.py
```

## 7. Hugging Face Hub & PyTorch / Transformers Integration

Load, save, export, and push Pick 3 lottery models directly to and from Hugging Face Hub with seamless interoperability across Apple MLX and PyTorch / Transformers:

```bash
# Upload local model checkpoint and assets to Hugging Face Hub
python upload_to_hf_hub.py \
    --model-dir models/pick3_llm_model \
    --repo-id username/idaho-pick3-transformer

# Push trained model checkpoint via pick3_hf_model
python pick3_hf_model.py \
    --model-dir models/pick3_llm_model \
    --hf-repo username/idaho-pick3-transformer \
    --push

# Resolve / download model from Hugging Face Hub
python pick3_hf_model.py \
    --hf-repo username/idaho-pick3-transformer

# Train and automatically push to Hugging Face Hub
python train_pick_3.py \
    --epochs 10 \
    --push-to-hub \
    --hf-repo username/idaho-pick3-transformer
```

### Python API Usage

```python
# 1. Load directly from Hugging Face Hub in Apple MLX
from idaho.pick3.pick3_llm_ticket_model import Pick3LLM, Pick3Tokenizer

model = Pick3LLM.from_pretrained("username/idaho-pick3-transformer")
tokenizer = Pick3Tokenizer.from_pretrained("username/idaho-pick3-transformer")

# Push updated model to Hub
model.push_to_hub("username/idaho-pick3-transformer")

# 2. Load with PyTorch / Hugging Face Transformers
from idaho.pick3.pick3_hf_model import Pick3ForCausalLM, Pick3HFConfig

pt_model = Pick3ForCausalLM.from_pretrained("username/idaho-pick3-transformer")
pt_model.eval()
```

---

# Idaho Pick 4

## 1. Scrape History

```bash
python idaho/pick4/scrape_idaho_pick4.py
```

Output: `idaho/pick4/data/idaho_pick4_history.csv`

## 2. MLX Number Select Model

Generate Pick 4 predictions with granular control over draw types, ticket strategies, and number selection modes:

```bash
# Exact order predictions (Night draw, model strategy)
python idaho/pick4/pick4_mlx_number_select_model.py \
    --csv idaho/pick4/data/idaho_pick4_history.csv \
    --draw Night \
    --number-select exact \
    --ticket-type model \
    --tickets 10

# Any order / balanced tickets
python idaho/pick4/pick4_mlx_number_select_model.py \
    --csv idaho/pick4/data/idaho_pick4_history.csv \
    --draw Night \
    --number-select any \
    --ticket-type balanced \
    --tickets 10

# Boxed number selection across Day and Night draws
python idaho/pick4/pick4_mlx_number_select_model.py \
    --csv idaho/pick4/data/idaho_pick4_history.csv \
    --draw both \
    --number-select boxed \
    --tickets 10

# Export predictions to CSV
python idaho/pick4/pick4_mlx_number_select_model.py \
    --csv idaho/pick4/data/idaho_pick4_history.csv \
    --draw Night \
    --number-select exact \
    --tickets 20 \
    --output idaho/pick4/data/pick4_predictions.csv
```

### Supported Strategies:
* `--ticket-type`: `model`, `balanced`, `hot`, `overdue`, `hot_overdue`
* `--number-select`: `exact`, `any`, `boxed`
* `--draw`: `Night`, `Day`, `both`, `combo`

## 3. Consecutive Numbers Analysis

```bash
python idaho/pick4/consective_numbers_mlx.py
```

---

# Idaho Cash

## 1. Scrape History

```bash
python idaho/idaho_cash/scrape_idaho_cash.py
```

Output: `idaho/idaho_cash/data/idaho_cash_history.csv`

## 2. Generate Next Winning Tickets

Generate tickets using MLX neural network probability modeling combined with balanced, hot, and overdue gap analysis:

```bash
# Generate tickets with balanced strategy
python idaho/idaho_cash/idaho_cash_mlx_ticket_model.py \
    --csv idaho/idaho_cash/data/idaho_cash_history.csv \
    --ticket-type balanced \
    --tickets 10

# Hot numbers strategy
python idaho/idaho_cash/idaho_cash_mlx_ticket_model.py \
    --ticket-type hot \
    --tickets 10

# Overdue numbers strategy
python idaho/idaho_cash/idaho_cash_mlx_ticket_model.py \
    --ticket-type overdue \
    --tickets 10
```

Alternative generator (`generate_next_idaho_cash_mlx.py`):

```bash
# Model, balanced, hot, overdue, or mixed strategies
python idaho/idaho_cash/generate_next_idaho_cash_mlx.py \
    --ticket-type mixed \
    --tickets 10
```

## 3. Generate Number Counts

Compute historical frequency, consecutive draw overlaps, and intra-draw statistics:

```bash
python idaho/idaho_cash/generate_number_counts.py
```

---

# Lotto America

## 1. Scrape History

```bash
python lotto_america/scrape_lotto_america.py
```

Output: `lotto_america/data/lotto_america_history.csv`

## 2. Generate Winning Tickets & Star Ball Predictions

Predict 5 white balls (1–52) and the bonus Star Ball (1–10):

```bash
# Balanced ticket strategy with balanced Star Ball selection
python lotto_america/lotto_america_mlx_ticket_model.py \
    --csv lotto_america/data/lotto_america_history.csv \
    --ticket-type balanced \
    --star-mode balanced \
    --tickets 10

# Hot + Overdue ticket strategy with overdue Star Ball
python lotto_america/lotto_america_mlx_ticket_model.py \
    --ticket-type hot_overdue \
    --star-mode overdue \
    --tickets 10
```

### Star Ball Prediction Modes:
* `--star-mode`: `default`, `balanced`, `overdue`, `less_hits`
* `--star-hit-window N`: Number of recent draws to evaluate for Star Ball hits (`0` for full history).
* `--star-top N`: Number of top Star Ball candidates to display.

```bash
python lotto_america/lotto_america_mlx_ticket_model.py \
    --star-hit-window 50 \
    --star-mode less_hits \
    --star-top 5
```

---

# Mega Millions

## 1. Scrape History

```bash
python mega_millions/scrape_mega_millions.py
```

Output: `mega_millions/data/mega_millions_history.csv`

## 2. MLX Ticket Model

```bash
# Balanced strategy
python mega_millions/mega_millions_mlx_ticket_model.py \
    --csv mega_millions/data/mega_millions_history.csv \
    --ticket-type balanced \
    --tickets 10

# Export ranked predictions to CSV
python mega_millions/mega_millions_mlx_ticket_model.py \
    --ticket-type model \
    --tickets 20 \
    --output mega_millions/data/mega_millions_predictions.csv
```

## 3. Mega Ball Frequency & Predictor

Analyze Mega Ball (1–24) frequencies, overdue draws, hit percentages, and predict upcoming candidates:

```bash
# Display full Mega Ball frequency table
python mega_millions/megaball_count.py

# Predict Mega Ball candidates across all modes
python mega_millions/megaball_count.py --predict-mode all --top 5

# Predict based on high, low, or balanced hits
python mega_millions/megaball_count.py --predict-mode balanced
python mega_millions/megaball_count.py --predict-mode low
```

---

# Millionaire for Life

## 1. Scrape History

```bash
python millionaire_life/scrape_millionaire_life.py
```

Output: `millionaire_life/data/millionaire_life_history.csv`

## 2. Transformer LLM Model (Millionaire Ball Spotlight)

Fine-tune an autoregressive Transformer language model on historical draws (5 white balls 1–58 and 1 Millionaire Ball 1–5) and produce tickets with a spotlight on the **Best Next Winning Millionaire Ball**:

```bash
# Fine-tune local LLM, spotlight top Millionaire Ball, and generate tickets
python millionaire_life/millionaire_life_llm_ticket_model.py \
    --csv millionaire_life/data/millionaire_life_history.csv \
    --tickets 5 \
    --epochs 10

# Prioritize top winning Millionaire Ball across generated tickets (mb_focused)
python millionaire_life/millionaire_life_llm_ticket_model.py \
    --ticket-type mb_focused \
    --tickets 10 \
    --epochs 10

# Load from remote specification / save local checkpoint and export to CSV
python millionaire_life/millionaire_life_llm_ticket_model.py \
    --remote-model remote://lottery-ai/millionaire-life-transformer-base \
    --local-model-dir models/millionaire_life_llm_model \
    --ticket-type balanced \
    --tickets 10 \
    --output millionaire_life/data/millionaire_life_predictions.csv
```

## 3. Strict Duplicate Protection Next Winner Generator

Generate next winning tickets using a multi-task MLX neural network with strict validation ensuring **no duplicate numbers** exist within any ticket and across candidate pools:

```bash
# Mixed strategy (Model + Balanced + Hot + Overdue)
python millionaire_life/patterns/generate_next_millionaire_life_mlx.py \
    --ticket-type mixed \
    --tickets 10

# Export deduplicated tickets to CSV
python millionaire_life/patterns/generate_next_millionaire_life_mlx.py \
    --ticket-type model \
    --tickets 20 \
    --output millionaire_life/data/millionaire_winning_tickets.csv
```

## 4. Match-Optimized Predictor (Extra + White Ball Match)

Train a deep learning model specifically optimized to maximize the joint probability of matching:
1. The winning Millionaire Ball (Extra 1–5), and
2. At least one (and multiple) White Balls (1–58).

Includes historical walk-forward backtesting evaluation:

```bash
# Predict next draw candidates optimized for target match
python millionaire_life/patterns/predict_millionaire_match_mlx.py \
    --tickets 10 \
    --epochs 120

# Run historical backtesting simulation
python millionaire_life/patterns/predict_millionaire_match_mlx.py \
    --backtest \
    --backtest-draws 10
```

## 5. Tensor Pattern Analysis & Co-Occurrence Matrix

Perform deep mathematical and tensor-based pattern discovery on historical draws:

* Main Ball & Extra Ball frequency and probability distributions
* Back-to-back consecutive draw repeats
* Intra-draw consecutive runs (e.g., 12-13, 34-35-36)
* Odd/Even and High/Low (1–29 vs 30–58) balance ratios
* Tens/decade and ending-digit distribution patterns
* **58x58 Pair Co-occurrence Matrix** computed via MLX matrix operations

```bash
# Generate full pattern report
python millionaire_life/patterns/millionaire_patterns_mlx.py

# Generate pattern-based tickets and save counts
python millionaire_life/patterns/millionaire_patterns_mlx.py \
    --generate-tickets 5 \
    --save-counts
```

## 6. Extra Number Neural Predictors

```bash
# Predict the single next Extra number
python millionaire_life/predict_extra_mlx.py --epochs 100

# Predict the multi-step sequence of the next 5 Extra hits
python millionaire_life/predict_5_extra.py --epochs 100
```

## 7. Interactive Jupyter Notebook

Explore statistical distributions and model predictions interactively:

```bash
jupyter notebook millionaire_life/notebooks/FindingTheNextWinner.ipynb
```

---

# REST API Service

A FastAPI microservice is available for serving Idaho Pick 3 historical data and CSV downloads.

### Start the Server:

```bash
uvicorn idaho.pick3.pick3_csv_web_service:app --reload --port 8000
```

### Endpoints:

* `GET /pick3` — Returns JSON summary of latest Pick 3 history.
* `GET /pick3/download` — Direct download of `idaho_pick3_history.csv`.

```text
http://127.0.0.1:8000/pick3
http://127.0.0.1:8000/pick3/download
```

---

# Automated Daily Workflow & Scheduling

### Automated Daily Runner Script (`scheduler.py`):

```bash
python idaho/pick3/scheduler.py
```

### Manual Full-Pipeline Execution:

```bash
# 1. Scrape all games
python idaho/pick3/scrape_idaho_pick3.py
python idaho/pick4/scrape_idaho_pick4.py
python idaho/idaho_cash/scrape_idaho_cash.py
python lotto_america/scrape_lotto_america.py
python mega_millions/scrape_mega_millions.py
python millionaire_life/scrape_millionaire_life.py

# 2. Run statistical counters
python idaho/pick3/consective_numbers_mlx.py
python idaho/pick4/consective_numbers_mlx.py
python idaho/idaho_cash/generate_number_counts.py

# 3. Generate daily prediction batches
python next_winners.py --game idaho_cash --tickets 10
python next_winners.py --game pick3 --tickets 10
python next_winners.py --game pick4 --tickets 10
python lotto_america/lotto_america_mlx_ticket_model.py --ticket-type balanced --tickets 10
python mega_millions/mega_millions_mlx_ticket_model.py --ticket-type balanced --tickets 10
python millionaire_life/patterns/generate_next_millionaire_life_mlx.py --ticket-type mixed --tickets 10
```

---

# Running the Test Suite

The project includes unit tests for the Transformer LLMs, pattern discovery algorithms, match predictors, and duplicate validation.

Run all tests:

```bash
python3 -m unittest discover tests
```

---

# Recommended Strategies

| Game | Conservative | Balanced | Aggressive | Target Match |
| :--- | :--- | :--- | :--- | :--- |
| **Pick 3** | 6-Way Boxed | 3-Way Boxed | Exact Order (Model) | LLM Transformer Combo |
| **Pick 4** | Any Order / Boxed | Exact Order (Balanced) | Model Strategy | Hot + Overdue |
| **Idaho Cash** | Balanced Pool | Hot + Overdue | Model Strategy | Mixed Blend |
| **Lotto America** | Balanced + Low Hits Star | Hot + Overdue | Model + Overdue Star | Balanced Star Ball |
| **Mega Millions** | Balanced + High MegaBall | Hot + Overdue | Model Strategy | Balanced MegaBall |
| **Millionaire for Life** | Balanced + Top MB | Hot + Overdue | `mb_focused` LLM | Match-Optimized Predictor |

---

# Disclaimer

Lottery drawings are random processes designed to ensure independence between drawings.

The machine learning models, Transformer LLMs, and statistical tools in this project:
* Analyze historical patterns and frequency distributions
* Evaluate overdue gap dynamics and digit co-occurrences
* Rank candidate tickets based on empirical and neural probabilities

They do not guarantee future lottery results. Use these tools for research, educational, and entertainment purposes only. Play responsibly.
