import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import GPT2LMHeadModel, PreTrainedTokenizerFast

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_MODEL_DIR = SCRIPT_DIR / "models" / "pick3_llm_model"
CASUAL_MODEL_DIR = SCRIPT_DIR / "models" / "pick3_llm_casual"

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "[UNK]"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
SEP_TOKEN = "<SEP>"
SPECIAL_TOKENS = ["<PAD>", "[UNK]", "<BOS>", "<EOS>", "<DAY>", "<NIGHT>", "<SEP>", "<PRED>"]
LEGACY_UNK_TOKENS = ("[UNK]", "<UNK>")
CONTINUING_PREFIX = "##"
ASCII_CHARS = [chr(code) for code in range(0x21, 0x7F)]
CASUAL_CHAT_TEMPLATE = (
    "{{ '<BOS>' }}"
    "{% for message in messages %}"
    "{% set content = (message['content'] if message['content'] is not none else '') | trim %}"
    "{% if content %}{{ content ~ ' <SEP>' }}{% endif %}"
    "{% endfor %}"
)


def build_casual_vocab(base_vocab: Dict[str, int]) -> Dict[str, int]:
    vocab = {token: idx for token, idx in base_vocab.items() if token not in LEGACY_UNK_TOKENS}
    next_id = max(vocab.values()) + 1
    candidates = [UNK_TOKEN] + ASCII_CHARS + [CONTINUING_PREFIX + ch for ch in ASCII_CHARS]
    for token in candidates:
        if token not in vocab:
            vocab[token] = next_id
            next_id += 1
    return vocab


def load_base_vocab(base_dir: Path = BASE_MODEL_DIR) -> Dict[str, int]:
    data = json.loads((base_dir / "tokenizer.json").read_text(encoding="utf-8"))
    return dict(data["model"]["vocab"])


def build_casual_tokenizer(vocab: Dict[str, int]) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordPiece(vocab, unk_token=UNK_TOKEN, max_input_chars_per_word=200))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.decoder = decoders.WordPiece(prefix=CONTINUING_PREFIX, cleanup=True)
    backend.add_special_tokens(SPECIAL_TOKENS)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=BOS_TOKEN,
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        unk_token=UNK_TOKEN,
        sep_token=SEP_TOKEN,
        chat_template=CASUAL_CHAT_TEMPLATE,
    )


def load_dialogs(path: Path) -> List[List[str]]:
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd

        rows = pd.read_parquet(path, columns=["dialog"])["dialog"].tolist()
    else:
        rows = [json.loads(line)["dialog"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [[str(utt).strip() for utt in dialog] for dialog in rows if len(dialog) > 0]


def dialogs_to_stream(tokenizer: PreTrainedTokenizerFast, dialogs: Sequence[Sequence[str]]) -> List[int]:
    bos_id = tokenizer.convert_tokens_to_ids(BOS_TOKEN)
    sep_id = tokenizer.convert_tokens_to_ids(SEP_TOKEN)
    eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    stream: List[int] = []
    for dialog in dialogs:
        stream.append(bos_id)
        for utterance in dialog:
            stream.extend(tokenizer(utterance, add_special_tokens=False)["input_ids"])
            stream.append(sep_id)
        stream.append(eos_id)
    return stream


def stream_to_windows(stream: Sequence[int], block_size: int) -> torch.Tensor:
    count = len(stream) // block_size
    return torch.tensor(list(stream[: count * block_size]), dtype=torch.long).view(count, block_size)


def expand_embeddings(model: GPT2LMHeadModel, vocab_size: int) -> GPT2LMHeadModel:
    model.resize_token_embeddings(vocab_size)
    return model


def evaluate(model: GPT2LMHeadModel, windows: torch.Tensor, batch_size: int) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = windows[start : start + batch_size]
            loss = model(input_ids=batch, labels=batch).loss
            total += loss.item() * batch.size(0)
    return total / max(len(windows), 1)


def train_model(
    model: GPT2LMHeadModel,
    train_windows: torch.Tensor,
    valid_windows: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> List[float]:
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history = [evaluate(model, valid_windows, batch_size)]
    print(f"before training: valid loss {history[0]:.4f} ppl {math.exp(history[0]):.2f}")
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_windows), generator=generator)
        for start in range(0, len(order), batch_size):
            batch = train_windows[order[start : start + batch_size]]
            loss = model(input_ids=batch, labels=batch).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        valid_loss = evaluate(model, valid_windows, batch_size)
        history.append(valid_loss)
        print(f"epoch {epoch}: valid loss {valid_loss:.4f} ppl {math.exp(valid_loss):.2f}")
    return history


def sample_reply(
    model: GPT2LMHeadModel,
    tokenizer: PreTrainedTokenizerFast,
    prompt: str,
    seed: int = 0,
    max_new_tokens: int = 40,
) -> str:
    model.eval()
    prompt_ids = [tokenizer.convert_tokens_to_ids(BOS_TOKEN)]
    prompt_ids += tokenizer(prompt, add_special_tokens=False)["input_ids"]
    prompt_ids.append(tokenizer.convert_tokens_to_ids(SEP_TOKEN))
    torch.manual_seed(seed)
    output = model.generate(
        torch.tensor([prompt_ids]),
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.8,
        top_k=20,
        eos_token_id=[tokenizer.convert_tokens_to_ids(EOS_TOKEN), tokenizer.convert_tokens_to_ids(SEP_TOKEN)],
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(output[0, len(prompt_ids) :], skip_special_tokens=True)


def save_casual_model(model: GPT2LMHeadModel, tokenizer: PreTrainedTokenizerFast, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    config_path = output_dir / "config.json"
    data = json.loads(config_path.read_text(encoding="utf-8"))
    data["n_ctx"] = data["n_positions"]
    config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extend pick3_llm_model with casual-text tokens and fine-tune it.")
    parser.add_argument("--train-file", type=Path, required=True, help="Parquet or JSONL file with a 'dialog' list per row.")
    parser.add_argument("--valid-file", type=Path, required=True, help="Parquet or JSONL validation file.")
    parser.add_argument("--output-dir", type=Path, default=CASUAL_MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    base_vocab = load_base_vocab()
    vocab = build_casual_vocab(base_vocab)
    tokenizer = build_casual_tokenizer(vocab)

    train_dialogs = load_dialogs(args.train_file)
    valid_dialogs = load_dialogs(args.valid_file)
    train_windows = stream_to_windows(dialogs_to_stream(tokenizer, train_dialogs), args.block_size)
    valid_windows = stream_to_windows(dialogs_to_stream(tokenizer, valid_dialogs), args.block_size)
    print(f"vocab size {len(vocab)}; train windows {len(train_windows)}; valid windows {len(valid_windows)}")

    model = GPT2LMHeadModel.from_pretrained(BASE_MODEL_DIR)
    expand_embeddings(model, len(vocab))
    train_model(model, train_windows, valid_windows, args.epochs, args.batch_size, args.lr, args.seed)

    save_casual_model(model, tokenizer, args.output_dir)
    print(f"saved to {args.output_dir}")
    for prompt in ["How are you doing today ?", "Let's go to the movies tonight ."]:
        print(f"prompt: {prompt}")
        print(f"reply: {sample_reply(model, tokenizer, prompt, seed=args.seed)}")


if __name__ == "__main__":
    main()
