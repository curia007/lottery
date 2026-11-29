---
language:
- en
license: cc-by-nc-sa-4.0
datasets:
- li2017dailydialog/daily_dialog
tags:
- dialogue
- transformer
- gpt2
- safetensors
- casual-lm
- idaho-pick3
pipeline_tag: text-generation
---

# Pick3 Casual Transformer (`pick3_llm_casual`)

An experimental GPT-2 style causal language model that extends the Idaho Pick 3 transformer (`pick3_llm_casual`) with a WordPiece vocabulary and ASCII fallback so it can accept ordinary English text. It was fine-tuned on the DailyDialog corpus. The output quality is poor, and this model is not suitable for production use.

## Model Summary

- **Architecture**: GPT-2 style causal decoder (`GPT2LMHeadModel`)
- **Vocabulary Size**: 249 (the 75 original Pick3 token IDs plus WordPiece and ASCII tokens)
- **Embedding Dimension**: 64
- **Heads**: 4
- **Layers**: 3
- **Context Length**: 128
- **Tokenizer**: WordPiece with whitespace pre-tokenization. `[UNK]` has its own ID, and printable ASCII characters are covered with `##` continuation tokens.
- **Special Tokens**: `<PAD>` (10), `<BOS>` (11), `<EOS>` (12), `<DAY>`, `<NIGHT>`, `<SEP>`, `<PRED>`, and `[UNK]` (75)

## Intended Use

- Research and experimentation on extending a small lottery-specific transformer to casual text
- Studying how a Pick 3 token vocabulary can be preserved while adding new tokens

This model is not intended for financial, gambling, or lottery prediction decisions. Pick 3 outputs are experimental rankings, not guarantees of future results.

## Training

- **Base model**: `pick3_llm_casual`. Its 75 token IDs and their embedding rows were preserved. The embedding matrix was resized to 249 rows.
- **Dataset**: [DailyDialog](https://huggingface.co/datasets/li2017dailydialog/daily_dialog) (train and validation splits, Parquet conversion from the `refs/convert/parquet` branch). Each dialog is serialized as `<BOS>`, utterance, `<SEP>` for each turn, and `<EOS>`.
- **Windowing**: fixed 128-token blocks, with the remainder dropped.
- **Optimizer**: AdamW, learning rate 1e-3, batch size 32, 3 epochs, seed 1234.

## Evaluation

- **Validation Cross-Entropy Loss**: 2.37 (perplexity about 10.7) after 3 epochs
- **Per-epoch validation loss**: 19.75 before training, 2.95 after epoch 1, 2.72 after epoch 2, 2.37 after epoch 3

The earlier 5.52 result came from a run that started from an all-zero base checkpoint and is superseded. Replies are still incoherent, so treat this checkpoint as a starting point, not a working chatbot.

## Quickstart

```python
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

model_dir = "idaho/pick3/models/pick3_llm_casual"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = GPT2LMHeadModel.from_pretrained(model_dir).eval()

messages = [{"role": "user", "content": "How are you doing today ?"}]
prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)

output = model.generate(
    torch.tensor([prompt_ids]),
    max_new_tokens=40,
    do_sample=True,
    temperature=0.8,
    top_k=20,
    eos_token_id=[tokenizer.convert_tokens_to_ids("<EOS>"), tokenizer.convert_tokens_to_ids("<SEP>")],
    pad_token_id=tokenizer.pad_token_id,
)
print(tokenizer.decode(output[0, len(prompt_ids):], skip_special_tokens=True))
```

Set `max_new_tokens` explicitly so generation is always bounded.

## Limitations

- Quality is poor. The loss is high, and replies are often repetitive or incoherent.
- Only 3 training epochs were run, on DailyDialog alone.
- Text outside the vocabulary is mapped to `[UNK]`, and ASCII fallback covers only printable characters.
- The model has no safety tuning or content filtering.

## License

The model weights are derived from DailyDialog, which is licensed under CC BY-NC-SA 4.0. Non-commercial use only, with attribution and share-alike terms. The model card license reflects that dataset license.

## Citation

If you use DailyDialog, cite: Yanran Li, Hui Su, Xiaoyu Shen, Wenjie Li, Ziqiang Cao, and Shuzi Niu. "DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset." IJCNLP 2017.
