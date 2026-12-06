"""Shared chat rendering: use token IDs to avoid a duplicated BOS token."""


def render(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)


def open_model(model_id, adapter=None):
    from mlx_lm import load
    return load(model_id, adapter_path=str(adapter) if adapter else None)


def answer(model, tokenizer, messages, max_tokens=128, temperature=0.0, limit=None):
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler
    prompt = render(tokenizer, messages)
    if limit is not None and len(prompt) + max_tokens > limit:
        raise ValueError("Conversation exceeds token budget. Use /reset or shorten the prompt.")
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens,
                    sampler=make_sampler(temp=temperature), verbose=False).strip()
