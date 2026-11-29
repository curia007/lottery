import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "idaho" / "pick3"))

from train_casual_llm import (  # noqa: E402
    build_casual_tokenizer,
    build_casual_vocab,
    dialogs_to_stream,
    load_base_vocab,
    load_dialogs,
    stream_to_windows,
)


class CasualTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_vocab = load_base_vocab()
        cls.vocab = build_casual_vocab(cls.base_vocab)
        cls.tokenizer = build_casual_tokenizer(cls.vocab)

    def test_pick3_token_ids_are_unchanged(self):
        for token, idx in self.base_vocab.items():
            if token in ("[UNK]", "<UNK>"):
                continue
            self.assertEqual(self.vocab[token], idx, token)

    def test_unk_gets_its_own_id(self):
        self.assertNotEqual(self.vocab["[UNK]"], self.vocab["<PAD>"])
        self.assertEqual(self.tokenizer.unk_token_id, self.vocab["[UNK]"])

    def test_ascii_text_round_trips_without_unk(self):
        text = "How are you doing today ? Let us go to the movies tonight ."
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        self.assertNotIn(self.tokenizer.unk_token_id, ids)
        self.assertEqual(self.tokenizer.decode(ids).replace(" ", ""), text.replace(" ", ""))

    def test_dialog_stream_has_bos_sep_and_eos(self):
        bos = self.tokenizer.convert_tokens_to_ids("<BOS>")
        sep = self.tokenizer.convert_tokens_to_ids("<SEP>")
        eos = self.tokenizer.convert_tokens_to_ids("<EOS>")
        stream = dialogs_to_stream(self.tokenizer, [["Hi there .", "Hello !"]])
        self.assertEqual(stream[0], bos)
        self.assertEqual(stream[-1], eos)
        self.assertEqual(stream.count(sep), 2)

    def test_stream_to_windows_drops_remainder(self):
        windows = stream_to_windows(list(range(10)), 4)
        self.assertEqual(tuple(windows.shape), (2, 4))

    def test_load_dialogs_reads_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dialogs.jsonl"
            path.write_text(json.dumps({"dialog": ["Hi .", " Hello ! "]}) + "\n", encoding="utf-8")
            self.assertEqual(load_dialogs(path), [["Hi .", "Hello !"]])

    def test_chat_template_matches_dialog_prompt_format(self):
        self.assertIsNotNone(self.tokenizer.chat_template)
        messages = [{"role": "user", "content": "How are you doing today ?"}]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self.assertEqual(rendered, "<BOS>How are you doing today ? <SEP>")
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        expected = [self.tokenizer.convert_tokens_to_ids("<BOS>")]
        expected += self.tokenizer("How are you doing today ?", add_special_tokens=False)["input_ids"]
        expected.append(self.tokenizer.convert_tokens_to_ids("<SEP>"))
        self.assertEqual(ids, expected)

    def test_chat_template_handles_multi_turn_and_empty_content(self):
        messages = [
            {"role": "user", "content": "Hi ."},
            {"role": "assistant", "content": "Hello !"},
            {"role": "user", "content": "   "},
        ]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self.assertEqual(rendered, "<BOS>Hi . <SEP>Hello ! <SEP>")

    def test_bundled_casual_model_has_chat_template(self):
        from transformers import AutoTokenizer

        model_dir = Path(__file__).resolve().parents[1] / "idaho" / "pick3" / "models" / "pick3_llm_casual"
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.assertIsNotNone(tokenizer.chat_template)
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Hi ."}], tokenize=False, add_generation_prompt=True
        )
        self.assertEqual(rendered, "<BOS>Hi . <SEP>")


if __name__ == "__main__":
    unittest.main()
