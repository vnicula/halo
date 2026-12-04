"""Batch encoding preserves the raw-text bake's rows and packed artifact."""

import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import build_batched_text_row_processor, build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset

MODEL = "test/word-level"


class _RecordingTokenizer(PreTrainedTokenizerFast):
    def __call__(self, text=None, **kwargs):
        self.calls.append(text)
        return super().__call__(text, **kwargs)


class _ScalarTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, text, **kwargs):
        assert isinstance(text, str)
        return self.tokenizer(text, **kwargs)

    def __len__(self):
        return len(self.tokenizer)

    @property
    def __class__(self):
        return type(self.tokenizer)

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


def _tokenizer(tokenizer_class=PreTrainedTokenizerFast):
    vocab = {word: i for i, word in enumerate(("<unk>", "<eos>", "alpha", "beta", "gamma"))}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    return tokenizer_class(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")


@pytest.mark.parametrize(("truncate", "append_eos"), [(True, True), (False, True), (True, False)])
def test_batched_rows_match_scalar_rows(truncate, append_eos):
    tokenizer = _tokenizer()
    texts = ["", " \n\t ", None, 42, b"bytes", "alpha " * 5000, "beta gamma"]
    scalar = build_text_row_processor(tokenizer, 4096, append_eos=append_eos, truncate=truncate)
    batch = build_batched_text_row_processor(tokenizer, 4096, append_eos=append_eos, truncate=truncate)
    expected = [scalar({"text": text}) for text in texts]
    assert batch({"text": texts}) == {key: [row[key] for row in expected] for key in expected[0]}


def test_all_rejected_batch_does_not_call_tokenizer():
    tokenizer = _tokenizer(_RecordingTokenizer)
    tokenizer.calls = []
    batch = build_batched_text_row_processor(tokenizer, 32)
    assert batch({"text": ["", None]}) == {"input_ids": [[0], [0]], "attention_mask": [[0], [0]]}
    assert tokenizer.calls == []


def test_text_bake_batches_valid_documents(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = _tokenizer(_RecordingTokenizer)
    tokenizer.calls = []
    config = PreprocessingConfig(model_name_or_path=MODEL, max_length=32, mode="text", num_proc=1)
    texts = ["alpha", "", "beta gamma"]
    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)
    assert tokenizer.calls == [[texts[0], texts[2]]]
    assert tokenized["input_ids"][:] == [[2, 1], [3, 4, 1]]
    assert tokenized["attention_mask"][:] == [[1, 1], [1, 1, 1]]


def test_batched_worker_survives_an_all_rejected_first_batch(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    config = PreprocessingConfig(model_name_or_path=MODEL, max_length=32, mode="text", num_proc=2)
    # Each worker gets 1,100 rows, so worker 0 must write an all-rejected batch before it sees valid rows.
    dataset = Dataset.from_dict({"text": [""] * 1050 + ["alpha"] * 1150})
    tokenized = tokenize_dataset(dataset, _tokenizer(), config)
    assert tokenized[:] == {"input_ids": [[2, 1]] * 1150, "attention_mask": [[1, 1]] * 1150}


def test_packed_artifact_matches_scalar_tokenizer(tmp_path, monkeypatch):
    tokenizer = _tokenizer()
    config = PreprocessingConfig(
        model_name_or_path=MODEL, max_length=32, mode="text", pack_sequences=True, packing_strategy="bfd", num_proc=1
    )
    texts = ["", " \n ", None, "alpha " * 40] + ["alpha", "beta gamma", "gamma alpha beta"] * 834
    dataset = Dataset.from_dict({"text": texts})
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "scalar"))
    scalar = preprocess_dataset(dataset, _ScalarTokenizer(tokenizer), config)["train"]
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "batched"))
    batched = preprocess_dataset(dataset, tokenizer, config)["train"]
    assert list(batched) == list(scalar)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
