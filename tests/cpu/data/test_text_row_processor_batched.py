"""Batch encoding drops rejected raw-text rows itself and preserves the bake's rows and packed artifact."""

import logging

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_batched_text_row_processor, build_text_row_processor
from halo.data.preprocessed import preparation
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


def _tokenizer(tokenizer_class=PreTrainedTokenizerFast, eos_token="<eos>"):
    vocab = {word: i for i, word in enumerate(("<unk>", "<eos>", "alpha", "beta", "gamma"))}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    kwargs = {"eos_token": eos_token} if eos_token is not None else {}
    return tokenizer_class(tokenizer_object=backend, unk_token="<unk>", **kwargs)


@pytest.mark.parametrize(("truncate", "append_eos"), [(True, True), (False, True), (True, False)])
def test_batched_rows_match_scalar_rows(truncate, append_eos):
    tokenizer = _tokenizer()
    texts = ["", " \n\t ", None, 42, b"bytes", "alpha " * 5000, "beta gamma"]
    scalar = build_text_row_processor(tokenizer, 4096, append_eos=append_eos, truncate=truncate)
    batch = build_batched_text_row_processor(tokenizer, 4096, append_eos=append_eos, truncate=truncate)
    expected = [row for row in (scalar({"text": text}) for text in texts) if is_valid_example(row)]
    assert expected
    assert batch({"text": texts}) == {key: [row[key] for row in expected] for key in expected[0]}


def test_batched_all_rejected_batch_returns_no_rows_and_does_not_tokenize():
    tokenizer = _tokenizer(_RecordingTokenizer)
    tokenizer.calls = []
    batch = build_batched_text_row_processor(tokenizer, 32)
    assert batch({"text": ["", None, 42]}) == {"input_ids": [], "attention_mask": []}
    assert tokenizer.calls == []


@pytest.mark.parametrize(
    ("eos_token", "append_eos", "expected"),
    [
        # A nonempty whitespace document encodes to no IDs; with EOS enabled the appended terminator keeps it.
        ("<eos>", True, [[1], [2, 1]]),
        # With EOS disabled (or absent) it encodes to nothing and is dropped, exactly as the post-encode filter did.
        ("<eos>", False, [[2]]),
        (None, True, [[2]]),
    ],
)
def test_batched_rows_drop_documents_that_encode_to_no_ids(eos_token, append_eos, expected):
    batch = build_batched_text_row_processor(_tokenizer(eos_token=eos_token), 32, append_eos=append_eos)
    assert batch({"text": [" \n\t ", "alpha"]}) == {
        "input_ids": expected,
        "attention_mask": [[1] * len(ids) for ids in expected],
    }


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


def test_batched_text_bake_runs_no_separate_filter(tmp_path, monkeypatch, caplog):
    """The map emits only ordered survivors, so the bake must not scan and filter the encoded rows again."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))

    def fail_filter(*args, **kwargs):
        raise AssertionError("the batched raw-text path must not run a separate filter")

    monkeypatch.setattr("halo.data.preprocessed.tokenization.coordinated_filter", fail_filter)
    texts = ["alpha", "", "beta gamma", " \n\t "]
    config = PreprocessingConfig(model_name_or_path=MODEL, max_length=32, mode="text", num_proc=2)
    with caplog.at_level(logging.INFO):
        tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), _tokenizer(), config)
    assert tokenized["input_ids"][:] == [[2, 1], [3, 4, 1], [1]]
    assert "Filtered out 1/4 examples" in caplog.text


def test_batched_worker_survives_an_all_rejected_first_batch(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    config = PreprocessingConfig(model_name_or_path=MODEL, max_length=32, mode="text", num_proc=2)
    # Each worker gets 1,100 rows, so worker 0 must write an all-rejected batch before it sees valid rows.
    dataset = Dataset.from_dict({"text": [""] * 1050 + ["alpha"] * 1150})
    tokenized = tokenize_dataset(dataset, _tokenizer(), config)
    assert tokenized[:] == {"input_ids": [[2, 1]] * 1150, "attention_mask": [[1, 1]] * 1150}


@pytest.mark.parametrize("num_proc", [2, 4])
def test_batched_text_bake_survives_a_fully_rejected_shard(tmp_path, monkeypatch, caplog, num_proc):
    """A shard with no survivor writes a typed zero-row shard, not an untyped one the real shards cannot join."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    config = PreprocessingConfig(model_name_or_path=MODEL, max_length=32, mode="text", num_proc=num_proc)
    dataset = Dataset.from_dict({"text": [""] * 2200 + ["alpha"] * 2200})
    with caplog.at_level(logging.INFO):
        tokenized = tokenize_dataset(dataset, _tokenizer(), config)
    assert tokenized[:] == {"input_ids": [[2, 1]] * 2200, "attention_mask": [[1, 1]] * 2200}
    assert "Filtered out 2200/4400 examples" in caplog.text


def test_batched_text_bake_all_rejected_split_fails_loud(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    config = PreprocessingConfig(model_name_or_path=MODEL, max_length=32, mode="text", num_proc=2, append_eos=False)
    dataset = Dataset.from_dict({"text": ["", " \n\t ", "", "  "]})
    with pytest.raises(ValueError, match=r"Every example in the 'train' split was dropped.*\(4 → 0\)"):
        tokenize_dataset(dataset, _tokenizer(), config)


def test_batched_empty_input_stays_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    config = PreprocessingConfig(model_name_or_path=MODEL, max_length=32, mode="text", num_proc=2)
    tokenized = tokenize_dataset(Dataset.from_dict({"text": []}), _tokenizer(), config)
    assert len(tokenized) == 0
    assert tokenized.column_names == []


def test_unpacked_batched_columns_match_scalar_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = _tokenizer()
    config = PreprocessingConfig(model_name_or_path=MODEL, max_length=32, mode="text", num_proc=1)
    texts = ["", " \n\t ", "alpha", "beta gamma"]
    dataset = Dataset.from_dict({"text": texts})
    scalar = tokenize_dataset(dataset, _ScalarTokenizer(tokenizer), config)
    batched = tokenize_dataset(dataset, tokenizer, config)
    assert batched.features == scalar.features
    assert batched[:] == scalar[:]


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


def test_packed_artifact_with_a_fully_rejected_shard_matches_scalar_tokenizer(tmp_path, monkeypatch):
    """Packing sees only the survivor stream, so its global chunk boundaries must not move with the worker split."""
    tokenizer = _tokenizer()
    scalar_config = PreprocessingConfig(
        model_name_or_path=MODEL, max_length=32, mode="text", pack_sequences=True, packing_strategy="bfd", num_proc=1
    )
    batched_config = PreprocessingConfig(
        model_name_or_path=MODEL, max_length=32, mode="text", pack_sequences=True, packing_strategy="bfd", num_proc=4
    )
    dataset = Dataset.from_dict({"text": [""] * 2200 + ["alpha beta gamma"] * 2200})
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "scalar"))
    scalar = preprocess_dataset(dataset, _ScalarTokenizer(tokenizer), scalar_config)["train"]
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "batched"))
    batched = preprocess_dataset(dataset, tokenizer, batched_config)["train"]
    assert list(batched) == list(scalar)


def test_packed_text_bake_hands_the_packer_only_input_ids(tmp_path, monkeypatch):
    """A packed raw-text bake discards the mask, so the bake must never build it: only input_ids reaches packing."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))

    seen = {}
    real_pack = preparation.coordinated_pack

    def spy(rows, **kwargs):
        seen["columns"] = list(rows.column_names)
        return real_pack(rows, **kwargs)

    monkeypatch.setattr(preparation, "coordinated_pack", spy)
    config = PreprocessingConfig(
        model_name_or_path=MODEL, max_length=32, mode="text", pack_sequences=True, packing_strategy="bfd", num_proc=1
    )
    baked = preprocess_dataset(Dataset.from_dict({"text": ["alpha beta gamma"] * 40}), _tokenizer(), config)
    assert seen["columns"] == ["input_ids"]
    assert "attention_mask" not in baked["train"].column_names


def test_maskless_rows_are_the_masked_rows_without_their_mask():
    tokenizer = _tokenizer()
    texts = ["", " \n\t ", None, 42, b"bytes", "alpha " * 5000, "beta gamma"]
    masked = build_batched_text_row_processor(tokenizer, 4096)({"text": texts})
    maskless = build_batched_text_row_processor(tokenizer, 4096, emit_attention_mask=False)({"text": texts})
    assert maskless == {"input_ids": masked["input_ids"]}


def test_maskless_batch_drops_documents_that_encode_to_no_ids():
    """Acceptance is one rule: an empty finalized ids list is dropped with or without a mask to look at."""
    batch = build_batched_text_row_processor(_tokenizer(), 32, append_eos=False, emit_attention_mask=False)
    assert batch({"text": [" \n\t ", "alpha"]}) == {"input_ids": [[2]]}
    eos_batch = build_batched_text_row_processor(_tokenizer(), 32, emit_attention_mask=False)
    assert eos_batch({"text": [" \n\t ", "alpha"]}) == {"input_ids": [[1], [2, 1]]}
    assert build_batched_text_row_processor(_tokenizer(), 32, emit_attention_mask=False)({"text": ["", None]}) == {
        "input_ids": []
    }


def test_direct_tokenize_keeps_the_mask_even_when_the_config_packs(tmp_path, monkeypatch):
    """The standalone tokenization row shares a packing config but never packs: its schema keeps both columns."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    config = PreprocessingConfig(
        model_name_or_path=MODEL, max_length=32, mode="text", pack_sequences=True, packing_strategy="bfd", num_proc=1
    )
    tokenized = tokenize_dataset(Dataset.from_dict({"text": ["alpha", "", "beta gamma"]}), _tokenizer(), config)
    assert tokenized.column_names == ["input_ids", "attention_mask"]
    assert tokenized.data.schema.field("input_ids").type == pa.list_(pa.int32())
    assert tokenized.data.schema.field("attention_mask").type == pa.list_(pa.int8())


def test_maskless_schema_is_one_typed_column_even_from_an_all_rejected_shard(tmp_path, monkeypatch):
    """An all-rejected worker writes a typed empty shard; the joined artifact must still be one ``list<int32>``."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    config = PreprocessingConfig(model_name_or_path=MODEL, max_length=32, mode="text", num_proc=2)
    dataset = Dataset.from_dict({"text": [""] * 2200 + ["alpha"] * 2200})
    tokenized = tokenize_dataset(dataset, _tokenizer(), config, emit_attention_mask=False)
    assert tokenized.column_names == ["input_ids"]
    assert tokenized.data.schema.field("input_ids").type == pa.list_(pa.int32())
    assert tokenized["input_ids"][:] == [[2, 1]] * 2200


def test_maskless_all_rejected_split_fails_loud(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    config = PreprocessingConfig(model_name_or_path=MODEL, max_length=32, mode="text", num_proc=2, append_eos=False)
    dataset = Dataset.from_dict({"text": ["", " \n\t ", "", "  "]})
    with pytest.raises(ValueError, match=r"Every example in the 'train' split was dropped.*\(4 → 0\)"):
        tokenize_dataset(dataset, _tokenizer(), config, emit_attention_mask=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
