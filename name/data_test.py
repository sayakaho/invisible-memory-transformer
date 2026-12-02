"""Tests for data loading source selection."""

from name.config import DataConfig
from name.data import load_data


class _Tokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [int(x) for x in text.split()]


def _cfg() -> DataConfig:
    return DataConfig(
        dataset_name="dataset",
        subset="subset",
        tokenizer_name="tokenizer",
        max_seq_len=2,
        train_ratio=1.0,
        val_ratio=0.0,
        max_train_tokens=6,
    )


def test_load_data_uses_local_full_dataset_when_available(monkeypatch):
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append(kwargs)
        return [{"text": "1 2 3"}, {"text": "4 5 6"}]

    monkeypatch.setattr("name.data.AutoTokenizer.from_pretrained", lambda _: _Tokenizer())
    monkeypatch.setattr("name.data.load_dataset", load_dataset)

    dataset, _ = load_data(_cfg(), split="train")

    assert len(dataset) == 2
    assert calls == [{"split": "train", "download_config": calls[0]["download_config"]}]
    assert calls[0]["download_config"].local_files_only is True


def test_load_data_raises_when_local_full_dataset_is_missing(monkeypatch):
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append(kwargs)
        raise FileNotFoundError("local cache missing")

    monkeypatch.setattr("name.data.AutoTokenizer.from_pretrained", lambda _: _Tokenizer())
    monkeypatch.setattr("name.data.load_dataset", load_dataset)

    import pytest

    with pytest.raises(FileNotFoundError):
        load_data(_cfg(), split="train")

    assert calls[0]["download_config"].local_files_only is True


def test_load_data_uses_streaming_when_requested(monkeypatch):
    calls = []

    def load_dataset(*args, **kwargs):
        calls.append(kwargs)
        return [{"text": "1 2 3"}, {"text": "4 5 6"}]

    cfg = _cfg()
    cfg.use_streaming = True

    monkeypatch.setattr("name.data.AutoTokenizer.from_pretrained", lambda _: _Tokenizer())
    monkeypatch.setattr("name.data.load_dataset", load_dataset)

    dataset, _ = load_data(cfg, split="train")

    assert len(dataset) == 2
    assert calls == [{"split": "train", "streaming": True}]
