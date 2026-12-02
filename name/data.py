"""Data loading: allenai/olmo-mix-1124 wiki subset with document-level splits."""

import hashlib

import torch
from torch.utils.data import Dataset
from datasets import DownloadConfig, load_dataset
from transformers import AutoTokenizer

from .config import DataConfig


def _doc_split_key(text: str) -> int:
    """Deterministic hash for document-level splitting."""
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 10000


class TokenizedDocDataset(Dataset):
    """Concatenates tokenized documents into fixed-length chunks."""

    def __init__(self, token_ids: list[int], max_seq_len: int):
        self.max_seq_len = max_seq_len
        # Trim to exact multiple of (max_seq_len + 1) for input/target alignment
        n_tokens = len(token_ids)
        chunk_size = max_seq_len + 1  # +1 for next-token target
        n_chunks = n_tokens // chunk_size
        self.data = torch.tensor(token_ids[: n_chunks * chunk_size], dtype=torch.long).view(n_chunks, chunk_size)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx]
        return chunk[:-1], chunk[1:]  # input_ids, targets


def load_data(
    cfg: DataConfig, split: str = "train"
) -> tuple[TokenizedDocDataset, AutoTokenizer]:
    """Load and tokenize wiki data with document-level splitting.

    Args:
        cfg: data config.
        split: one of 'train', 'val', 'test'.
    Returns:
        (dataset, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_name)
    tokenizer.model_max_length = int(1e30)

    if cfg.use_streaming:
        ds = load_dataset(cfg.dataset_name, cfg.subset, split="train", streaming=True)
        print("  data source: streaming")
    else:
        ds = load_dataset(
            cfg.dataset_name,
            cfg.subset,
            split="train",
            download_config=DownloadConfig(local_files_only=True),
        )
        print("  data source: local Hugging Face cache")

    # Document-level split via deterministic hashing
    train_bound = int(cfg.train_ratio * 10000)
    val_bound = int((cfg.train_ratio + cfg.val_ratio) * 10000)

    # Token budget for this split
    max_tokens = cfg.max_train_tokens if split == "train" else cfg.max_val_tokens
    last_report = 0

    all_ids: list[int] = []
    for doc in ds:
        text = doc["text"]
        key = _doc_split_key(text)

        if split == "train" and key >= train_bound:
            continue
        elif split == "val" and (key < train_bound or key >= val_bound):
            continue
        elif split == "test" and key < val_bound:
            continue

        ids = tokenizer.encode(text, add_special_tokens=False)
        all_ids.extend(ids)

        # Progress reporting
        n = len(all_ids)
        if n // 1_000_000 > last_report:
            last_report = n // 1_000_000
            target = f"/{max_tokens:,}" if max_tokens else ""
            print(f"  [{split}] {n:,}{target} tokens loaded")

        # Early stop when reaching token budget
        if max_tokens is not None and n >= max_tokens:
            all_ids = all_ids[:max_tokens]
            break

    print(f"  [{split}] done: {len(all_ids):,} tokens")
    dataset = TokenizedDocDataset(all_ids, cfg.max_seq_len)
    return dataset, tokenizer
