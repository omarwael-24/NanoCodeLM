"""Leak-free document-level dataset splitting and chunked token dataset pipeline."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import Dataset

from tokenizer import BaseTokenizer


@dataclass
class TokenizedCorpus:
    """Container holding tokenized train/val splits and byte-level accounting."""

    train_tokens: torch.Tensor
    val_tokens: torch.Tensor
    train_num_docs: int
    val_num_docs: int
    train_num_bytes: int
    val_num_bytes: int
    train_docs_preview: list[str]
    val_docs_preview: list[str]

    @property
    def train_tokens_per_byte(self) -> float:
        return len(self.train_tokens) / max(1, self.train_num_bytes)

    @property
    def val_tokens_per_byte(self) -> float:
        return len(self.val_tokens) / max(1, self.val_num_bytes)

    @property
    def val_bytes_per_token(self) -> float:
        return self.val_num_bytes / max(1, len(self.val_tokens))

    def summary_dict(self) -> dict[str, float | int]:
        return {
            "train_num_docs": self.train_num_docs,
            "val_num_docs": self.val_num_docs,
            "train_num_tokens": int(len(self.train_tokens)),
            "val_num_tokens": int(len(self.val_tokens)),
            "train_num_bytes": self.train_num_bytes,
            "val_num_bytes": self.val_num_bytes,
            "train_tokens_per_byte": round(self.train_tokens_per_byte, 6),
            "val_tokens_per_byte": round(self.val_tokens_per_byte, 6),
            "val_bytes_per_token": round(self.val_bytes_per_token, 6),
        }


def split_documents(
    raw_text: str,
    val_fraction: float = 0.1,
    seed: int = 42,
    eot_token: str = "<|endoftext|>",
    deduplicate: bool = True,
) -> tuple[list[str], list[str]]:
    """Split raw corpus into Train/Validation at `<|endoftext|>` document boundaries.

    Splitting happens strictly *before* tokenizer training or encoding, and exact
    duplicate documents are optionally removed prior to shuffling to guarantee
    zero train/validation leakage.
    """
    raw_docs = [doc.strip() for doc in raw_text.split(eot_token) if doc.strip()]
    if len(raw_docs) < 2:
        raise ValueError(
            f"Corpus must contain at least 2 documents separated by '{eot_token}', "
            f"found {len(raw_docs)}."
        )

    if deduplicate:
        seen: set[str] = set()
        docs: list[str] = []
        for doc in raw_docs:
            if doc not in seen:
                seen.add(doc)
                docs.append(doc)
    else:
        docs = raw_docs

    if len(docs) < 2:
        raise ValueError("After deduplication fewer than 2 unique documents remain.")

    rng = random.Random(seed)
    indices = list(range(len(docs)))
    rng.shuffle(indices)

    n_val = max(1, min(len(docs) - 1, int(round(len(docs) * val_fraction))))
    val_indices = set(indices[:n_val])

    train_docs = [docs[i] for i in indices if i not in val_indices]
    val_docs = [docs[i] for i in indices if i in val_indices]
    return train_docs, val_docs


def _doc_hash(doc: str) -> str:
    return hashlib.sha256(doc.strip().encode("utf-8")).hexdigest()


def verify_no_data_leakage(
    train_docs: Sequence[str], val_docs: Sequence[str]
) -> dict[str, int]:
    """Verify strictly zero exact-document overlap between train and val splits."""
    train_hashes = {_doc_hash(d) for d in train_docs}
    val_hashes = {_doc_hash(d) for d in val_docs}
    overlap = train_hashes.intersection(val_hashes)
    if overlap:
        raise AssertionError(
            f"Data leakage detected: {len(overlap)} shared document(s) across train and val!"
        )
    return {
        "train_unique_docs": len(train_hashes),
        "val_unique_docs": len(val_hashes),
        "overlap_count": 0,
    }


def load_and_split_corpus(
    data_path: str | Path,
    val_fraction: float = 0.1,
    seed: int = 42,
    eot_token: str = "<|endoftext|>",
    deduplicate: bool = True,
) -> tuple[list[str], list[str]]:
    """Read raw corpus file and return leak-free `(train_docs, val_docs)`."""
    raw_text = Path(data_path).read_text(encoding="utf-8")
    train_docs, val_docs = split_documents(
        raw_text=raw_text,
        val_fraction=val_fraction,
        seed=seed,
        eot_token=eot_token,
        deduplicate=deduplicate,
    )
    verify_no_data_leakage(train_docs, val_docs)
    return train_docs, val_docs


def encode_documents(
    docs: Sequence[str], tokenizer: BaseTokenizer
) -> tuple[torch.Tensor, int]:
    """Encode documents into a flat 1D token tensor with `<|endoftext|>` separators.

    Byte count is measured on the raw UTF-8 text (`"\\n\\n".join(docs)`), making
    Bits-Per-Byte (BPB) strictly tokenizer-independent and comparable across
    different vocabulary sizes.
    """
    eot_id = tokenizer.eot_token_id
    all_ids: list[int] = []
    for doc in docs:
        ids = tokenizer.encode(doc)
        all_ids.extend(ids)
        all_ids.append(eot_id)

    canonical_text = "\n\n".join(docs)
    num_bytes = len(canonical_text.encode("utf-8"))
    return torch.tensor(all_ids, dtype=torch.long), num_bytes


def prepare_tokenized_corpus(
    train_docs: Sequence[str],
    val_docs: Sequence[str],
    tokenizer: BaseTokenizer,
) -> TokenizedCorpus:
    """Tokenize pre-split train and validation documents with exact byte stats."""
    verify_no_data_leakage(train_docs, val_docs)
    train_tokens, train_bytes = encode_documents(train_docs, tokenizer)
    val_tokens, val_bytes = encode_documents(val_docs, tokenizer)
    return TokenizedCorpus(
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        train_num_docs=len(train_docs),
        val_num_docs=len(val_docs),
        train_num_bytes=train_bytes,
        val_num_bytes=val_bytes,
        train_docs_preview=[d[:120] for d in train_docs[:3]],
        val_docs_preview=[d[:120] for d in val_docs[:3]],
    )


class ChunkedTokenDataset(Dataset):
    """Causal LM dataset fixing the v1 `stride=1` overlapping sliding-window bug.

    Modes:
      - Validation (`random_offset=False`, `stride=block_size`, `include_remainder=True`):
        Deterministic non-overlapping chunks covering every validation token once;
        any final partial chunk is right-padded with target `-1` (`ignore_index`).
      - Training (`random_offset=True`, `stride=block_size` or configurable stride):
        Samples a random start offset within each stride bucket `[idx*stride, (idx+1)*stride)`
        so each epoch sees diverse chunk alignments without 256x redundant memorization.
    """

    def __init__(
        self,
        tokens: torch.Tensor,
        block_size: int,
        stride: int | None = None,
        random_offset: bool = False,
        include_remainder: bool = False,
        pad_token_id: int = 0,
        seed: int = 42,
    ) -> None:
        if tokens.ndim != 1:
            raise ValueError(f"Expected 1D token tensor, got shape {tuple(tokens.shape)}.")
        if len(tokens) < 2:
            raise ValueError(f"Need at least 2 tokens to form (x, y) pairs, got {len(tokens)}.")
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}.")

        self.tokens = tokens.to(dtype=torch.long)
        self.block_size = block_size
        self.stride = block_size if stride is None else stride
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}.")

        self.random_offset = random_offset
        self.include_remainder = include_remainder
        self.pad_token_id = pad_token_id
        self._rng = random.Random(seed)

        # Total predictable target positions is len(tokens) - 1.
        self.max_start = len(self.tokens) - self.block_size - 1
        if self.max_start < 0:
            # Corpus shorter than block_size + 1: fall back to a single padded chunk.
            self.starts = [0]
            self.include_remainder = True
        else:
            self.starts = list(range(0, self.max_start + 1, self.stride))
            if self.include_remainder:
                last_covered = self.starts[-1] + self.block_size
                if last_covered < len(self.tokens) - 1:
                    self.starts.append(last_covered)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[idx]
        if self.random_offset and self.max_start >= 0:
            upper = min(start + self.stride - 1, self.max_start)
            if upper > start:
                start = self._rng.randint(start, upper)

        avail = len(self.tokens) - 1 - start
        if avail >= self.block_size:
            x = self.tokens[start : start + self.block_size]
            y = self.tokens[start + 1 : start + self.block_size + 1]
            return x, y

        # Partial remainder chunk (used in exact full-coverage validation).
        x = torch.full((self.block_size,), self.pad_token_id, dtype=torch.long)
        y = torch.full((self.block_size,), -1, dtype=torch.long)
        x[:avail] = self.tokens[start : start + avail]
        y[:avail] = self.tokens[start + 1 : start + avail + 1]
        return x, y
