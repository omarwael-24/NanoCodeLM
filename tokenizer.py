"""Unified tokenizer wrapper supporting tiktoken GPT-2 and custom Python BPE."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Sequence

from config import TokenizerConfig


class BaseTokenizer(ABC):
    """Common interface for GPT-2 and custom Python BPE tokenizers."""

    kind: str
    eot_token: str = "<|endoftext|>"

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Total vocabulary size including special tokens."""

    @property
    @abstractmethod
    def eot_token_id(self) -> int:
        """Integer ID of the end-of-text document delimiter."""

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Encode a string (including `<|endoftext|>` delimiters) to token IDs."""

    @abstractmethod
    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        """Decode a sequence of token IDs back to a Python string."""

    def save(self, path: str | Path) -> Path | None:
        """Persist tokenizer state if applicable (no-op for pretrained tiktoken)."""
        return None


class TiktokenGPT2Tokenizer(BaseTokenizer):
    """Wrapper around OpenAI's tiktoken GPT-2 BPE tokenizer (50,257 vocab)."""

    kind = "gpt2"

    def __init__(self, eot_token: str = "<|endoftext|>") -> None:
        import tiktoken

        self.eot_token = eot_token
        self._enc = tiktoken.get_encoding("gpt2")
        self._eot_id = self._enc.encode(eot_token, allowed_special={eot_token})[0]

    @property
    def vocab_size(self) -> int:
        return int(self._enc.n_vocab)

    @property
    def eot_token_id(self) -> int:
        return int(self._eot_id)

    def encode(self, text: str) -> list[int]:
        return list(self._enc.encode(text, allowed_special={self.eot_token}))

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        ids = list(token_ids)
        if skip_special_tokens:
            ids = [tid for tid in ids if tid != self._eot_id]
        return self._enc.decode(ids)


class CustomPythonBPETokenizer(BaseTokenizer):
    """Byte-level BPE tokenizer trained strictly on the training Python split.

    Uses HuggingFace `tokenizers` with ByteLevel pre-tokenization and decoding so
    significant Python whitespace/indentation round-trips losslessly with zero UNKs.
    """

    kind = "custom_bpe"

    def __init__(self, hf_tokenizer, eot_token: str = "<|endoftext|>") -> None:
        self._tok = hf_tokenizer
        self.eot_token = eot_token
        eot_id = self._tok.token_to_id(eot_token)
        if eot_id is None:
            raise ValueError(f"Special token '{eot_token}' not found in tokenizer vocabulary.")
        self._eot_id = int(eot_id)

    @classmethod
    def train_from_texts(
        cls,
        train_texts: Iterable[str],
        vocab_size: int = 8192,
        min_frequency: int = 2,
        eot_token: str = "<|endoftext|>",
    ) -> "CustomPythonBPETokenizer":
        """Train a byte-level BPE tokenizer strictly on `train_texts`."""
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=[eot_token],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tokenizer.train_from_iterator(train_texts, trainer=trainer)
        return cls(tokenizer, eot_token=eot_token)

    @classmethod
    def from_file(
        cls, path: str | Path, eot_token: str = "<|endoftext|>"
    ) -> "CustomPythonBPETokenizer":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(path))
        return cls(tok, eot_token=eot_token)

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    @property
    def eot_token_id(self) -> int:
        return self._eot_id

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text).ids)

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(list(token_ids), skip_special_tokens=skip_special_tokens)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(out_path))
        return out_path


def build_tokenizer(
    cfg: TokenizerConfig,
    train_texts: Iterable[str] | None = None,
    save_path: str | Path | None = None,
) -> BaseTokenizer:
    """Instantiate, load, or train the configured tokenizer.

    When `cfg.kind == "custom_bpe"`, loads from `cfg.tokenizer_path` if provided and
    present; otherwise trains strictly on `train_texts` and saves to `save_path`.
    """
    if cfg.kind == "gpt2":
        return TiktokenGPT2Tokenizer(eot_token=cfg.eot_token)

    if cfg.kind == "custom_bpe":
        if cfg.tokenizer_path is not None and Path(cfg.tokenizer_path).exists():
            return CustomPythonBPETokenizer.from_file(
                cfg.tokenizer_path, eot_token=cfg.eot_token
            )
        if train_texts is None:
            raise ValueError(
                "CustomPythonBPETokenizer requires either an existing `tokenizer_path` "
                "or `train_texts` (training split only) to train from scratch."
            )
        tok = CustomPythonBPETokenizer.train_from_texts(
            train_texts=train_texts,
            vocab_size=cfg.vocab_size,
            min_frequency=cfg.min_frequency,
            eot_token=cfg.eot_token,
        )
        if save_path is not None:
            saved = tok.save(save_path)
            cfg.tokenizer_path = str(saved)
        return tok

    raise ValueError(f"Unsupported tokenizer kind: {cfg.kind}")
