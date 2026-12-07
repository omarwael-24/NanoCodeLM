"""Dataclass-based configuration for AgentCraft GPT experiments and ablations."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

ArchType = Literal["gpt2", "llama"]
TokenizerKind = Literal["gpt2", "custom_bpe"]
PrecisionType = Literal["auto", "fp16", "bf16", "fp32"]


def compute_swiglu_hidden_dim(n_embd: int, multiple_of: int = 64) -> int:
    """Compute Llama-style SwiGLU hidden dim (~8/3 * d_model, rounded up to multiple_of).

    For d_model=384 -> 1024 (exact FFN parameter match to 4*d_model GELU MLP).
    For d_model=512 -> 1408 (yields ~29.89M total params at 8 layers, 8k vocab).
    """
    raw = (8.0 / 3.0) * n_embd
    return int(math.ceil(raw / multiple_of) * multiple_of)


@dataclass
class ModelConfig:
    """Transformer language model architecture hyperparameters."""

    arch: ArchType = "gpt2"
    vocab_size: int = 50257
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    block_size: int = 256
    dropout: float = 0.1
    ffn_hidden_dim: int | None = None
    bias: bool | None = None
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if self.arch not in ("gpt2", "llama"):
            raise ValueError(f"Unsupported arch '{self.arch}'. Expected 'gpt2' or 'llama'.")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})."
            )
        head_dim = self.n_embd // self.n_head
        if self.arch == "llama" and head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires even head_dim, got {head_dim} (n_embd={self.n_embd}, n_head={self.n_head})."
            )
        if self.ffn_hidden_dim is None:
            if self.arch == "gpt2":
                self.ffn_hidden_dim = 4 * self.n_embd
            else:
                self.ffn_hidden_dim = compute_swiglu_hidden_dim(self.n_embd)
        if self.bias is None:
            self.bias = self.arch == "gpt2"


@dataclass
class TokenizerConfig:
    """Tokenizer configuration supporting tiktoken GPT-2 and custom Python BPE."""

    kind: TokenizerKind = "gpt2"
    vocab_size: int = 50257
    eot_token: str = "<|endoftext|>"
    min_frequency: int = 2
    tokenizer_path: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("gpt2", "custom_bpe"):
            raise ValueError(
                f"Unsupported tokenizer kind '{self.kind}'. Expected 'gpt2' or 'custom_bpe'."
            )
        if self.kind == "gpt2":
            self.vocab_size = 50257


@dataclass
class TrainConfig:
    """Training loop, optimizer, scheduler, and data pipeline hyperparameters."""

    data_path: str = "agent_code_input.txt"
    output_dir: str = "results"
    exp_name: str = "gpt2_50k"
    val_fraction: float = 0.1
    seed: int = 42
    batch_size: int = 32
    grad_accum_steps: int = 1
    max_steps: int = 3000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 150
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 250
    log_interval: int = 50
    stride: int | None = None
    random_offset: bool = True
    precision: PrecisionType = "auto"
    num_workers: int = 0

    def __post_init__(self) -> None:
        if not (0.0 < self.val_fraction < 1.0):
            raise ValueError(f"val_fraction must be in (0, 1), got {self.val_fraction}.")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}.")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}.")
        if self.precision not in ("auto", "fp16", "bf16", "fp32"):
            raise ValueError(f"Unsupported precision '{self.precision}'.")


@dataclass
class EvalConfig:
    """Quantitative code generation & AST error analysis hyperparameters."""

    benchmark_path: str = "benchmarks/python_prompts.json"
    temperatures: tuple[float, ...] = (0.2, 0.5, 0.8, 1.0)
    top_ks: tuple[int, ...] = (10, 40, 100)
    max_new_tokens: int = 128
    seed: int = 42
    max_prompts: int | None = None
    prompt_format: Literal["corpus", "raw"] = "corpus"


@dataclass
class ExperimentConfig:
    """Complete serialized configuration for a single experiment run."""

    model: ModelConfig = field(default_factory=ModelConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self) -> None:
        # Keep model vocab_size synchronized with tokenizer vocab_size.
        if self.model.vocab_size != self.tokenizer.vocab_size:
            self.model.vocab_size = self.tokenizer.vocab_size

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        eval_dict = dict(data.get("evaluation", {}))
        if "temperatures" in eval_dict:
            eval_dict["temperatures"] = tuple(eval_dict["temperatures"])
        if "top_ks" in eval_dict:
            eval_dict["top_ks"] = tuple(eval_dict["top_ks"])
        return cls(
            model=ModelConfig(**data.get("model", {})),
            tokenizer=TokenizerConfig(**data.get("tokenizer", {})),
            train=TrainConfig(**data.get("train", {})),
            evaluation=EvalConfig(**eval_dict),
        )

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def get_preset_config(preset: str) -> ExperimentConfig:
    """Return controlled ablation experiment configurations.

    Presets:
      - gpt2_50k: Baseline GPT-2 architecture (30.04M params, 64.56% embeddings).
      - llama_50k: Ablation 1 — Modern Llama-style (RoPE + RMSNorm + SwiGLU, 29.92M params).
      - llama_8k_same_arch: Ablation 2a — Custom 8k Python BPE, same body (13.77M params).
      - llama_8k_matched: Ablation 2b — Custom 8k Python BPE, parameter-reallocated
        into deeper/wider Transformer blocks (8L x 512d, 29.89M params, 14.03% embeddings).
    """
    if preset == "gpt2_50k":
        return ExperimentConfig(
            model=ModelConfig(
                arch="gpt2",
                vocab_size=50257,
                n_embd=384,
                n_head=6,
                n_layer=6,
                block_size=256,
                dropout=0.1,
            ),
            tokenizer=TokenizerConfig(kind="gpt2", vocab_size=50257),
            train=TrainConfig(exp_name="gpt2_50k"),
        )
    if preset == "llama_50k":
        return ExperimentConfig(
            model=ModelConfig(
                arch="llama",
                vocab_size=50257,
                n_embd=384,
                n_head=6,
                n_layer=6,
                block_size=256,
                dropout=0.1,
            ),
            tokenizer=TokenizerConfig(kind="gpt2", vocab_size=50257),
            train=TrainConfig(exp_name="llama_50k"),
        )
    if preset == "llama_8k_same_arch":
        return ExperimentConfig(
            model=ModelConfig(
                arch="llama",
                vocab_size=8192,
                n_embd=384,
                n_head=6,
                n_layer=6,
                block_size=256,
                dropout=0.1,
            ),
            tokenizer=TokenizerConfig(kind="custom_bpe", vocab_size=8192),
            train=TrainConfig(exp_name="llama_8k_same_arch"),
        )
    if preset == "llama_8k_matched":
        return ExperimentConfig(
            model=ModelConfig(
                arch="llama",
                vocab_size=8192,
                n_embd=512,
                n_head=8,
                n_layer=8,
                block_size=256,
                dropout=0.1,
            ),
            tokenizer=TokenizerConfig(kind="custom_bpe", vocab_size=8192),
            train=TrainConfig(exp_name="llama_8k_matched"),
        )

    valid = ", ".join(PRESET_NAMES)
    raise ValueError(f"Unknown preset '{preset}'. Choose from: {valid}.")


PRESET_NAMES: tuple[str, ...] = (
    "gpt2_50k",
    "llama_50k",
    "llama_8k_same_arch",
    "llama_8k_matched",
)
