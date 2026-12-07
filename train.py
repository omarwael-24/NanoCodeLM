"""Production-quality research training script for AgentCraft GPT ablations.

Features:
  - Mixed precision (`torch.amp.autocast` + `GradScaler`) optimized for Colab T4 GPUs
  - Linear warmup + Cosine Annealing learning rate schedule
  - Proper AdamW weight decay groups (2D+ weights decayed; 1D biases/norms excluded)
  - Global gradient norm logging + gradient clipping (`max_norm=1.0`)
  - Leak-free document-level Train/Val split & custom BPE trained strictly on Train
  - Periodic validation logging Val Loss, Val Perplexity, and exact Bits-Per-Byte (BPB)
  - Structured JSON/CSV metrics logging and best-checkpoint saving
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import PRESET_NAMES, ExperimentConfig, get_preset_config
from dataset import ChunkedTokenDataset, load_and_split_corpus, prepare_tokenized_corpus
from model import CausalLM, build_model
from tokenizer import build_tokenizer


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_amp_settings(
    precision: str, device: torch.device
) -> tuple[bool, torch.dtype, bool]:
    """Return `(use_amp, amp_dtype, use_grad_scaler)` appropriate for the device."""
    if device.type != "cuda" or precision == "fp32":
        return False, torch.float32, False
    if precision == "fp16":
        return True, torch.float16, True
    if precision == "bf16":
        return True, torch.bfloat16, False
    # Auto: prefer bf16 on Ampere+, fp16 + GradScaler on Turing/T4 GPUs.
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def compute_lr(
    step: int,
    max_steps: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine annealing decay down to `min_lr`."""
    if warmup_steps > 0 and step < warmup_steps:
        return lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (lr - min_lr) * cosine_decay


def compute_bpb(total_nll_nats: float, total_bytes: int) -> float:
    """Convert total negative log-likelihood in nats to Bits-Per-Byte (BPB)."""
    if total_bytes <= 0:
        raise ValueError(f"total_bytes must be positive, got {total_bytes}.")
    return total_nll_nats / (math.log(2.0) * float(total_bytes))


@torch.no_grad()
def evaluate_model(
    model: CausalLM,
    val_loader: DataLoader,
    val_num_bytes: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float | int]:
    """Evaluate exact Validation Loss, Perplexity, and Bits-Per-Byte over all val tokens."""
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0

    try:
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                logits, _ = model(x, targets=y)
                nll_sum = F.cross_entropy(
                    logits.float().view(-1, logits.size(-1)),
                    y.view(-1),
                    ignore_index=-1,
                    reduction="sum",
                )
            valid_tokens = int((y != -1).sum().item())
            total_nll += float(nll_sum.item())
            total_tokens += valid_tokens
    finally:
        if was_training:
            model.train()

    mean_loss = total_nll / max(1, total_tokens)
    ppl = math.exp(min(mean_loss, 50.0))
    bpb = compute_bpb(total_nll, val_num_bytes)

    return {
        "val_loss": mean_loss,
        "val_ppl": ppl,
        "val_bpb": bpb,
        "val_tokens_evaluated": total_tokens,
    }


def _cycle_dataloader(loader: DataLoader):
    """Infinitely iterate over a DataLoader across epochs."""
    while True:
        for batch in loader:
            yield batch


def save_metrics_csv(
    path: Path,
    train_history: list[dict[str, Any]],
    eval_history: list[dict[str, Any]],
) -> None:
    """Write combined step-level training & validation metrics to CSV."""
    eval_by_step = {row["step"]: row for row in eval_history}
    train_by_step = {row["step"]: row for row in train_history}
    all_steps = sorted(set(train_by_step.keys()) | set(eval_by_step.keys()))

    fieldnames = [
        "step",
        "tokens_seen",
        "elapsed_sec",
        "lr",
        "train_loss",
        "grad_norm",
        "tokens_per_sec",
        "val_loss",
        "val_ppl",
        "val_bpb",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for step in all_steps:
            t_row = train_by_step.get(step, {})
            e_row = eval_by_step.get(step, {})
            writer.writerow(
                {
                    "step": step,
                    "tokens_seen": e_row.get("tokens_seen", t_row.get("tokens_seen", "")),
                    "elapsed_sec": e_row.get("elapsed_sec", t_row.get("elapsed_sec", "")),
                    "lr": t_row.get("lr", ""),
                    "train_loss": t_row.get("train_loss", ""),
                    "grad_norm": t_row.get("grad_norm", ""),
                    "tokens_per_sec": t_row.get("tokens_per_sec", ""),
                    "val_loss": e_row.get("val_loss", ""),
                    "val_ppl": e_row.get("val_ppl", ""),
                    "val_bpb": e_row.get("val_bpb", ""),
                }
            )


def run_training(config: ExperimentConfig) -> dict[str, Any]:
    """Execute a complete reproducible training and validation run."""
    set_seed(config.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = resolve_amp_settings(config.train.precision, device)

    exp_dir = Path(config.train.output_dir) / config.train.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Experiment: {config.train.exp_name} ===")
    print(
        f"Device: {device} | Arch: {config.model.arch} | Tokenizer: {config.tokenizer.kind} "
        f"| AMP: {use_amp} ({amp_dtype}) | Seed: {config.train.seed}"
    )

    # 1. Leak-free document-level split BEFORE tokenizer training or encoding.
    train_docs, val_docs = load_and_split_corpus(
        data_path=config.train.data_path,
        val_fraction=config.train.val_fraction,
        seed=config.train.seed,
        eot_token=config.tokenizer.eot_token,
        deduplicate=True,
    )

    # 2. Build tokenizer (custom BPE trained strictly on train_docs).
    tok_save_path = exp_dir / "tokenizer.json" if config.tokenizer.kind == "custom_bpe" else None
    tokenizer = build_tokenizer(
        cfg=config.tokenizer,
        train_texts=train_docs,
        save_path=tok_save_path,
    )
    config.tokenizer.vocab_size = tokenizer.vocab_size
    config.model.vocab_size = tokenizer.vocab_size

    # 3. Tokenize splits and construct fixed chunked datasets.
    corpus = prepare_tokenized_corpus(train_docs, val_docs, tokenizer)
    train_dataset = ChunkedTokenDataset(
        tokens=corpus.train_tokens,
        block_size=config.model.block_size,
        stride=config.train.stride or config.model.block_size,
        random_offset=config.train.random_offset,
        include_remainder=False,
        pad_token_id=tokenizer.eot_token_id,
        seed=config.train.seed,
    )
    val_dataset = ChunkedTokenDataset(
        tokens=corpus.val_tokens,
        block_size=config.model.block_size,
        stride=config.model.block_size,
        random_offset=False,
        include_remainder=True,
        pad_token_id=tokenizer.eot_token_id,
        seed=config.train.seed,
    )

    dl_generator = torch.Generator()
    dl_generator.manual_seed(config.train.seed)
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=min(config.train.batch_size, len(train_dataset)),
        shuffle=True,
        drop_last=len(train_dataset) >= config.train.batch_size,
        num_workers=config.train.num_workers,
        pin_memory=pin_memory,
        generator=dl_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=config.train.num_workers,
        pin_memory=pin_memory,
    )

    # 4. Build model and log parameter breakdown.
    model = build_model(config.model).to(device)
    param_info = model.parameter_breakdown()
    print(
        f"Parameters: {param_info['total_params']:,} ({param_info['total_params_m']:.2f}M) | "
        f"Embeddings: {param_info['embedding_pct']:.2f}% | "
        f"Transformer Blocks: {param_info['transformer_pct']:.2f}%"
    )
    print(
        f"Corpus: {corpus.train_num_docs:,} train docs ({len(corpus.train_tokens):,} tok, "
        f"{corpus.train_tokens_per_byte:.4f} tok/B) | "
        f"{corpus.val_num_docs:,} val docs ({len(corpus.val_tokens):,} tok, "
        f"{corpus.val_tokens_per_byte:.4f} tok/B)"
    )

    # Save resolved config before training starts.
    config.save_json(exp_dir / "config.json")

    # 5. AdamW optimizer with decoupled weight decay (2D+ weights only).
    param_groups = model.configure_optimizer_param_groups(config.train.weight_decay)
    fused_available = device.type == "cuda" and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config.train.lr,
        betas=(config.train.beta1, config.train.beta2),
        fused=fused_available,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    train_history: list[dict[str, Any]] = []
    eval_history: list[dict[str, Any]] = []

    # Step 0 baseline evaluation (verifies ~ln(V) initial cross-entropy loss).
    t0 = time.perf_counter()
    init_eval = evaluate_model(
        model, val_loader, corpus.val_num_bytes, device, use_amp, amp_dtype
    )
    init_eval_record = {
        "step": 0,
        "tokens_seen": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        **init_eval,
    }
    eval_history.append(init_eval_record)
    expected_init_loss = math.log(config.model.vocab_size)
    print(
        f"[Step    0] Val Loss: {init_eval['val_loss']:.4f} (expected ~ln(V)={expected_init_loss:.4f}) | "
        f"Val PPL: {init_eval['val_ppl']:.2f} | Val BPB: {init_eval['val_bpb']:.4f}"
    )

    best_val_loss = init_eval["val_loss"]
    best_val_ppl = init_eval["val_ppl"]
    best_val_bpb = init_eval["val_bpb"]
    best_step = 0
    best_ckpt_path = exp_dir / "best_model.pt"

    def _save_best_checkpoint(step: int, val_metrics: dict[str, Any]) -> None:
        torch.save(
            {
                "step": step,
                "model_state_dict": model.state_dict(),
                "config": config.to_dict(),
                "parameter_breakdown": param_info,
                "val_metrics": val_metrics,
            },
            best_ckpt_path,
        )

    _save_best_checkpoint(0, init_eval)

    # 6. Main optimization loop.
    model.train()
    batch_iter = _cycle_dataloader(train_loader)
    tokens_seen = 0
    grad_norms: list[float] = []
    interval_tokens = 0
    interval_t0 = time.perf_counter()

    for step in range(1, config.train.max_steps + 1):
        lr = compute_lr(
            step=step - 1,
            max_steps=config.train.max_steps,
            lr=config.train.lr,
            min_lr=config.train.min_lr,
            warmup_steps=config.train.warmup_steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        step_tokens = 0

        for _ in range(config.train.grad_accum_steps):
            x, y = next(batch_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            step_tokens += int((y != -1).sum().item())

            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                _, loss = model(x, targets=y)
                assert loss is not None
                scaled_loss = loss / config.train.grad_accum_steps

            accum_loss += float(loss.item()) / config.train.grad_accum_steps
            scaler.scale(scaled_loss).backward()

        scaler.unscale_(optimizer)
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=config.train.grad_clip
        )
        grad_norm = float(grad_norm_tensor.item())
        grad_norms.append(grad_norm)

        scaler.step(optimizer)
        scaler.update()

        tokens_seen += step_tokens
        interval_tokens += step_tokens

        should_log = (
            step == 1
            or step % config.train.log_interval == 0
            or step == config.train.max_steps
        )
        if should_log:
            now = time.perf_counter()
            dt = max(now - interval_t0, 1e-6)
            tok_per_sec = interval_tokens / dt
            interval_tokens = 0
            interval_t0 = now
            train_record = {
                "step": step,
                "tokens_seen": tokens_seen,
                "elapsed_sec": round(now - t0, 3),
                "lr": lr,
                "train_loss": accum_loss,
                "grad_norm": grad_norm,
                "tokens_per_sec": round(tok_per_sec, 1),
            }
            train_history.append(train_record)
            print(
                f"[Step {step:4d}/{config.train.max_steps}] "
                f"Train Loss: {accum_loss:.4f} | Grad Norm: {grad_norm:.3f} | "
                f"LR: {lr:.2e} | {tok_per_sec:,.0f} tok/s"
            )

        should_eval = (
            step % config.train.eval_interval == 0 or step == config.train.max_steps
        )
        if should_eval:
            val_metrics = evaluate_model(
                model, val_loader, corpus.val_num_bytes, device, use_amp, amp_dtype
            )
            eval_record = {
                "step": step,
                "tokens_seen": tokens_seen,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                **val_metrics,
            }
            eval_history.append(eval_record)
            marker = ""
            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = float(val_metrics["val_loss"])
                best_val_ppl = float(val_metrics["val_ppl"])
                best_val_bpb = float(val_metrics["val_bpb"])
                best_step = step
                _save_best_checkpoint(step, val_metrics)
                marker = " *best*"
            print(
                f"  -> Eval @ Step {step:4d} | Val Loss: {val_metrics['val_loss']:.4f} | "
                f"Val PPL: {val_metrics['val_ppl']:.2f} | Val BPB: {val_metrics['val_bpb']:.4f}{marker}"
            )

    total_time = time.perf_counter() - t0
    final_eval = eval_history[-1]

    metrics_payload: dict[str, Any] = {
        "exp_name": config.train.exp_name,
        "device": str(device),
        "config": config.to_dict(),
        "parameter_breakdown": param_info,
        "dataset_stats": corpus.summary_dict(),
        "summary": {
            "expected_init_loss": round(expected_init_loss, 4),
            "initial_val_loss": round(float(init_eval["val_loss"]), 4),
            "best_step": best_step,
            "best_val_loss": round(best_val_loss, 4),
            "best_val_ppl": round(best_val_ppl, 3),
            "best_val_bpb": round(best_val_bpb, 4),
            "final_val_loss": round(float(final_eval["val_loss"]), 4),
            "final_val_ppl": round(float(final_eval["val_ppl"]), 3),
            "final_val_bpb": round(float(final_eval["val_bpb"]), 4),
            "mean_grad_norm": round(float(np.mean(grad_norms)), 4) if grad_norms else 0.0,
            "max_grad_norm": round(float(np.max(grad_norms)), 4) if grad_norms else 0.0,
            "std_grad_norm": round(float(np.std(grad_norms)), 4) if grad_norms else 0.0,
            "total_tokens_seen": tokens_seen,
            "total_time_sec": round(total_time, 2),
            "best_checkpoint": str(best_ckpt_path),
        },
        "train_history": train_history,
        "eval_history": eval_history,
    }

    metrics_json_path = exp_dir / "metrics.json"
    with metrics_json_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    save_metrics_csv(exp_dir / "metrics.csv", train_history, eval_history)
    print(f"Saved metrics to {metrics_json_path} and best checkpoint to {best_ckpt_path}")
    return metrics_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train AgentCraft GPT / Llama causal LM with controlled ablation support."
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=PRESET_NAMES,
        default=None,
        help="Load a predefined controlled ablation preset.",
    )
    parser.add_argument("--arch", type=str, choices=("gpt2", "llama"), default=None)
    parser.add_argument(
        "--tokenizer", type=str, choices=("gpt2", "custom_bpe"), default=None
    )
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--tokenizer-path", type=str, default=None)
    parser.add_argument("--n-embd", type=int, default=None)
    parser.add_argument("--n-head", type=int, default=None)
    parser.add_argument("--n-layer", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--ffn-hidden-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)

    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--val-fraction", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--no-random-offset", action="store_true")
    parser.add_argument(
        "--precision",
        type=str,
        choices=("auto", "fp16", "bf16", "fp32"),
        default=None,
    )
    parser.add_argument("--num-workers", type=int, default=None)
    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    """Resolve an `ExperimentConfig` from CLI arguments and optional preset."""
    cfg = get_preset_config(args.preset) if args.preset else ExperimentConfig()

    # Apply tokenizer overrides first.
    if args.tokenizer is not None:
        cfg.tokenizer.kind = args.tokenizer
    if args.vocab_size is not None:
        cfg.tokenizer.vocab_size = args.vocab_size
    elif cfg.tokenizer.kind == "gpt2":
        cfg.tokenizer.vocab_size = 50257
    elif args.tokenizer == "custom_bpe" and cfg.tokenizer.vocab_size == 50257:
        cfg.tokenizer.vocab_size = 8192
    if args.tokenizer_path is not None:
        cfg.tokenizer.tokenizer_path = args.tokenizer_path

    # Recompute ModelConfig if arch or dimensions were overridden.
    arch = args.arch or cfg.model.arch
    n_embd = args.n_embd if args.n_embd is not None else cfg.model.n_embd
    n_head = args.n_head if args.n_head is not None else cfg.model.n_head
    n_layer = args.n_layer if args.n_layer is not None else cfg.model.n_layer
    block_size = args.block_size if args.block_size is not None else cfg.model.block_size
    dropout = args.dropout if args.dropout is not None else cfg.model.dropout

    ffn_hidden = args.ffn_hidden_dim
    if ffn_hidden is None and args.arch is None and args.n_embd is None:
        ffn_hidden = cfg.model.ffn_hidden_dim

    from config import ModelConfig

    cfg.model = ModelConfig(
        arch=arch,
        vocab_size=cfg.tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        block_size=block_size,
        dropout=dropout,
        ffn_hidden_dim=ffn_hidden,
    )

    # Apply training overrides.
    train_override_map = {
        "data_path": args.data_path,
        "output_dir": args.output_dir,
        "exp_name": args.exp_name,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "max_steps": args.max_steps,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "eval_interval": args.eval_interval,
        "log_interval": args.log_interval,
        "stride": args.stride,
        "precision": args.precision,
        "num_workers": args.num_workers,
    }
    for attr, val in train_override_map.items():
        if val is not None:
            setattr(cfg.train, attr, val)

    if args.no_random_offset:
        cfg.train.random_offset = False

    if args.exp_name is None and args.preset is None:
        tok_tag = "50k" if cfg.tokenizer.kind == "gpt2" else f"{cfg.tokenizer.vocab_size // 1000}k"
        cfg.train.exp_name = f"{cfg.model.arch}_{tok_tag}"

    return cfg


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = config_from_args(args)
    run_training(cfg)


if __name__ == "__main__":
    main()
