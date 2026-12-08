"""Quantitative Python code evaluation and AST error taxonomy suite.

Evaluates a trained NanoCodeLM checkpoint on the 150-prompt Python function benchmark
across a configurable grid of decoding hyperparameters (`temperature` x `top_k`),
extracting generated functions up to stop/dedent boundaries and classifying syntax
errors via Python's `ast.parse()`.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config import ExperimentConfig
from model import build_model
from tokenizer import BaseTokenizer, CustomPythonBPETokenizer, build_tokenizer

ERROR_CATEGORIES: tuple[str, ...] = (
    "indentation_error",
    "unclosed_delimiter",
    "invalid_syntax",
    "empty_or_truncated",
)

STOP_MARKERS: tuple[str, ...] = (
    "<|endoftext|>",
    "\n# Task:",
    "\n# Solution:",
    "\nif __name__",
)

_UNCLOSED_PATTERNS: tuple[str, ...] = (
    "was never closed",
    "unterminated",
    "eof while scanning",
    "eol while scanning",
    "unexpected eof",
    "does not match opening",
)


def extract_generated_function(
    prompt: str,
    completion: str,
    eot_token: str = "<|endoftext|>",
) -> tuple[str, str]:
    """Extract the generated function body up to stop delimiter or top-level dedent.

    Returns:
        `(full_code, generated_body)` where `full_code = prompt + generated_body`.
    """
    text = completion
    markers = (eot_token,) + tuple(m for m in STOP_MARKERS if m != eot_token)
    earliest = len(text)
    for marker in markers:
        idx = text.find(marker)
        if idx != -1 and idx < earliest:
            earliest = idx
    text = text[:earliest]

    lines = text.splitlines(keepends=True)
    body_lines: list[str] = []
    has_indented_body = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            body_lines.append(line)
            continue

        is_indented = line[0] in (" ", "\t")
        is_comment = stripped.startswith("#")

        if is_indented:
            has_indented_body = True
            body_lines.append(line)
            continue

        # Top-level (column-0) line encountered.
        if has_indented_body:
            # Function body has ended (dedent to top-level code/tests/next def).
            if not is_comment:
                break
            # Stop at top-level comments too once the function body started,
            # since corpus examples often follow functions with `# Example:` / `# Test`.
            break

        # Before any indented body has started:
        if stripped.startswith(("def ", "class ", "if __name__", "# Task", "# Solution")):
            # Model skipped the body and jumped to a new top-level block.
            break

        # Keep unindented code line (e.g., `return x` at col 0) so AST classifies
        # it accurately as an IndentationError rather than silently dropping it.
        body_lines.append(line)
        if not is_comment:
            has_indented_body = True

    generated_body = "".join(body_lines).rstrip()
    if generated_body:
        generated_body += "\n"

    prompt_clean = prompt if prompt.endswith("\n") else prompt + "\n"
    full_code = prompt_clean + generated_body
    return full_code, generated_body


def _is_docstring_only_body(stmts: list[ast.stmt]) -> bool:
    """Return True if a FunctionDef AST body has no statements beyond its docstring."""
    if not stmts:
        return True
    if len(stmts) == 1:
        stmt = stmts[0]
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            return True
    return False


def classify_python_syntax(
    full_code: str, generated_body: str
) -> tuple[str, str | None]:
    """Parse `full_code` with `ast.parse()` and classify into our error taxonomy.

    Returns:
        `(label, error_detail)` where `label` is `"valid"` or one of `ERROR_CATEGORIES`:
          1. `"indentation_error"`   — `IndentationError` / `TabError`
          2. `"unclosed_delimiter"`  — unclosed brackets/parentheses/quotes (EOL/EOF)
          3. `"invalid_syntax"`      — malformed operators/expressions/stray syntax tokens
          4. `"empty_or_truncated"`  — empty body or docstring-only function
    """
    non_comment_lines = [
        ln for ln in generated_body.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not non_comment_lines:
        return "empty_or_truncated", "Empty generated body (whitespace/comments only)."

    try:
        tree = ast.parse(full_code)
    except IndentationError as exc:
        return "indentation_error", f"{type(exc).__name__}: {exc.msg}"
    except SyntaxError as exc:
        msg = (exc.msg or str(exc)).lower()
        if any(pat in msg for pat in _UNCLOSED_PATTERNS):
            return "unclosed_delimiter", f"SyntaxError: {exc.msg}"
        return "invalid_syntax", f"SyntaxError: {exc.msg}"

    # Verify the target function actually contains executable statements.
    func_defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if func_defs and _is_docstring_only_body(func_defs[0].body):
        # If non-definition statements were emitted at column 0 right after the
        # docstring, the model failed to indent the function body.
        if len(tree.body) > len(func_defs):
            return (
                "indentation_error",
                "IndentationError: function body emitted at column 0 (unindented after docstring).",
            )
        return "empty_or_truncated", "Function contains only a docstring with no body."

    # Also validate compiler-level syntax rules (e.g., `break` outside loop).
    try:
        compile(tree, "<generated>", "exec")
    except SyntaxError as exc:
        return "invalid_syntax", f"SyntaxError: {exc.msg}"

    return "valid", None


def load_checkpoint_and_tokenizer(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[torch.nn.Module, BaseTokenizer, ExperimentConfig]:
    """Load trained model weights, config, and matching tokenizer from a checkpoint."""
    ckpt_path = Path(checkpoint_path)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ExperimentConfig.from_dict(payload["config"])

    # Resolve custom tokenizer JSON relative to checkpoint directory if moved.
    if config.tokenizer.kind == "custom_bpe":
        tok_path = Path(config.tokenizer.tokenizer_path) if config.tokenizer.tokenizer_path else None
        if tok_path is None or not tok_path.exists():
            sibling_tok = ckpt_path.parent / "tokenizer.json"
            if sibling_tok.exists():
                config.tokenizer.tokenizer_path = str(sibling_tok)
        tokenizer: BaseTokenizer = CustomPythonBPETokenizer.from_file(
            config.tokenizer.tokenizer_path, eot_token=config.tokenizer.eot_token
        )
    else:
        tokenizer = build_tokenizer(config.tokenizer)

    model = build_model(config.model).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, tokenizer, config


def _set_eval_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_evaluation(
    checkpoint_path: str | Path,
    benchmark_path: str | Path = "benchmarks/python_prompts.json",
    temperatures: tuple[float, ...] = (0.2, 0.5, 0.8, 1.0),
    top_ks: tuple[int, ...] = (10, 40, 100),
    max_new_tokens: int = 128,
    max_prompts: int | None = None,
    prompt_format: str = "corpus",
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run quantitative decoding grid evaluation and save JSON/CSV reports."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(checkpoint_path)
    out_dir = Path(output_dir) if output_dir is not None else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, config = load_checkpoint_and_tokenizer(ckpt_path, device)
    prompts: list[dict[str, Any]] = json.loads(
        Path(benchmark_path).read_text(encoding="utf-8")
    )
    if max_prompts is not None:
        prompts = prompts[:max_prompts]

    prompt_key = "prompt" if prompt_format == "corpus" else "raw_prompt"
    grid_results: list[dict[str, Any]] = []
    all_samples: list[dict[str, Any]] = []

    print(
        f"Evaluating {config.train.exp_name} ({config.model.arch}, {config.tokenizer.kind}) "
        f"on {len(prompts)} prompts across {len(temperatures)}x{len(top_ks)} decoding grid..."
    )

    for t_idx, temp in enumerate(temperatures):
        for k_idx, top_k in enumerate(top_ks):
            _set_eval_seed(seed + t_idx * 100 + k_idx)
            counts: Counter[str] = Counter()
            cat_valid: Counter[str] = Counter()
            cat_total: Counter[str] = Counter()

            for item in prompts:
                prompt_text = item[prompt_key]
                prompt_ids = tokenizer.encode(prompt_text)
                if len(prompt_ids) >= model.block_size:
                    prompt_ids = prompt_ids[-(model.block_size - 1) :]
                x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

                gen_ids = model.generate(
                    x,
                    max_new_tokens=max_new_tokens,
                    temperature=temp,
                    top_k=top_k,
                    eos_token_id=tokenizer.eot_token_id,
                )
                new_ids = gen_ids[0, len(prompt_ids) :].tolist()
                completion = tokenizer.decode(new_ids, skip_special_tokens=False)

                full_code, generated_body = extract_generated_function(
                    prompt_text, completion, eot_token=tokenizer.eot_token
                )
                label, detail = classify_python_syntax(full_code, generated_body)

                counts[label] += 1
                category = item["category"]
                cat_total[category] += 1
                if label == "valid":
                    cat_valid[category] += 1

                all_samples.append(
                    {
                        "prompt_id": item["id"],
                        "category": category,
                        "function_name": item["function_name"],
                        "temperature": temp,
                        "top_k": top_k,
                        "classification": label,
                        "error_detail": detail,
                        "generated_body": generated_body,
                    }
                )

            n_total = len(prompts)
            n_valid = counts["valid"]
            validity_rate = 100.0 * n_valid / max(1, n_total)
            error_counts = {cat: int(counts[cat]) for cat in ERROR_CATEGORIES}
            error_rates = {
                cat: round(100.0 * counts[cat] / max(1, n_total), 2)
                for cat in ERROR_CATEGORIES
            }
            per_category_validity = {
                cat: round(100.0 * cat_valid[cat] / max(1, cat_total[cat]), 2)
                for cat in sorted(cat_total.keys())
            }

            cell = {
                "temperature": temp,
                "top_k": top_k,
                "num_prompts": n_total,
                "num_valid": n_valid,
                "syntax_validity_rate": round(validity_rate, 2),
                "error_counts": error_counts,
                "error_rates": error_rates,
                "per_category_validity": per_category_validity,
            }
            grid_results.append(cell)
            print(
                f"  temp={temp:.1f}, top_k={top_k:3d} -> "
                f"Valid: {validity_rate:5.1f}% ({n_valid}/{n_total}) | "
                f"Indent: {error_counts['indentation_error']}, "
                f"Unclosed: {error_counts['unclosed_delimiter']}, "
                f"Syntax: {error_counts['invalid_syntax']}, "
                f"Empty: {error_counts['empty_or_truncated']}"
            )

    best_cell = max(grid_results, key=lambda c: c["syntax_validity_rate"])
    agg_errors = Counter()
    for cell in grid_results:
        for cat in ERROR_CATEGORIES:
            agg_errors[cat] += cell["error_counts"][cat]
    total_invalid = sum(agg_errors.values())
    agg_error_share = {
        cat: round(100.0 * agg_errors[cat] / max(1, total_invalid), 2)
        for cat in ERROR_CATEGORIES
    }

    summary = {
        "exp_name": config.train.exp_name,
        "arch": config.model.arch,
        "tokenizer": config.tokenizer.kind,
        "vocab_size": config.model.vocab_size,
        "checkpoint": str(ckpt_path),
        "benchmark_path": str(benchmark_path),
        "num_prompts": len(prompts),
        "prompt_format": prompt_format,
        "max_new_tokens": max_new_tokens,
        "temperatures": list(temperatures),
        "top_ks": list(top_ks),
        "best_decoding": {
            "temperature": best_cell["temperature"],
            "top_k": best_cell["top_k"],
            "syntax_validity_rate": best_cell["syntax_validity_rate"],
        },
        "mean_syntax_validity_rate": round(
            float(np.mean([c["syntax_validity_rate"] for c in grid_results])), 2
        ),
        "aggregate_error_counts": {cat: int(agg_errors[cat]) for cat in ERROR_CATEGORIES},
        "aggregate_error_share_of_invalid_pct": agg_error_share,
        "grid": grid_results,
    }

    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    samples_path = out_dir / "eval_samples.json"
    samples_path.write_text(json.dumps(all_samples, indent=2) + "\n", encoding="utf-8")

    csv_path = out_dir / "eval_grid.csv"
    fieldnames = [
        "exp_name",
        "temperature",
        "top_k",
        "num_prompts",
        "num_valid",
        "syntax_validity_rate",
        *ERROR_CATEGORIES,
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cell in grid_results:
            writer.writerow(
                {
                    "exp_name": config.train.exp_name,
                    "temperature": cell["temperature"],
                    "top_k": cell["top_k"],
                    "num_prompts": cell["num_prompts"],
                    "num_valid": cell["num_valid"],
                    "syntax_validity_rate": cell["syntax_validity_rate"],
                    **cell["error_counts"],
                }
            )

    print(f"Saved evaluation summary to {summary_path} and CSV grid to {csv_path}")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run NanoCodeLM quantitative Python AST syntax evaluation and error analysis."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a trained checkpoint (`results/<exp>/best_model.pt`).",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="benchmarks/python_prompts.json",
        help="Path to the 150-prompt benchmark JSON.",
    )
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=[0.2, 0.5, 0.8, 1.0],
    )
    parser.add_argument(
        "--top-ks",
        type=int,
        nargs="+",
        default=[10, 40, 100],
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument(
        "--prompt-format",
        type=str,
        choices=("corpus", "raw"),
        default="corpus",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_evaluation(
        checkpoint_path=args.checkpoint,
        benchmark_path=args.benchmark,
        temperatures=tuple(args.temperatures),
        top_ks=tuple(args.top_ks),
        max_new_tokens=args.max_new_tokens,
        max_prompts=args.max_prompts,
        prompt_format=args.prompt_format,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
