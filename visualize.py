"""Publication-quality visualization and Markdown table generator for AgentCraft.

Reads `results/*/metrics.json` and `results/*/eval_summary.json`, generates Matplotlib
figures in `assets/`, and prints populated GitHub-flavored Markdown tables ready to
paste into `README.md`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval import ERROR_CATEGORIES

# Colorblind-safe research palette (Okabe-Ito inspired).
PALETTE: dict[str, str] = {
    "gpt2_50k": "#0072B2",
    "llama_50k": "#D55E00",
    "llama_8k_same_arch": "#009E73",
    "llama_8k_matched": "#CC79A7",
}
FALLBACK_COLORS: list[str] = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

ERROR_LABELS: dict[str, str] = {
    "indentation_error": "IndentationError",
    "unclosed_delimiter": "Unclosed Delimiter (EOL/EOF)",
    "invalid_syntax": "Invalid Syntax / Malformed Ops",
    "empty_or_truncated": "Empty / Truncated Body",
}
ERROR_COLORS: dict[str, str] = {
    "indentation_error": "#E69F00",
    "unclosed_delimiter": "#56B4E9",
    "invalid_syntax": "#D55E00",
    "empty_or_truncated": "#999999",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "figure.dpi": 150,
        }
    )


def _color_for(exp_name: str, idx: int) -> str:
    return PALETTE.get(exp_name, FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])


def load_experiments(
    results_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load all `metrics.json` and `eval_summary.json` files under `results_dir`."""
    metrics_map: dict[str, dict[str, Any]] = {}
    eval_map: dict[str, dict[str, Any]] = {}

    if not results_dir.exists():
        return metrics_map, eval_map

    for exp_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        m_path = exp_dir / "metrics.json"
        if m_path.exists():
            data = json.loads(m_path.read_text(encoding="utf-8"))
            metrics_map[data.get("exp_name", exp_dir.name)] = data
        e_path = exp_dir / "eval_summary.json"
        if e_path.exists():
            data = json.loads(e_path.read_text(encoding="utf-8"))
            eval_map[data.get("exp_name", exp_dir.name)] = data

    return metrics_map, eval_map


def plot_ablation1_architecture(
    metrics_map: dict[str, dict[str, Any]], assets_dir: Path
) -> Path | None:
    """Plot Ablation 1: GPT-2 vs. Llama (Val Loss, Val PPL, Global Gradient Norm)."""
    candidates = [k for k in ("gpt2_50k", "llama_50k") if k in metrics_map]
    if not candidates:
        candidates = list(metrics_map.keys())[:2]
    if not candidates:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    for idx, name in enumerate(candidates):
        m = metrics_map[name]
        color = _color_for(name, idx)
        eval_hist = m.get("eval_history", [])
        train_hist = m.get("train_history", [])

        eval_steps = [e["step"] for e in eval_hist]
        val_losses = [e["val_loss"] for e in eval_hist]
        val_ppls = [e["val_ppl"] for e in eval_hist]

        axes[0].plot(eval_steps, val_losses, marker="o", ms=4, lw=2, color=color, label=name)
        axes[1].plot(eval_steps, val_ppls, marker="o", ms=4, lw=2, color=color, label=name)

        if train_hist:
            t_steps = [t["step"] for t in train_hist]
            g_norms = [t["grad_norm"] for t in train_hist]
            axes[2].plot(t_steps, g_norms, lw=1.6, alpha=0.85, color=color, label=name)

    axes[0].set_title("Validation Loss vs. Steps")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Cross-Entropy Loss (nats)")
    axes[0].legend()

    axes[1].set_title("Validation Perplexity vs. Steps")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("Perplexity (log scale)")
    axes[1].set_yscale("log")
    axes[1].legend()

    axes[2].set_title("Global Gradient Norm Stability")
    axes[2].set_xlabel("Optimizer Step")
    axes[2].set_ylabel("Pre-Clip Global L2 Grad Norm")
    axes[2].legend()

    fig.suptitle("Ablation 1: Architecture Comparison (GPT-2 vs. Llama-Style)", y=1.02, fontweight="bold")
    fig.tight_layout()
    out_path = assets_dir / "ablation1_architecture.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation2_tokenizer_bpb(
    metrics_map: dict[str, dict[str, Any]], assets_dir: Path
) -> Path | None:
    """Plot Ablation 2: Val BPB trajectories, Parameter Allocation, and Best BPB."""
    ordered = [
        k
        for k in ("gpt2_50k", "llama_50k", "llama_8k_same_arch", "llama_8k_matched")
        if k in metrics_map
    ]
    for k in metrics_map:
        if k not in ordered:
            ordered.append(k)
    if not ordered:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    # Panel 1: Val BPB vs Steps
    for idx, name in enumerate(ordered):
        m = metrics_map[name]
        color = _color_for(name, idx)
        eval_hist = m.get("eval_history", [])
        steps = [e["step"] for e in eval_hist]
        bpbs = [e["val_bpb"] for e in eval_hist]
        axes[0].plot(steps, bpbs, marker="o", ms=4, lw=2, color=color, label=name)
    axes[0].set_title("Validation Bits-Per-Byte (BPB)")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("BPB (lower is better)")
    axes[0].legend(fontsize=8.5)

    # Panel 2: Parameter Allocation (Embedding % vs Transformer Block %)
    x = np.arange(len(ordered))
    emb_pcts = [metrics_map[k]["parameter_breakdown"]["embedding_pct"] for k in ordered]
    tf_pcts = [metrics_map[k]["parameter_breakdown"]["transformer_pct"] for k in ordered]
    axes[1].bar(x, emb_pcts, width=0.55, label="Embeddings", color="#E69F00")
    axes[1].bar(x, tf_pcts, width=0.55, bottom=emb_pcts, label="Transformer Blocks", color="#0072B2")
    for i, (ep, tp) in enumerate(zip(emb_pcts, tf_pcts)):
        axes[1].text(i, ep / 2, f"{ep:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        axes[1].text(i, ep + tp / 2, f"{tp:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    axes[1].set_title("Parameter Budget Allocation")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ordered, rotation=20, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Share of Total Parameters (%)")
    axes[1].set_ylim(0, 108)
    axes[1].legend(loc="upper right", fontsize=8.5)

    # Panel 3: Best Val BPB vs Compression Ratio (annotated bars)
    best_bpbs = [metrics_map[k]["summary"]["best_val_bpb"] for k in ordered]
    tok_per_byte = [metrics_map[k]["dataset_stats"]["val_tokens_per_byte"] for k in ordered]
    bar_colors = [_color_for(k, i) for i, k in enumerate(ordered)]
    bars = axes[2].bar(x, best_bpbs, width=0.55, color=bar_colors)
    for bar, bpb, tpb in zip(bars, best_bpbs, tok_per_byte):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{bpb:.3f}\n({tpb:.2f} tok/B)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[2].set_title("Best Val BPB & Token Density")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(ordered, rotation=20, ha="right", fontsize=8.5)
    axes[2].set_ylabel("Best Validation BPB")
    axes[2].set_ylim(0, max(best_bpbs) * 1.25 if best_bpbs else 1.0)

    fig.suptitle(
        "Ablation 2: Tokenizer Efficiency & Embedding Parameter Reallocation",
        y=1.02,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path = assets_dir / "ablation2_tokenizer_bpb.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_eval_syntax_heatmap(
    eval_map: dict[str, dict[str, Any]], assets_dir: Path
) -> Path | None:
    """Plot Syntax Validity Rate (%) heatmaps across Temperature x Top-k."""
    if not eval_map:
        return None

    names = list(eval_map.keys())
    n_models = len(names)
    fig, axes = plt.subplots(1, n_models, figsize=(5.2 * n_models, 4.2), squeeze=False)

    for idx, name in enumerate(names):
        ax = axes[0, idx]
        ev = eval_map[name]
        temps = ev["temperatures"]
        top_ks = ev["top_ks"]
        matrix = np.zeros((len(temps), len(top_ks)), dtype=float)
        cell_lookup = {(c["temperature"], c["top_k"]): c["syntax_validity_rate"] for c in ev["grid"]}

        for i, t in enumerate(temps):
            for j, k in enumerate(top_ks):
                matrix[i, j] = cell_lookup.get((t, k), 0.0)

        im = ax.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")
        ax.set_xticks(range(len(top_ks)))
        ax.set_xticklabels([str(k) for k in top_ks])
        ax.set_yticks(range(len(temps)))
        ax.set_yticklabels([f"{t:.1f}" for t in temps])
        ax.set_xlabel("top_k")
        ax.set_ylabel("temperature")
        ax.set_title(f"{name}\n(best: {ev['best_decoding']['syntax_validity_rate']:.1f}%)")
        ax.grid(False)

        for i in range(len(temps)):
            for j in range(len(top_ks)):
                val = matrix[i, j]
                txt_color = "white" if val > 55 else "black"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontweight="bold")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="AST Valid (%)")

    fig.suptitle("Quantitative Code Evaluation: AST Syntax Validity Rate (%)", y=1.03, fontweight="bold")
    fig.tight_layout()
    out_path = assets_dir / "eval_syntax_heatmap.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_eval_error_taxonomy(
    eval_map: dict[str, dict[str, Any]], assets_dir: Path
) -> Path | None:
    """Plot stacked Error Taxonomy breakdown across evaluated models."""
    if not eval_map:
        return None

    names = list(eval_map.keys())
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(6.5, 2.2 * len(names)), 4.4))

    bottom = np.zeros(len(names), dtype=float)
    for cat in ERROR_CATEGORIES:
        shares = np.array(
            [eval_map[n]["aggregate_error_share_of_invalid_pct"].get(cat, 0.0) for n in names],
            dtype=float,
        )
        ax.bar(
            x,
            shares,
            width=0.5,
            bottom=bottom,
            label=ERROR_LABELS[cat],
            color=ERROR_COLORS[cat],
        )
        for i, val in enumerate(shares):
            if val >= 7.0:
                ax.text(
                    i,
                    bottom[i] + val / 2.0,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if cat != "indentation_error" else "black",
                    fontweight="bold",
                    fontsize=8.5,
                )
        bottom += shares

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Share of Invalid Generations (%)")
    ax.set_ylim(0, 108)
    ax.set_title("AST Error Taxonomy Breakdown (Aggregated Over Decoding Grid)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    fig.tight_layout()
    out_path = assets_dir / "eval_error_taxonomy.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def format_markdown_tables(
    metrics_map: dict[str, dict[str, Any]],
    eval_map: dict[str, dict[str, Any]],
) -> str:
    """Format populated GitHub-flavored Markdown tables from real experiment outputs."""
    sections: list[str] = []

    if metrics_map:
        lines = [
            "### Ablation 1 — Architecture Comparison (GPT-2 vs. Llama-Style)",
            "| Experiment | Arch | Params (M) | Init Val Loss | Best Val Loss | Best Val PPL | Best Val BPB | Mean Grad Norm | Max Grad Norm |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in ("gpt2_50k", "llama_50k"):
            if name not in metrics_map:
                continue
            m = metrics_map[name]
            s = m["summary"]
            p = m["parameter_breakdown"]
            arch = m["config"]["model"]["arch"]
            lines.append(
                f"| `{name}` | `{arch}` | {p['total_params_m']:.2f}M | "
                f"{s['initial_val_loss']:.4f} | {s['best_val_loss']:.4f} | "
                f"{s['best_val_ppl']:.2f} | {s['best_val_bpb']:.4f} | "
                f"{s['mean_grad_norm']:.3f} | {s['max_grad_norm']:.3f} |"
            )
        sections.append("\n".join(lines))

        lines2 = [
            "### Ablation 2 — Tokenizer Efficiency & Parameter Allocation",
            "| Experiment | Tokenizer (Vocab) | Params (M) | Emb % | Block % | Val Tok/Byte | Best Val BPB | Best Syntax Validity |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        ordered = [
            k
            for k in ("gpt2_50k", "llama_50k", "llama_8k_same_arch", "llama_8k_matched")
            if k in metrics_map
        ]
        for k in metrics_map:
            if k not in ordered:
                ordered.append(k)
        for name in ordered:
            m = metrics_map[name]
            s = m["summary"]
            p = m["parameter_breakdown"]
            d = m["dataset_stats"]
            tok = m["config"]["tokenizer"]
            ev_str = (
                f"{eval_map[name]['best_decoding']['syntax_validity_rate']:.1f}%"
                if name in eval_map
                else "TBD"
            )
            lines2.append(
                f"| `{name}` | `{tok['kind']}` ({tok['vocab_size']:,}) | {p['total_params_m']:.2f}M | "
                f"{p['embedding_pct']:.1f}% | {p['transformer_pct']:.1f}% | "
                f"{d['val_tokens_per_byte']:.4f} | {s['best_val_bpb']:.4f} | {ev_str} |"
            )
        sections.append("\n".join(lines2))

    if eval_map:
        lines3 = [
            "### Quantitative Evaluation — AST Syntax Validity & Error Taxonomy",
            "| Experiment | Best `(temp, top_k)` | Best Valid (%) | Mean Valid (%) | Indentation (%) | Unclosed (%) | Invalid Syntax (%) | Empty/Truncated (%) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, ev in eval_map.items():
            best = ev["best_decoding"]
            err = ev["aggregate_error_share_of_invalid_pct"]
            lines3.append(
                f"| `{name}` | `({best['temperature']:.1f}, {best['top_k']})` | "
                f"{best['syntax_validity_rate']:.1f}% | {ev['mean_syntax_validity_rate']:.1f}% | "
                f"{err['indentation_error']:.1f}% | {err['unclosed_delimiter']:.1f}% | "
                f"{err['invalid_syntax']:.1f}% | {err['empty_or_truncated']:.1f}% |"
            )
        sections.append("\n".join(lines3))

    return "\n\n".join(sections)


def run_visualization(
    results_dir: str | Path = "results",
    assets_dir: str | Path = "assets",
) -> list[Path]:
    """Generate all available charts from `results_dir` and print Markdown tables."""
    _configure_style()
    res_path = Path(results_dir)
    out_dir = Path(assets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_map, eval_map = load_experiments(res_path)
    generated: list[Path] = []

    for fn, data in (
        (plot_ablation1_architecture, metrics_map),
        (plot_ablation2_tokenizer_bpb, metrics_map),
        (plot_eval_syntax_heatmap, eval_map),
        (plot_eval_error_taxonomy, eval_map),
    ):
        path = fn(data, out_dir)
        if path is not None:
            generated.append(path)
            print(f"Generated chart: {path}")

    tables = format_markdown_tables(metrics_map, eval_map)
    if tables:
        print("\n" + "=" * 72)
        print("POPULATED MARKDOWN TABLES (copy into README.md)")
        print("=" * 72 + "\n")
        print(tables)
    else:
        print(f"No experiment results found under '{res_path}'. Run train.py and eval.py first.")

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate publication-quality Matplotlib figures and Markdown tables."
    )
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--assets-dir", type=str, default="assets")
    args = parser.parse_args()
    run_visualization(results_dir=args.results_dir, assets_dir=args.assets_dir)


if __name__ == "__main__":
    main()
