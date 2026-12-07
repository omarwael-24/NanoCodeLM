# AgentCraft GPT: Architecture & Parameter Allocation Ablations in Small Python Code LMs

A modular, research-grade PyTorch study of ~30M-parameter decoder-only Transformers trained from scratch on Python source code (`agent_code_input.txt`, 18,612 unique Python task-solution programs, ~11.21 MB UTF-8 / ~4.25M GPT-2 tokens).

---

## 1. Overview & Research Questions

Small language models ($\sim$10M–50M parameters) trained on specialized domains such as Python code face two fundamental design bottlenecks that are often overlooked when scaling down GPT-2 defaults:

1. **RQ1 — Modern vs. Classic Decoder Architecture (`Ablation 1`):**
   At a matched ~30M parameter budget and identical GPT-2 tokenizer, how much do modern Llama-style architectural components (**Rotary Position Embeddings (RoPE)**, **RMSNorm**, and **SwiGLU**) improve validation loss, perplexity, convergence speed, and gradient norm stability over a classic **GPT-2** baseline (Learned Positional Embeddings, Pre-LayerNorm, GELU MLP)?
2. **RQ2 — The Vocabulary Embedding Bottleneck (`Ablation 2`):**
   With OpenAI's general-purpose 50,257-token GPT-2 vocabulary and $d_{\text{model}} = 384$, the tied token embedding matrix alone consumes **19.30M parameters (64.56% of the entire 30.04M model)**, leaving only 35.44% of capacity for the actual Transformer blocks. If we replace the 50k vocabulary with a domain-specific **8,192-token Byte-Level Python BPE** tokenizer (trained strictly on the training split) and reallocate the saved ~15.1M embedding parameters into deeper and wider Transformer blocks ($6\text{L} \times 384\text{d} \rightarrow 8\text{L} \times 512\text{d}$ at the same ~29.9M total budget), how does this affect **Bits-Per-Byte (BPB)** and downstream **AST syntax validity**?

---

## 2. Engineering Fixes from v1 (`Agent_Craft_GPT.ipynb`)

Refactoring the original monolithic Colab notebook exposed three critical research-engineering defects that directly affected optimization stability and evaluation validity:

| Defect in v1 Notebook | Root Cause | Fix Implemented in v2 |
| :--- | :--- | :--- |
| **Step-0 Loss Explosion (`191.29` vs. $\ln(50257) \approx 10.82$)** | PyTorch initializes `nn.Embedding` with $\mathcal{N}(0, 1)$, and weight tying reused that unit-variance matrix as `lm_head`, inflating initial logits by $\sim\sqrt{d_{\text{model}}}$. | Proper GPT-2/Llama initialization in [`model.py`](model.py): $\mathcal{N}(0, 0.02)$ for `Linear`/`Embedding` weights, zero biases, and residual output projections scaled by $0.02 / \sqrt{2 \cdot n_{\text{layer}}}$. Verified by unit tests to start within $\pm 0.4$ of $\ln(V)$. |
| **Train/Validation Leakage & Missing Holdout** | v1 tokenized the entire corpus as one flat sequence with no held-out validation split and no leakage checks. | [`dataset.py`](dataset.py) splits raw code into 90%/10% Train/Val strictly **at `<\|endoftext\|>` document boundaries** prior to tokenization (with SHA-256 zero-overlap verification). Custom 8k Python BPE in [`tokenizer.py`](tokenizer.py) is trained **strictly on the training split**. |
| **`stride=1` Overlapping Sliding Window (`AbsDataset`)** | v1 generated `len(data) - block_size` samples shifted by 1 token, causing every interior token to appear $256\times$ per epoch and invalidating epoch/loss accounting. | [`ChunkedTokenDataset`](dataset.py) uses deterministic non-overlapping chunking (`stride=block_size`, padded final remainder via `ignore_index=-1`) for 100% exact validation coverage, and configurable stride with random-offset window sampling for training. |
| **Optimizer & Evaluation Gaps** | Single-LR `AdamW` decayed 1D biases/LayerNorms; single qualitative `binary_search` prompt failed with malformed syntax (`arr[i:j+1]-+1]`). | [`train.py`](train.py) adds decoupled `AdamW` param groups (2D+ weights only), linear warmup + cosine decay, FP16/BF16 AMP, global grad-norm logging, and tokenizer-independent **BPB**. [`eval.py`](eval.py) benchmarks **150 diverse Python prompts** across 12 `(temperature, top_k)` settings with an automated `ast.parse()` error taxonomy. |

---

## 3. Experimental Setup & Architecture Details

### Controlled Experimental Protocol
All experiments hold the following factors strictly constant:
- **Dataset Split:** Deterministic 90% Train / 10% Validation document-level split (`--seed 42`, zero shared documents).
- **Compute & Step Budget:** `max_steps = 3000`, `batch_size = 32`, `block_size = 256` (`8,192` tokens/step, `24.58M` tokens seen per run), FP16 mixed precision (`torch.amp.autocast` + `GradScaler`) on Google Colab T4.
- **Optimization:** `AdamW` ($\beta_1=0.9, \beta_2=0.95$, weight decay `0.1` on 2D+ matrices only, `0.0` on 1D biases and norms), linear warmup (`150` steps) + cosine annealing (`6e-4` $\rightarrow$ `6e-5`), gradient clipping (`max_norm=1.0`).
- **Cross-Tokenizer Metric (BPB):** Validation loss is converted into exact Bits-Per-Byte over the tokenizer-independent UTF-8 byte length $N_{\text{bytes}}$ of the held-out validation programs:
  $$\text{BPB} = \frac{\sum_{t=1}^{N_{\text{val}}-1} -\ln p_\theta(x_t \mid x_{<t})}{\ln(2) \cdot N_{\text{bytes}}}$$

### Model Configurations & Parameter Allocation
Exact unique parameter counts (accounting for input/output weight tying) computed directly by [`CausalLM.parameter_breakdown()`](model.py):

| Preset | Arch | Tokenizer (Vocab) | Layers ($L$) | $d_{\text{model}}$ | Heads | FFN Dim | Total Params | Embedding Params (%) | Transformer Block Params (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt2_50k` | `gpt2` (PosEmb + LN + GELU) | `tiktoken` GPT-2 (50,257) | 6 | 384 | 6 | 1,536 | 30.04M | 19.40M (**64.56%**) | 10.65M (**35.44%**) |
| `llama_50k` | `llama` (RoPE + RMSNorm + SwiGLU) | `tiktoken` GPT-2 (50,257) | 6 | 384 | 6 | 1,024 | 29.92M | 19.30M (**64.50%**) | 10.62M (**35.50%**) |
| `llama_8k_same_arch` | `llama` (RoPE + RMSNorm + SwiGLU) | Custom Python BPE (8,192) | 6 | 384 | 6 | 1,024 | 13.77M | 3.15M (**22.85%**) | 10.62M (**77.15%**) |
| `llama_8k_matched` | `llama` (RoPE + RMSNorm + SwiGLU) | Custom Python BPE (8,192) | 8 | 512 | 8 | 1,408 | 29.89M | 4.19M (**14.03%**) | 25.70M (**85.97%**) |

> Shrinking the vocabulary from 50,257 to 8,192 frees ~15.1M embedding parameters, allowing `llama_8k_matched` to dedicate **2.42$\times$ more parameters to Transformer blocks** (25.70M vs. 10.62M) at an identical ~29.9M total parameter budget (within 0.1% of `llama_50k`).

---

## 4. Ablation Study Results

> **Integrity Notice:** No synthetic or estimated metrics are reported below. Run the Colab notebook [`run_experiments.ipynb`](run_experiments.ipynb) or CLI commands in Section 6, then run `python visualize.py` to populate these tables and generate the charts in `assets/`.

### Ablation 1 — Architecture Comparison (GPT-2 vs. Llama-Style)

| Experiment | Arch | Params (M) | Init Val Loss | Best Val Loss | Best Val PPL | Best Val BPB | Mean Grad Norm | Max Grad Norm |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt2_50k` | `gpt2` | 30.04M | TBD (run visualize.py after training) | TBD (run visualize.py after training) | TBD (run visualize.py after training) | TBD (run visualize.py after training) | TBD (run visualize.py after training) | TBD (run visualize.py after training) |
| `llama_50k` | `llama` | 29.92M | TBD (run visualize.py after training) | TBD (run visualize.py after training) | TBD (run visualize.py after training) | TBD (run visualize.py after training) | TBD (run visualize.py after training) | TBD (run visualize.py after training) |

*Plot generated by `visualize.py`:* `assets/ablation1_architecture.png` (Validation Loss, Validation Perplexity, and Global Gradient Norm vs. Optimizer Steps).

### Ablation 2 — Tokenizer Efficiency & Parameter Allocation

| Experiment | Tokenizer (Vocab) | Params (M) | Emb % | Block % | Val Tok/Byte | Best Val BPB | Best Syntax Validity |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt2_50k` | `gpt2` (50,257) | 30.04M | 64.6% | 35.4% | TBD (run visualize.py after training) | TBD (run visualize.py after training) | TBD (run visualize.py after training) |
| `llama_50k` | `gpt2` (50,257) | 29.92M | 64.5% | 35.5% | TBD (run visualize.py after training) | TBD (run visualize.py after training) | TBD (run visualize.py after training) |
| `llama_8k_same_arch` | `custom_bpe` (8,192) | 13.77M | 22.9% | 77.2% | TBD (run visualize.py after training) | TBD (run visualize.py after training) | TBD (run visualize.py after training) |
| `llama_8k_matched` | `custom_bpe` (8,192) | 29.89M | 14.0% | 86.0% | TBD (run visualize.py after training) | TBD (run visualize.py after training) | TBD (run visualize.py after training) |

*Plot generated by `visualize.py`:* `assets/ablation2_tokenizer_bpb.png` (Validation BPB curves, Parameter Allocation stacked bar, and Best BPB vs. Token Density).

---

## 5. Quantitative Evaluation & Error Analysis

Rather than relying on a single qualitative `binary_search` example, [`eval.py`](eval.py) evaluates checkpoints on [`benchmarks/python_prompts.json`](benchmarks/python_prompts.json): **150 diverse Python function prompts** evenly split across 5 categories (`algorithms`, `data_structures`, `string_list_manipulation`, `math`, and `recursion`; 30 prompts each) across a 12-point decoding grid (`temperature` $\in \{0.2, 0.5, 0.8, 1.0\}$ $\times$ `top_k` $\in \{10, 40, 100\}$).

Each completion is extracted up to `<|endoftext|>` or top-level dedent and parsed via Python's `ast.parse()` + `compile()`, classifying failures into four concrete categories:
1. **`indentation_error`**: `IndentationError` / `TabError` or unindented function bodies emitted at column 0.
2. **`unclosed_delimiter`**: Unclosed parentheses, brackets, braces, or unterminated string literals (`EOL`/`EOF`).
3. **`invalid_syntax`**: Malformed operators, stray tokens, or invalid expressions (such as the v1 `arr[i:j+1]-+1]` failure).
4. **`empty_or_truncated`**: Empty body, comments-only completion, or docstring-only function with no executable statements.

### Syntax Validity Rate & Error Taxonomy Summary

| Experiment | Best `(temp, top_k)` | Best Valid (%) | Mean Valid (%) | Indentation (%) | Unclosed (%) | Invalid Syntax (%) | Empty/Truncated (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt2_50k` | TBD (run visualize.py after training) | TBD | TBD | TBD | TBD | TBD | TBD |
| `llama_50k` | TBD (run visualize.py after training) | TBD | TBD | TBD | TBD | TBD | TBD |
| `llama_8k_same_arch` | TBD (run visualize.py after training) | TBD | TBD | TBD | TBD | TBD | TBD |
| `llama_8k_matched` | TBD (run visualize.py after training) | TBD | TBD | TBD | TBD | TBD | TBD |

*Plots generated by `visualize.py`:*
- `assets/eval_syntax_heatmap.png` — Syntax Validity Rate (%) heatmap across `temperature` $\times$ `top_k`.
- `assets/eval_error_taxonomy.png` — Stacked error breakdown across the 4 AST failure categories.

---

## 6. Reproducibility

### Repository Layout
```text
AgentCraft/
├── config.py                     # Dataclass configs & controlled ablation presets
├── tokenizer.py                  # Unified tiktoken GPT-2 & leak-free custom Python BPE
├── dataset.py                    # Document-boundary Train/Val split & fixed chunked dataset
├── model.py                      # Modular GPT-2 & Llama (RoPE, RMSNorm, SwiGLU) + init fix
├── train.py                      # AMP training loop, warmup+cosine, grad norms, exact BPB
├── eval.py                       # 150-prompt decoding grid & AST error taxonomy analyzer
├── visualize.py                  # Publication-quality Matplotlib charts & Markdown tables
├── run_experiments.ipynb         # One-click Google Colab T4 runner notebook
├── benchmarks/
│   └── python_prompts.json       # 150 diverse Python function prompts (5 categories x 30)
├── tests/
│   ├── conftest.py
│   └── test_sanity.py            # Shape, init loss, zero-leakage, BPB, & AST tests
├── requirements.txt
└── README.md
```

### Setup & Verification
```bash
pip install -r requirements.txt
pytest -v tests/test_sanity.py
```

### Run Controlled Ablation Suite
```bash
# Ablation 1: GPT-2 vs. Llama-Style (~30M params, 50k GPT-2 tokenizer)
python train.py --preset gpt2_50k --data-path agent_code_input.txt --max-steps 3000 --seed 42
python train.py --preset llama_50k --data-path agent_code_input.txt --max-steps 3000 --seed 42

# Ablation 2: Custom 8k Python BPE (trained strictly on Train split)
python train.py --preset llama_8k_same_arch --data-path agent_code_input.txt --max-steps 3000 --seed 42
python train.py --preset llama_8k_matched --data-path agent_code_input.txt --max-steps 3000 --seed 42
```

### Run Quantitative AST Evaluation & Generate Figures
```bash
for exp in gpt2_50k llama_50k llama_8k_same_arch llama_8k_matched; do
  python eval.py \
    --checkpoint results/${exp}/best_model.pt \
    --benchmark benchmarks/python_prompts.json \
    --temperatures 0.2 0.5 0.8 1.0 \
    --top-ks 10 40 100 \
    --max-new-tokens 128 \
    --seed 42
done

python visualize.py --results-dir results --assets-dir assets
```

To run the entire pipeline end-to-end on a Google Colab T4 GPU with one click, open [`run_experiments.ipynb`](run_experiments.ipynb).
