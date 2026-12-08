# NanoCodeLM

NanoCodeLM is a ~30M-parameter causal language model implemented from scratch in PyTorch and trained on a 4.25M-token Python code corpus (`agent_code_input.txt`, 18,612 unique task-solution programs, 11.21 MB UTF-8). This repository refactors an initial Colab prototype (`NanoCodeLM_v1_prototype.ipynb`) into a modular codebase to test two controlled research questions: (1) how modern Llama-style architectural components (RoPE, RMSNorm, SwiGLU) compare against a GPT-2 baseline at a matched ~30M parameter budget, and (2) whether replacing GPT-2's 50,257-token vocabulary with a domain-specific 8,192-token Python BPE tokenizer and reallocating the freed embedding parameters into deeper/wider Transformer blocks improves Bits-Per-Byte (BPB) and downstream Python syntax validity.

## Why This Study (Motivation & v1 Engineering Fixes)

Inspecting the initial notebook prototype (`NanoCodeLM_v1_prototype.ipynb`) revealed two core issues that had to be resolved before running controlled comparisons:

1. **Step-0 loss instability (`191.29` vs. `ln(50257) = 10.82`):** PyTorch initializes `nn.Embedding` weights from `N(0, 1)`. Because `lm_head.weight` was tied directly to `w_te.weight`, initial output logits scaled with `sqrt(d_model)`, producing a step-0 cross-entropy loss of `191.29`. In `model.py`, all `Linear` and `Embedding` weights are initialized from `N(0, 0.02)`, biases are zeroed, and residual output projections (`o_proj`, `out_proj`, `down_proj`) are scaled by `0.02 / sqrt(2 * n_layer)`. Across all v2 runs, step-0 validation loss dropped to `10.56–10.76` for 50k vocab (`ln(50257) = 10.8249`) and `9.07–9.09` for 8k vocab (`ln(8192) = 9.0109`).
2. **Embedding bottleneck and data pipeline bugs:** With `d_model = 384` and GPT-2's 50,257-token vocabulary, `19.40M` of the `30.04M` total parameters (`64.56%`) sit inside the embedding tables rather than the Transformer blocks. In addition, the v1 notebook had no held-out validation split and used a `stride=1` sliding window (`AbsDataset`), repeating every interior token 256 times per epoch. In v2, `dataset.py` splits raw code at `<|endoftext|>` document boundaries (90% train / 10% validation) before tokenization, verifies zero document overlap with SHA-256 hashes, uses non-overlapping chunking for exact validation coverage, and uses random-offset strided windows for training.

## Experimental Setup

- **Dataset split:** Deterministic 90/10 document-boundary split (`seed = 42`, SHA-256 deduplicated and verified for zero train/val overlap). On the full corpus this yields `16,751` training documents (`9,761,166` bytes) and `1,861` validation documents (`1,172,817` bytes). For custom 8k runs, the Byte-Level Python BPE tokenizer is trained strictly on the training split.
- **Training budget:** `3,000` optimizer steps per run (`batch_size = 32`, `block_size = 256`, `24,576,000` training tokens seen), FP16 mixed precision (`torch.amp.autocast` + `GradScaler`) on a Google Colab T4 GPU.
- **Optimization:** `AdamW` (`beta1 = 0.9`, `beta2 = 0.95`, `weight_decay = 0.1` applied only to 2D+ weight matrices, `0.0` on 1D biases and norm weights), linear warmup for `150` steps followed by cosine decay from `6e-4` to `6e-5`, and global gradient clipping at `max_norm = 1.0`.
- **Cross-tokenizer metric:** Because cross-entropy loss per token depends on vocabulary size, all tokenizers are compared using exact validation Bits-Per-Byte (`BPB = total_val_nll_nats / (ln(2) * val_num_bytes)`), where `val_num_bytes` is the tokenizer-independent UTF-8 byte count of the validation programs.

### Model Configurations

| Experiment | Arch | Tokenizer (Vocab) | Layers | `d_model` | Heads | FFN Dim | Total Params | Embedding Params (%) | Block Params (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt2_50k` | `gpt2` | `gpt2` (50,257) | 6 | 384 | 6 | 1,536 | 30.04M | 19.40M (64.56%) | 10.65M (35.44%) |
| `llama_50k` | `llama` | `gpt2` (50,257) | 6 | 384 | 6 | 1,024 | 29.92M | 19.30M (64.50%) | 10.62M (35.50%) |
| `llama_8k_same_arch` | `llama` | `custom_bpe` (8,192) | 6 | 384 | 6 | 1,024 | 13.77M | 3.15M (22.85%) | 10.62M (77.15%) |
| `llama_8k_matched` | `llama` | `custom_bpe` (8,192) | 8 | 512 | 8 | 1,408 | 29.89M | 4.19M (14.03%) | 25.70M (85.97%) |

## Ablation 1: Architecture Comparison (`gpt2` vs. `llama`)

This ablation compares the classic GPT-2 block (learned positional embeddings, LayerNorm, GELU MLP) against the Llama-style block (RoPE, RMSNorm, SwiGLU) using the same 50,257-token GPT-2 tokenizer and nearly identical total parameter counts (`30.04M` vs. `29.92M`).

| Experiment | Arch | Params (M) | Init Val Loss | Best Val Loss | Best Val PPL | Best Val BPB | Mean Grad Norm | Max Grad Norm |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt2_50k` | `gpt2` | 30.04M | 10.7637 | 2.7487 | 15.62 | 1.5537 | 1.043 | 20.994 |
| `llama_50k` | `llama` | 29.92M | 10.5607 | 1.7801 | 5.93 | 0.9987 | 0.847 | 15.158 |

![Architecture Ablation](assets/ablation1_architecture.png)

Findings:
- Replacing learned positional embeddings, LayerNorm, and GELU with RoPE, RMSNorm, and SwiGLU reduced best validation loss from `2.7487` to `1.7801`, cut validation perplexity by `62.0%` (from `15.62` down to `5.93`), and lowered validation BPB from `1.5537` to `0.9987`.
- `llama_50k` also trained with lower gradient norm variance (`mean = 0.847`, `max = 15.158`) than `gpt2_50k` (`mean = 1.043`, `max = 20.994`), and improved best AST syntax validity on the 150-prompt benchmark from `12.0%` to `90.7%`.
- Note on data size logged in `results/gpt2_50k/metrics.json`: `gpt2_50k` was trained on a `3,429`-document subset (`3,086` train / `343` val docs, `696,990` train tokens), where validation loss reached its minimum at step `1,000` (`2.7487`) and then overfit to `2.9774` by step `3,000`. The three `llama_*` runs all used the full `18,612`-document split (`16,751` train / `1,861` val docs).

## Ablation 2: Tokenizer Efficiency & Parameter Allocation

This ablation tests whether replacing GPT-2's 50,257-token vocabulary with a custom 8,192-token Python BPE tokenizer improves compression and language modeling efficiency, both when keeping the Transformer body fixed (`llama_8k_same_arch`, `13.77M` params) and when reallocating the saved embedding parameters into an 8-layer, 512-dim Transformer body (`llama_8k_matched`, `29.89M` params).

| Experiment | Tokenizer (Vocab) | Params (M) | Emb % | Block % | Val Tok/Byte | Best Val BPB | Best Syntax Validity |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt2_50k` | `gpt2` (50,257) | 30.04M | 64.6% | 35.4% | 0.3918 | 1.5537 | 12.0% |
| `llama_50k` | `gpt2` (50,257) | 29.92M | 64.5% | 35.5% | 0.3889 | 0.9987 | 90.7% |
| `llama_8k_same_arch` | `custom_bpe` (8,192) | 13.77M | 22.9% | 77.2% | 0.2999 | 0.9268 | 0.7% |
| `llama_8k_matched` | `custom_bpe` (8,192) | 29.89M | 14.0% | 86.0% | 0.2999 | 0.9117 | 3.3% |

![Tokenizer BPB Ablation](assets/ablation2_tokenizer_bpb.png)

Findings:
- On held-out validation compression, the custom 8k Python BPE tokenizer reduced token density by `22.9%`, from `0.3889` tokens/byte (`2.57` bytes/token) to `0.2999` tokens/byte (`3.33` bytes/token).
- Shrinking the vocabulary alone (`llama_8k_same_arch`, `13.77M` total params) already beat the `29.92M` `llama_50k` model on validation BPB (`0.9268` vs. `0.9987`). Reallocating the freed embedding parameters into `8L x 512d` Transformer blocks (`llama_8k_matched`, `85.97%` block params) achieved the lowest validation BPB overall at `0.9117`.
- Despite achieving the best BPB, downstream AST syntax validity dropped sharply to `0.7%` for `llama_8k_same_arch` and `3.3%` for `llama_8k_matched`, driven primarily by empty or prematurely truncated function bodies (`69.4%` and `66.4%` of invalid generations, respectively).
- Root cause (token boundary mismatch): inspecting `results/llama_8k_matched/tokenizer.json` shows that the custom Python BPE merges a newline plus 4-space indent (`\n    `) into a single token (`id = 271`), whereas GPT-2's pre-trained tokenizer keeps `\n` (`id = 198`) separate from leading spaces (`id = 220`). Because the evaluation prompts end with a trailing bare newline after the docstring (`"""\n`), `custom_bpe` encodes the final prompt token as bare `\n` (`id = 199`). In the training corpus, a bare newline without merged spaces occurs mostly at top-level boundaries or right before `<|endoftext|>`, pushing the 8k models to stop immediately or emit column-0 code (`32.0%` indentation errors) instead of entering an indented function body. This shows that lower validation BPB alone does not guarantee better prompted generation when BPE whitespace merges interact badly with prompt boundaries.

## Quantitative Code Evaluation & Error Analysis (`eval.py`)

Each best checkpoint was evaluated on `benchmarks/python_prompts.json`: 150 Python function prompts evenly split across 5 categories (`algorithms`, `data_structures`, `string_list_manipulation`, `math`, and `recursion`; 30 prompts each). Every model was evaluated across a 12-setting decoding grid (`temperature` in `{0.2, 0.5, 0.8, 1.0}` and `top_k` in `{10, 40, 100}`, `max_new_tokens = 128`, `1,800` total generations per model). Completions were extracted up to `<|endoftext|>` or top-level dedent and classified via Python's `ast.parse()` and `compile()`.

| Experiment | Best `(temp, top_k)` | Best Valid (%) | Mean Valid (%) | Indentation (%) | Unclosed (%) | Invalid Syntax (%) | Empty / Truncated (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt2_50k` | `(0.2, 100)` | 12.0% | 6.2% | 74.5% | 13.0% | 6.0% | 6.5% |
| `llama_50k` | `(0.5, 40)` | 90.7% | 78.7% | 27.6% | 37.5% | 34.4% | 0.5% |
| `llama_8k_same_arch` | `(0.5, 10)` | 0.7% | 0.2% | 29.3% | 0.8% | 0.6% | 69.4% |
| `llama_8k_matched` | `(1.0, 40)` | 3.3% | 0.7% | 32.0% | 1.0% | 0.6% | 66.4% |

![Syntax Heatmap](assets/eval_syntax_heatmap.png)

![Error Taxonomy](assets/eval_error_taxonomy.png)

Key error analysis takeaways:
- **Failure shift from `gpt2_50k` to `llama_50k`:** In `gpt2_50k`, `74.5%` of all invalid outputs (`1,259` of `1,689` invalid samples) failed with `IndentationError` (misaligned leading spaces such as 3, 5, or 6 spaces). In `llama_50k`, total invalid samples dropped from `1,689` to `384`, and `IndentationError` fell to `27.6%` (`106` samples). The remaining failures in `llama_50k` were mostly unclosed delimiters (`37.5%`, `144` samples, often due to hitting the `128`-token generation cap mid-expression) and malformed syntax (`34.4%`, `132` samples), with almost zero empty bodies (`0.5%`, `2` samples).
- **Decoding sensitivity:** For `llama_50k`, moderate sampling (`temperature = 0.5, top_k = 40`) peaked at `90.7%` valid ASTs (`136/150`), while higher randomness (`temperature = 1.0, top_k = 100`) dropped validity to `58.7%` (`88/150`) as unclosed delimiters and syntax errors increased.
- **Custom 8k failure mode:** Across `1,800` generations each, `llama_8k_same_arch` and `llama_8k_matched` produced `1,246` (`69.4%`) and `1,188` (`66.4%`) empty/truncated bodies plus `526` (`29.3%`) and `573` (`32.0%`) indentation errors, while unclosed delimiters and malformed operators remained under `1%` each.

## Repository Structure & How to Reproduce

### Directory Structure

```text
NanoCodeLM/
├── config.py                   # Dataclass configs and the 4 controlled ablation presets
├── tokenizer.py                # Unified tiktoken GPT-2 and custom Byte-Level Python BPE wrapper
├── dataset.py                  # Leak-free document split, SHA-256 checks, and chunked dataset
├── model.py                    # GPT-2 and Llama (RoPE, RMSNorm, SwiGLU) architectures + init fix
├── train.py                    # AMP training loop, warmup+cosine LR, grad norms, and exact BPB
├── eval.py                     # 150-prompt decoding grid and AST error taxonomy classifier
├── visualize.py                # Matplotlib chart generator and Markdown table printer
├── run_experiments.ipynb       # Google Colab T4 notebook to run the full suite
├── benchmarks/
│   └── python_prompts.json     # 150 Python function prompts (5 categories x 30)
├── tests/
│   ├── conftest.py
│   └── test_sanity.py          # Shape, init loss, zero-leakage, BPB, and AST classifier tests
├── assets/                     # Generated Matplotlib charts embedded above
├── results/                    # Experiment metrics, eval JSON/CSV files, and checkpoints
└── requirements.txt
```

### Commands

Clone the repository, install dependencies, and run the unit test suite:

```bash
git clone https://github.com/omarwael-24/NanoCodeLM.git
cd NanoCodeLM
pip install -r requirements.txt
pytest -v tests/test_sanity.py
```

Train all four ablation configurations:

```bash
python train.py --preset gpt2_50k --data-path agent_code_input.txt --max-steps 3000 --seed 42
python train.py --preset llama_50k --data-path agent_code_input.txt --max-steps 3000 --seed 42
python train.py --preset llama_8k_same_arch --data-path agent_code_input.txt --max-steps 3000 --seed 42
python train.py --preset llama_8k_matched --data-path agent_code_input.txt --max-steps 3000 --seed 42
```

Run the 150-prompt AST evaluation across the decoding grid and regenerate all plots and tables:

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
