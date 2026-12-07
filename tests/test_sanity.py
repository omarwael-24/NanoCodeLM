"""Unit and sanity tests for AgentCraft GPT/Llama research repository."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from config import ModelConfig, get_preset_config
from dataset import (
    ChunkedTokenDataset,
    encode_documents,
    prepare_tokenized_corpus,
    split_documents,
    verify_no_data_leakage,
)
from eval import classify_python_syntax, extract_generated_function
from model import RMSNorm, build_model
from tokenizer import CustomPythonBPETokenizer, TiktokenGPT2Tokenizer
from train import compute_bpb, compute_lr, evaluate_model

SYNTHETIC_DOCS = [
    f'# Task: Compute fn_{i}.\n# Solution:\ndef fn_{i}(x):\n    """Return x + {i}."""\n    val = x + {i}\n    return val\n'
    for i in range(40)
]


# ---------------------------------------------------------------------------
# 1. Model Forward / Backward Shapes, Causal Masking & Parameter Matching
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_forward_backward_shapes_and_weight_tying(arch: str) -> None:
    cfg = ModelConfig(
        arch=arch,
        vocab_size=256,
        n_embd=64,
        n_head=4,
        n_layer=2,
        block_size=32,
        dropout=0.0,
    )
    model = build_model(cfg)
    assert model.lm_head.weight is model.tok_emb.weight

    x = torch.randint(0, cfg.vocab_size, (3, 16))
    y = torch.randint(0, cfg.vocab_size, (3, 16))

    logits, loss = model(x, targets=y)
    assert logits.shape == (3, 16, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)

    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"

    # Inference mode (targets=None) returns last-token logits only.
    model.eval()
    with torch.no_grad():
        inf_logits, inf_loss = model(x)
    assert inf_logits.shape == (3, 1, cfg.vocab_size)
    assert inf_loss is None


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_causal_masking_invariance(arch: str) -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        arch=arch,
        vocab_size=128,
        n_embd=64,
        n_head=4,
        n_layer=2,
        block_size=32,
        dropout=0.0,
    )
    model = build_model(cfg)
    model.eval()

    x1 = torch.randint(0, cfg.vocab_size, (2, 12))
    x2 = x1.clone()
    x2[:, 6:] = (x2[:, 6:] + 17) % cfg.vocab_size
    dummy_y = torch.zeros_like(x1)

    with torch.no_grad():
        logits1, _ = model(x1, targets=dummy_y)
        logits2, _ = model(x2, targets=dummy_y)

    # Future tokens at t >= 6 must not influence logits at t < 6.
    assert torch.allclose(logits1[:, :6, :], logits2[:, :6, :], atol=1e-5)


def test_rmsnorm_numerical_correctness() -> None:
    norm = RMSNorm(dim=8, eps=1e-5)
    x = torch.randn(2, 4, 8)
    out = norm(x)
    expected = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    assert torch.allclose(out, expected, atol=1e-5)


def test_ablation_presets_parameter_matching() -> None:
    gpt2_50k = build_model(get_preset_config("gpt2_50k").model).parameter_breakdown()
    llama_50k = build_model(get_preset_config("llama_50k").model).parameter_breakdown()
    llama_8k_same = build_model(get_preset_config("llama_8k_same_arch").model).parameter_breakdown()
    llama_8k_matched = build_model(get_preset_config("llama_8k_matched").model).parameter_breakdown()

    # Baseline reproduces original ~30.04M params with ~64.6% embeddings.
    assert 29.9e6 < gpt2_50k["total_params"] < 30.2e6
    assert gpt2_50k["embedding_pct"] > 63.0

    # Ablation 1: Llama-50k parameter-matched within 1% of GPT2-50k.
    rel_diff_1 = abs(llama_50k["total_params"] - gpt2_50k["total_params"]) / gpt2_50k["total_params"]
    assert rel_diff_1 < 0.01

    # Ablation 2: 8k same-arch dramatically reduces embedding share; 8k matched reallocates to ~30M.
    assert llama_8k_same["total_params"] < 15.0e6
    rel_diff_2 = abs(llama_8k_matched["total_params"] - llama_50k["total_params"]) / llama_50k["total_params"]
    assert rel_diff_2 < 0.01
    assert llama_8k_matched["embedding_pct"] < 16.0
    assert llama_8k_matched["transformer_pct"] > 84.0


# ---------------------------------------------------------------------------
# 2. Weight Initialization Fix (Initial Loss ~ ln(vocab_size), NOT ~191)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
@pytest.mark.parametrize("vocab_size", [8192, 50257])
def test_initial_loss_matches_log_vocab_size(arch: str, vocab_size: int) -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(
        arch=arch,
        vocab_size=vocab_size,
        n_embd=384,
        n_head=6,
        n_layer=6,
        block_size=64,
        dropout=0.0,
    )
    model = build_model(cfg)
    model.eval()

    x = torch.randint(0, vocab_size, (4, 32))
    y = torch.randint(0, vocab_size, (4, 32))
    with torch.no_grad():
        _, loss = model(x, targets=y)

    assert loss is not None
    expected = math.log(vocab_size)
    # Must be close to ln(V) (within 0.4 nats), completely fixing the v1 ~191 bug.
    assert abs(loss.item() - expected) < 0.4, (
        f"Init loss {loss.item():.4f} deviated from expected ln({vocab_size})={expected:.4f}"
    )


# ---------------------------------------------------------------------------
# 3. Leak-Free Splits, Chunked Dataset & Custom Tokenizer
# ---------------------------------------------------------------------------


def test_zero_data_leakage_document_split() -> None:
    # Inject intentional duplicates to verify deduplication prevents leakage.
    duplicated = SYNTHETIC_DOCS + SYNTHETIC_DOCS[:5]
    raw_corpus = "\n<|endoftext|>\n".join(duplicated)

    train_docs, val_docs = split_documents(raw_corpus, val_fraction=0.1, seed=42, deduplicate=True)
    stats = verify_no_data_leakage(train_docs, val_docs)
    assert stats["overlap_count"] == 0
    assert len(train_docs) == 36
    assert len(val_docs) == 4

    # Verify leakage detector catches injected overlap.
    with pytest.raises(AssertionError, match="Data leakage detected"):
        verify_no_data_leakage(train_docs, val_docs + [train_docs[0]])


def test_chunked_dataset_fixes_stride1_and_covers_all_val_tokens() -> None:
    tokens = torch.arange(300, dtype=torch.long)
    block_size = 64

    # Validation: non-overlapping + remainder covers EVERY target token exactly once.
    val_ds = ChunkedTokenDataset(
        tokens=tokens,
        block_size=block_size,
        stride=block_size,
        random_offset=False,
        include_remainder=True,
        pad_token_id=0,
    )
    assert len(val_ds) == math.ceil((len(tokens) - 1) / block_size)

    seen_targets: list[int] = []
    for i in range(len(val_ds)):
        x, y = val_ds[i]
        assert x.shape == (block_size,)
        assert y.shape == (block_size,)
        valid_mask = y != -1
        # Every valid (x, y) pair satisfies y == x + 1 on arange tokens.
        assert torch.equal(y[valid_mask], x[valid_mask] + 1)
        seen_targets.extend(y[valid_mask].tolist())

    assert seen_targets == list(range(1, len(tokens)))

    # Training: stride=block_size avoids the 256x stride=1 overlap explosion.
    train_ds = ChunkedTokenDataset(
        tokens=tokens,
        block_size=block_size,
        stride=block_size,
        random_offset=True,
        include_remainder=False,
        seed=123,
    )
    assert len(train_ds) < 10  # Would have been 236 with buggy stride=1.
    x_tr, y_tr = train_ds[0]
    assert x_tr.shape == (block_size,)
    assert torch.equal(y_tr, x_tr + 1)


def test_tokenizers_roundtrip_and_leak_free_training(tmp_path: Path) -> None:
    raw_corpus = "\n<|endoftext|>\n".join(SYNTHETIC_DOCS)
    train_docs, val_docs = split_documents(raw_corpus, val_fraction=0.1, seed=42)

    # Custom BPE trained strictly on train_docs.
    custom_tok = CustomPythonBPETokenizer.train_from_texts(
        train_texts=train_docs, vocab_size=512, min_frequency=1
    )
    saved = custom_tok.save(tmp_path / "custom_bpe.json")
    reloaded = CustomPythonBPETokenizer.from_file(saved)

    sample_code = 'def foo(a, b):\n    """Indented docstring."""\n    return a + b\n'
    assert reloaded.decode(reloaded.encode(sample_code)) == sample_code
    assert reloaded.encode("<|endoftext|>") == [reloaded.eot_token_id]

    corpus = prepare_tokenized_corpus(train_docs, val_docs, reloaded)
    assert len(corpus.train_tokens) > 0 and len(corpus.val_tokens) > 0
    assert corpus.val_tokens_per_byte > 0.0

    # Tiktoken GPT-2 tokenizer check.
    gpt2_tok = TiktokenGPT2Tokenizer()
    assert gpt2_tok.vocab_size == 50257
    assert gpt2_tok.decode(gpt2_tok.encode(sample_code)) == sample_code
    assert gpt2_tok.encode("<|endoftext|>") == [gpt2_tok.eot_token_id]


# ---------------------------------------------------------------------------
# 4. Optimizer Param Groups, LR Schedule & BPB Invariant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_adamw_param_groups_exclude_1d_params(arch: str) -> None:
    cfg = ModelConfig(arch=arch, vocab_size=128, n_embd=32, n_head=4, n_layer=2, block_size=16)
    model = build_model(cfg)
    groups = model.configure_optimizer_param_groups(weight_decay=0.1)

    decay_params = groups[0]["params"]
    nodecay_params = groups[1]["params"]
    assert groups[0]["weight_decay"] == 0.1
    assert groups[1]["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay_params)
    assert all(p.dim() < 2 for p in nodecay_params)

    # Unique parameters across both groups match total unique model params.
    all_ids = [id(p) for p in decay_params] + [id(p) for p in nodecay_params]
    assert len(all_ids) == len(set(all_ids))
    unique_model_ids = {id(p) for p in model.parameters()}
    assert set(all_ids) == unique_model_ids


def test_lr_schedule_warmup_and_cosine_decay() -> None:
    lr_start = compute_lr(step=0, max_steps=100, lr=1e-3, min_lr=1e-4, warmup_steps=10)
    lr_peak = compute_lr(step=9, max_steps=100, lr=1e-3, min_lr=1e-4, warmup_steps=10)
    lr_mid = compute_lr(step=55, max_steps=100, lr=1e-3, min_lr=1e-4, warmup_steps=10)
    lr_end = compute_lr(step=100, max_steps=100, lr=1e-3, min_lr=1e-4, warmup_steps=10)

    assert math.isclose(lr_start, 1e-4, rel_tol=1e-6)
    assert math.isclose(lr_peak, 1e-3, rel_tol=1e-6)
    assert math.isclose(lr_mid, 5.5e-4, rel_tol=1e-6)
    assert math.isclose(lr_end, 1e-4, rel_tol=1e-6)


def test_bpb_exact_uniform_invariant() -> None:
    vocab_size = 64
    tokens = torch.randint(0, vocab_size, (100,))
    val_num_bytes = 250

    class UniformModel(torch.nn.Module):
        def forward(self, x, targets=None):
            logits = torch.zeros(x.size(0), x.size(1), vocab_size)
            return logits, None

    val_ds = ChunkedTokenDataset(tokens, block_size=32, stride=32, include_remainder=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)
    metrics = evaluate_model(
        UniformModel(), val_loader, val_num_bytes, torch.device("cpu"), False, torch.float32
    )

    assert metrics["val_tokens_evaluated"] == len(tokens) - 1
    assert math.isclose(metrics["val_loss"], math.log(vocab_size), rel_tol=1e-5)
    expected_bpb = math.log2(vocab_size) * (len(tokens) - 1) / val_num_bytes
    assert math.isclose(metrics["val_bpb"], expected_bpb, rel_tol=1e-5)
    assert math.isclose(
        compute_bpb(math.log(vocab_size) * (len(tokens) - 1), val_num_bytes),
        expected_bpb,
        rel_tol=1e-6,
    )


# ---------------------------------------------------------------------------
# 5. Quantitative Benchmark & AST Error Taxonomy Classifier
# ---------------------------------------------------------------------------


def test_benchmark_has_150_unique_valid_prompts() -> None:
    bench_path = Path(__file__).resolve().parent.parent / "benchmarks" / "python_prompts.json"
    prompts = json.loads(bench_path.read_text(encoding="utf-8"))
    assert len(prompts) == 150

    ids = {p["id"] for p in prompts}
    fn_names = {p["function_name"] for p in prompts}
    assert len(ids) == 150
    assert len(fn_names) == 150

    categories = {}
    for p in prompts:
        categories[p["category"]] = categories.get(p["category"], 0) + 1
        # Both prompt formats must parse cleanly with a stub body.
        ast.parse(p["prompt"] + "    pass\n")
        ast.parse(p["raw_prompt"] + "    pass\n")
    assert categories == {
        "algorithms": 30,
        "data_structures": 30,
        "string_list_manipulation": 30,
        "math": 30,
        "recursion": 30,
    }


def test_ast_error_classifier_taxonomy() -> None:
    prompt = '# Task: Binary search.\n# Solution:\ndef binary_search(arr, target):\n    """Find target."""\n'

    # 1. Valid function (with trailing top-level test code stripped via dedent).
    valid_completion = (
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n\n"
        "arr = [1, 2, 3]\n"
        "print(binary_search(arr, 2))\n"
        "<|endoftext|>\n"
    )
    full, body = extract_generated_function(prompt, valid_completion)
    assert "arr = [1, 2, 3]" not in full
    label, detail = classify_python_syntax(full, body)
    assert label == "valid" and detail is None

    # 2. IndentationError (unindented body / bad indent).
    indent_comp = "return -1\n"
    full, body = extract_generated_function(prompt, indent_comp)
    label, _ = classify_python_syntax(full, body)
    assert label == "indentation_error"

    bad_indent_comp = "    x = 1\n  return x\n"
    full, body = extract_generated_function(prompt, bad_indent_comp)
    label, _ = classify_python_syntax(full, body)
    assert label == "indentation_error"

    # 3. Unclosed delimiter (brackets, parens, quotes).
    unclosed_paren = "    return (arr[0] + target\n"
    full, body = extract_generated_function(prompt, unclosed_paren)
    label, _ = classify_python_syntax(full, body)
    assert label == "unclosed_delimiter"

    unclosed_quote = '    msg = "not found\n    return msg\n'
    full, body = extract_generated_function(prompt, unclosed_quote)
    label, _ = classify_python_syntax(full, body)
    assert label == "unclosed_delimiter"

    # 4. Invalid Python syntax / malformed operators — exact v1 notebook failure!
    v1_failure = (
        "    for i in range(len(arr)):\n"
        "        if arr[i] > arr[i:j+1]-+1] == target:\n"
        "                            min = i\n"
        "    return min\n\n"
        "arr = [2, 10, 13]\n"
        "result = binary_search(arr)\n"
    )
    full, body = extract_generated_function(prompt, v1_failure)
    assert "arr = [2, 10, 13]" not in full
    label, _ = classify_python_syntax(full, body)
    assert label == "invalid_syntax"

    # 5. Empty or prematurely truncated body.
    for empty_comp in ["", "   \n\n", "    # just a comment\n", "<|endoftext|>\n    return 0\n"]:
        full, body = extract_generated_function(prompt, empty_comp)
        label, _ = classify_python_syntax(full, body)
        assert label == "empty_or_truncated"
