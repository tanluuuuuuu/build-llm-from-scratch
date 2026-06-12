# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A Jupyter notebook implementation of "Build a Large Language Model (From Scratch)" by Sebastian Raschka. The notebook walks through building a GPT-style transformer model step-by-step, from tokenization to a full GPT-124M architecture.

## Running the Notebook

- **Environment**: Python 3.11 venv at `.venv/` (created with `uv`)
- **Activate**: `source .venv/bin/activate`
- **Open**: `code "Build_a_Large_Language_Model_(From_Scratch).ipynb"` (VS Code with Jupyter extension)
- **Kernel**: Select the `.venv` Python interpreter as the notebook kernel
- **Key dependencies**: PyTorch 2.11, tiktoken 0.12, matplotlib 3.10

## Notebook Structure (4 major sections)

1. **Working with text data** — Tokenization pipeline: regex-based tokenizer (`SimpleTokenizerV1/V2`), BPE via `tiktoken` (GPT-2 encoding), sliding-window dataset (`GPTDatasetV1` + `create_dataloader_v1`), token + positional embeddings
2. **Coding attention mechanisms** — Builds up incrementally: naive self-attention → `SelfAttention_v1` (raw `nn.Parameter`) → `SelfAttention_v2` (`nn.Linear`) → `CausalAttention` (masked) → `MultiHeadAttentionWrapper` → `MultiHeadAttention` (efficient single-matrix implementation with head reshaping)
3. **Implementing a GPT model from scratch** — GPT architecture components: `LayerNorm`, `GELU` activation, `FeedForward` network, residual connections demo (`ExampleDeepNeuralNetwork`), `TransformerBlock`, `DummyGPTModel`, and the GPT-124M config
4. **Implementing a GPT model** (in progress) — `GPTModel` class is a stub (`pass` in both `__init__` and `forward`). Next step: fill in the full GPT architecture

## Key Architecture: GPT_CONFIG_124M

```python
GPT_CONFIG_124M = {
    "vocab_size": 50257,     # GPT-2 BPE vocabulary
    "context_length": 1024,  # Max sequence length
    "emb_dim": 768,          # Embedding dimension
    "n_heads": 12,           # Attention heads
    "n_layers": 12,          # Transformer blocks
    "drop_rate": 0.1,        # Dropout rate
    "qkv_bias": False,       # No bias in Q/K/V projections
}
```

## Class Hierarchy

```
MultiHeadAttention (final, efficient) ← CausalAttention ← SelfAttention_v2 ← SelfAttention_v1
TransformerBlock = [LayerNorm → CausalAttention → LayerNorm → FeedForward(GELU)] + residual connections
GPTModel = tok_emb + pos_emb + dropout + n × TransformerBlock + LayerNorm + Linear(out_head)
```

## Data

- `the-verdict.txt` — Short story text used as training corpus for tokenization and dataset examples
- Downloaded from `github.com/rasbt/LLMs-from-scratch` if not present

## Plugin & Skill Usage

Always check for and invoke applicable skills, agents, and MCP tools **before** responding. This is mandatory, not optional.

| Task type | What to use |
|---|---|
| Writing, reviewing, or refactoring Python code | Dispatch `agents-language-specialists:python-expert` agent |
| Reviewing code for quality/correctness | `andrej-karpathy-skills:karpathy-guidelines` skill + `superpowers:code-reviewer` agent |
| Planning, designing, or brainstorming | `superpowers:brainstorming` skill first |
| Debugging bugs or test failures | `superpowers:systematic-debugging` skill |
| Implementing features or bugfixes | `superpowers:test-driven-development` skill |
| Multiple independent tasks | `superpowers:dispatching-parallel-agents` skill |
| About to claim work is done | `superpowers:verification-before-completion` skill |

When in doubt, invoke the skill — false positives are fine, missed invocations are not.

## Notes

- All code lives in a single notebook (129 cells, 83 code cells). There are no separate `.py` modules.
- Cells must be executed in order due to sequential dependencies (each section builds on the previous).
- The notebook is large (~5.5MB and growing) due to embedded base64 images. Use `jq` to extract cell contents rather than reading the raw file:
  ```bash
  # Extract source of cell N (0-indexed): jq -r '.cells[N].source | join("")' notebook.ipynb
  jq -r '.cells[128].source | join("")' Build_a_Large_Language_Model_\(From_Scratch\).ipynb
  ```
