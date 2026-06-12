# Build a Large Language Model (From Scratch)

A hands-on implementation of [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) by Sebastian Raschka. The project walks through building a GPT-style transformer step by step — from tokenization and attention to a full GPT-124M architecture, pretraining, and text generation.

The primary artifact is a Jupyter notebook that builds each component incrementally. Key modules are also extracted into reusable Python packages under `model/`, `data/`, and `utils/`.

## Progress

| Section | Topic | Status |
|---------|-------|--------|
| Ch. 2 | Working with text data — tokenization, BPE, datasets, embeddings | Done |
| Ch. 3 | Coding attention mechanisms — self-attention through multi-head attention | Done |
| Ch. 4 | Implementing a GPT model from scratch — blocks, transformer, `GPTModel` | Done |
| Ch. 5 | Pretraining on unlabeled data — loss, training loop, text generation | In progress |

## Project structure

```
build_llm_from_scratch/
├── Build_a_Large_Language_Model_(From_Scratch).ipynb  # Main notebook (run cells in order)
├── config.py                  # GPT-124M hyperparameters
├── the-verdict.txt            # Training corpus (short story)
├── model/
│   ├── attention.py           # SelfAttention v1/v2, CausalAttention, MultiHeadAttention
│   ├── blocks.py              # LayerNorm, GELU, FeedForward, TransformerBlock
│   └── gpt.py                   # GPTModel
├── data/
│   ├── tokenizer.py             # SimpleTokenizerV1/V2
│   └── dataset.py               # GPTDatasetV1, create_dataloader_v1
├── utils/
│   ├── generation.py            # Greedy and sampling text generation
│   └── gpt_download.py            # Download OpenAI GPT-2 weights
├── scripts/
│   └── load_pretrained_weights_openai.py
├── gpt2/                        # Downloaded GPT-2 checkpoints (created at runtime)
└── LLMs-from-scratch/           # Official companion repo (local reference)
```

## Setup

**Requirements:** Python 3.11

```bash
# Create and activate the virtual environment
uv venv .venv
source .venv/bin/activate

# Install core dependencies
uv pip install torch tiktoken matplotlib tqdm jupyter
```

Open the notebook in VS Code (Jupyter extension) or Jupyter Lab and select the `.venv` Python interpreter as the kernel:

```bash
jupyter lab "Build_a_Large_Language_Model_(From_Scratch).ipynb"
```

> **Note:** `pyproject.toml` currently lists TensorFlow (used by the GPT-2 weight download utility). The notebook and model code use PyTorch. Install both if you plan to load pretrained OpenAI weights.

## Usage

### Notebook

Run cells sequentially — each section depends on definitions from earlier cells. The notebook covers four major chapters:

1. **Working with text data** — regex tokenizers, BPE via `tiktoken`, sliding-window datasets, token + positional embeddings
2. **Coding attention mechanisms** — naive self-attention → parameterized → linear projections → causal masking → multi-head attention
3. **Implementing a GPT model from scratch** — `LayerNorm`, `GELU`, `FeedForward`, residual connections, `TransformerBlock`, `GPTModel`
4. **Pretraining on unlabeled data** — cross-entropy loss, training loop, loading pretrained weights, generating text

### Python modules

The extracted modules mirror the notebook implementations and can be imported directly:

```python
from config import GPT_CONFIG_124M
from model import GPTModel
from data.dataset import create_dataloader_v1
from utils.generation import generate

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    text = f.read()

train_loader = create_dataloader_v1(text, batch_size=2, max_length=4, stride=2)
model = GPTModel(GPT_CONFIG_124M)
```

### Load pretrained GPT-2 weights

Download OpenAI's GPT-2 124M checkpoint and map weights into the from-scratch model:

```bash
python scripts/load_pretrained_weights_openai.py
```

Weights are saved under `gpt2/124M/`.

## Architecture

GPT-124M configuration (`config.py`):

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

Model layout:

```
GPTModel = token_emb + pos_emb + dropout
         + n × TransformerBlock + LayerNorm + Linear(out_head)

TransformerBlock = LayerNorm → MultiHeadAttention → LayerNorm → FeedForward(GELU)
                   (with residual connections around each sub-layer)
```

Attention evolution in the codebase:

```
MultiHeadAttention ← CausalAttention ← SelfAttention_v2 ← SelfAttention_v1
```

## References

- [Book: Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) — Sebastian Raschka
- [Official code repository](https://github.com/rasbt/LLMs-from-scratch) — chapter notebooks, bonus material, and test suite (cloned locally as `LLMs-from-scratch/`)
