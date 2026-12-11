# Transformer From Scratch with PyTorch

An educational encoder–decoder Transformer built from PyTorch primitives. The project traces multi-head attention tensor shapes and follows a synthetic copy task through training, checkpoint reload, and greedy decoding.

[Implementation notes](docs/transformer_notes.md) · [Model code](src/model.py) · [Shape demo](src/shape_demo.py)

![Output from the shape demo and copy task: query heads are 2 × 4 × 5 × 4, attention scores are 2 × 4 × 5 × 5, and the model copies the tokens 13, 13, 7, 8.](docs/images/transformer-demo.png)

## Tech Stack

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&amp;logo=pytorch&amp;logoColor=white">
</p>

**Implemented here**: scaled dot-product and multi-head attention, positional encoding, feed-forward blocks, and the encoder and decoder stacks. The scripts select MPS, CUDA, or CPU based on availability.

## How data flows

```mermaid
flowchart LR
    S["Source tokens"] --> E["Embeddings + position"]
    E --> A["Encoder self-attention with padding mask"]
    A --> M["Encoder memory"]
    T["Target prefix"] --> P["Embeddings + position"]
    P --> D["Decoder self-attention with causal mask"]
    M --> C["Decoder cross-attention"]
    D --> C
    C --> L["Vocabulary logits"]
    L --> G["Greedy next token"]
    G -.-> T
```

## Run the demos

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_env.py
python src/shape_demo.py
python src/train_copy_with_checkpoint.py
python src/predict_copy.py --src 13 13 7 8
```

Training uses teacher forcing and saves `checkpoints/copy_transformer.pt`. The prediction command reloads that file and decodes until EOS. Token IDs `0`, `1`, and `2` are reserved for padding, start, and end. Use IDs `3` through `19` for this checkpoint.

The example copies a sequence included in the fixed training batch. It checks the training and inference pipeline on that example. The legacy scripts in `tests/` currently require a missing `test` package, so use the shape and checkpoint demos above to verify this checkout.
