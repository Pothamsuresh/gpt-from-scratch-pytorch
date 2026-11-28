# GPT from Scratch (PyTorch)

A character-level, decoder-only Transformer built from scratch in PyTorch and trained on the Tiny Shakespeare dataset. The model learns to predict the next character and can generate Shakespeare-style text.

This project follows the approach of Andrej Karpathy's "Let's build GPT" tutorial. I implemented and trained it myself to understand how Transformers work, and wrote notes in the notebook explaining each component.

**Tech stack:** Python, PyTorch, matplotlib, Jupyter Notebook

---

## What's inside

- Character-level tokenization (vocabulary size 65)
- Single-head and multi-head **causal self-attention**
- Feed-forward network, **residual connections**, **LayerNorm**, dropout
- Token and position embeddings
- Training loop with AdamW and train/validation loss tracking
- Text generation with temperature sampling

## Model configuration

| Setting | Value |
|---|---|
| Layers | 4 |
| Attention heads | 4 |
| Embedding size | 128 |
| Context length (block size) | 64 characters |
| Batch size | 16 |
| Dropout | 0.2 |
| Learning rate | 3e-4 (AdamW) |
| Training steps | 5,000 |
| Parameters | about 0.82M (816,705) |
| Dataset | Tiny Shakespeare (1,115,394 characters), 90% train / 10% validation |
| Hardware | CPU |

## Results

| Step | Train loss | Validation loss |
|---|---|---|
| 0 | 4.218 | 4.215 |
| 1,500 | 1.879 | 1.992 |
| 3,000 | 1.681 | 1.843 |
| 4,999 | 1.590 | 1.751 |

A model guessing randomly among 65 characters would score about 4.17, so the loss fell from random-level to 1.75. The gap between train and validation loss is small, which points to mild overfitting.

![Training curve](loss_curve.png)

## Sample output

The generated text reproduces Shakespeare's format, with speaker names in capitals, line breaks, and punctuation. Many words are still imperfect, which is expected for a small character-level model trained for a short time on a CPU. Run the notebook to see samples.

## Limitations and next steps

- Small model and short training run on a CPU, so the text is not fully coherent.
- Train longer on a GPU with a larger model (more layers, bigger context window).
- Add a learning-rate schedule and gradient clipping.
- Try subword tokenization (BPE) instead of characters.

## How to run

1. Clone the repository:
   ```bash
   git clone https://github.com/Pothamsuresh/gpt-from-scratch-pytorch.git
   cd gpt-from-scratch-pytorch
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `gpt_from_scratch.ipynb` and run all cells. The dataset downloads automatically.

## Author

**Pothamsetty Suresh Babu**
B.Tech graduate, Kalasalingam University | Data Science with AI

[LinkedIn](https://www.linkedin.com/in/pothamsetty-suresh-babu-a2a502295) | [GitHub](https://github.com/Pothamsuresh)
