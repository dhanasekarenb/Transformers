# Transformer and GPT from scratch

I built the Transformer from "Attention Is All You Need" one piece at a time in PyTorch, then used the decoder to train small GPT-style language models on Tiny Shakespeare.

## Transformer, step by step (`Transformer using pytorch/`)

| Notebook | Adds |
| --- | --- |
| V1 | Tokens, embedding layer, linear layer |
| V2 | Self-attention, single head |
| V3 | Scaled dot-product attention as an `nn.Module` |
| V4 | Multi-head attention |
| V5 | Residual connections and LayerNorm |
| V6 | One encoder block |
| V7 | Stacked encoder blocks |
| V8 | Positional encoding |

## GPT (`GPT Mini Project/`)

Decoder-only models trained on Tiny Shakespeare (`TinyShakeSpeare/` has the train, validation and test splits). The BPE tokenizer in `GPT_BPE_V1` is my own implementation, with a vocabulary of about 2,900 tokens.

| Notebook | Tokens | Result (validation loss) |
| --- | --- | --- |
| `GPT_V1_Train` | Characters | 1.88 at step 4,500 |
| `GPT_V2_Train` | Characters; 6 layers, 6 heads, 192-dim embeddings, 256-token context | 1.54 at best (step 16,500) |
| `GPT_Word_V1` | Words (split on spaces) | 11.0, with train loss 2.0: badly overfit, since the vocabulary is huge for this little text |
| `GPT_BPE_V1` | BPE | 5.79 at best (step 9,000), then rising while train loss kept falling to 4.16: overfitting |

Losses with different tokenizers aren't directly comparable, because each predicts over a different vocabulary. The `_Test` notebooks load the trained models and generate text.

`zero to hero (Andrej Karpathy)/` has my notes from following his makemore lecture.

## Next

- Regularise the BPE model (more dropout, smaller model, early stopping)
- Decoder with cross-attention, then a Vision Transformer
