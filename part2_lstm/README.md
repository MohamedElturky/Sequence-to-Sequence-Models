# Lab 3 – Part 2: Bi-LSTM + Additive-Attention NMT (French → English)

## Files
| file | content |
|---|---|
| `model.py` | `Encoder` (Bi-LSTM), `AdditiveAttention`, `Seq2SeqLSTM` (decoder init, decoder step, output layer) |
| `decoding.py` | `beam_search` (with length normalisation) + `translate_dataset` |
| `data.py` | reads the corpus straight from the HuggingFace `save_to_disk` folders (`.arrow`), or csv/tsv/json/jsonl/parquet, or two text files; tokenizer loading (BPE, `transformers` used **only** here); dataset/collate with padding |
| `utils.py` | checkpoint save/load, BLEU (sacrebleu), attention heat-map, loss curve |
| `train.py` | training, validation, resume, best-checkpoint, test BLEU for several beam sizes, attention plots |
| `sweep.py` | one-factor-at-a-time hyper-parameter experiments -> `sweep_results.csv` |
| `inspect_data.py` | prints the dataset and tokenizer folders (rows, columns, samples) before you train |

## Data (already inside the repo)
| folder | content |
|---|---|
| `parallel_en_fr_corpus-20261217T120815Z-1-001/` | `parallel_en_fr_corpus/{train,validation,test}/dataset.arrow`, columns `text_fr` and `text_en` |
| `tokenizer_fr-20261217T120743Z-1-001/` | French BPE tokenizer (`tokenizer.json`) |
| `tokenizer_en-20261217T120801Z-1-001/` | English BPE tokenizer (`tokenizer.json`) |

* rows: **8,701 train / 485 validation / 486 test**; longest sentence is 18 BPE tokens, so `--max_len 32` never truncates.
* the corpus is read **directly** from the `dataset.arrow` files; nothing has to be converted first. `.arrow` needs `pyarrow` (`pip install -r requirements.txt`).
* **13.6% of the training French is pre-tokenised** and carries BPE continuation markers, e.g. `court d u@@ fs .`. `data.clean_bpe_artifacts` rejoins them at load time (`@@ ` means "join with the next piece"). Disable with `--no_clean_artifacts` if you want to show the difference.
* the supplied `tokenizer.json` has **no decoder**, so `decode()` would return `▁je ▁suis ...` and BLEU would be scored on polluted text. `data.load_tokenizer` attaches the matching Metaspace decoder.
* special ids in both tokenizers: `<unk>` 0, `<s>` 1, `</s>` 2, `<pad>` 3. `add_special_tokens=False` is used everywhere, so `<s>` / `</s>` are never doubled.

## Run
```bash
pip install -r requirements.txt
cd part2_lstm

# 1) look at what is in the folders (optional, but it tells you if a path is wrong)
python inspect_data.py ../parallel_en_fr_corpus-20261217T120815Z-1-001

# 2) train with the handout defaults: the three folders above are auto-detected
python train.py \
    --data_dir ../parallel_en_fr_corpus-20261217T120815Z-1-001 \
    --src_tok  ../tokenizer_fr-20261217T120743Z-1-001 \
    --tgt_tok  ../tokenizer_en-20261217T120801Z-1-001 \
    --out_dir  runs/base
```

Everything else is optional:

```bash
# smoke test (a few seconds): 200 training pairs, 10 test sentences, one epoch
python train.py --data_dir ../parallel_en_fr_corpus-20261217T120815Z-1-001 \
    --src_tok ../tokenizer_fr-20261217T120743Z-1-001 --tgt_tok ../tokenizer_en-20261217T120801Z-1-001 \
    --out_dir runs/smoke --max_train 200 --max_test 10 --epochs 1

# continue a run / only re-evaluate a saved checkpoint
python train.py ... --resume runs/base/last.pt --epochs 15
python train.py ... --eval_only --out_dir runs/base

# hyper-parameter experiments -> runs/sweep/sweep_results.csv
python sweep.py --data_dir ../parallel_en_fr_corpus-20261217T120815Z-1-001 \
    --src_tok ../tokenizer_fr-20261217T120743Z-1-001 --tgt_tok ../tokenizer_en-20261217T120801Z-1-001 \
    --out_dir runs/sweep --max_test 500
```

`--train/--val/--test` still accept a single file with `fr`/`en` columns, or `file.fr,file.en`, if you ever want to swap the corpus.

Defaults = handout table (embed 256, hidden 512, 1 layer, dropout 0.3, batch 32, lr 1e-3, 10 epochs).

Outputs in `--out_dir`: `best.pt`, `last.pt`, `history.json`, `loss_curve.png`, `test_translations_beam*.tsv`, `attention/*.png`, `metrics.json`.

**Runtime** (CPU, no GPU): about 4–5 minutes per epoch on the full 8,701 pairs, so a 10-epoch run is roughly 45–60 minutes plus a few minutes for beam-search evaluation. A GPU is much faster; `train.py` picks `cuda` automatically.

## Checklist from the handout
- Bi-LSTM encoder, fwd/bwd states concatenated (B, n, 2h) – `Encoder`; padding handled with `pack_padded_sequence`.
- Decoder init from encoder final states via learned linear projections (`init_h`, `init_c`).
- Additive attention `v^T tanh(W_q s + W_k h)`, pad positions masked before softmax.
- Decoder: unidirectional LSTM fed `[prev-token embedding ; context]`; attention query = previous decoder state (Bahdanau).
- Output layer combines `[decoder state ; context ; prev-token embedding]` -> tanh -> vocab.
- `<pad>` excluded from loss (`ignore_index`) and from attention (mask).
- Beam search + BLEU (beam 1 = greedy vs beam 5), attention visualisation, save/load checkpoints (+resume).

## Design choices you can explain in the discussion
- **Packing**: the backward LSTM must start at the real last token, not at padding.
- **Final states**: for each layer, forward and backward final states are concatenated (2h) and projected to h.
- **Gradient clipping (1.0)**: standard for LSTMs, prevents exploding gradients.
- **ReduceLROnPlateau (×0.5, patience 1)**: lr 1e-3 is fixed by the handout; this only lowers it when val loss stalls.
- **Length normalisation** `score / len^0.7` in beam search: raw log-prob favours short outputs.
- **Max length 32** tokens (same as Part 1); longer sentences are truncated (BLEU is computed against the full reference).
- **Source ends with `<eos>`; target input starts with `<bos>`, target output ends with `<eos>`.**
- **`@@` cleaning**: the corpus mixes pre-tokenised and clean French; without cleaning the model learns to emit `@@`.

## Experiments and results

I ran every configuration in the sweep with 4 epochs so the comparison is fair, then trained the final
model with the handout settings for 10 epochs.

| run | change | val loss | BLEU beam 5 | comment |
|---|---|---|---|---|
| baseline | – | 1.224 | 50.66 | reference |
| drop0.1 | dropout 0.1 | 1.133 | 55.37 | best BLEU in the sweep |
| lr2e-3 | learning rate 2e-3 | 1.211 | 53.59 | very close to drop0.1 |
| emb128 | embedding 128 | 1.307 | 45.17 | smaller and worse |
| layers2 | 2 layers | 1.376 | 41.65 | slower, needs more than 4 epochs |
| drop0.5 | dropout 0.5 | 1.424 | 40.31 | too much dropout |
| lr5e-4 | learning rate 5e-4 | 1.459 | 39.19 | learns too slowly |
| hid256 | hidden 256 | 1.473 | 36.39 | not enough capacity |

Final model (baseline settings, 10 epochs): best val loss 1.12 at epoch 9,
BLEU 60.24 with greedy decoding and 60.95 with beam 5.

What I take from this:

- Dropout 0.1 learned faster than the default 0.3 at the same budget, and 0.5 was clearly too strong for
  a model this small.
- Learning rate 2e-3 was almost as good as dropout 0.1; 5e-4 was too slow to converge in the same time.
- Two layers and hidden 256 both need more epochs than 4 to pay off, so the extra cost was not worth it here.
- Beam search helps in every single run: beam 5 is above greedy everywhere.
- In the 10-epoch run the training loss keeps falling to 0.11 while the validation loss flattens around
  1.13 after epoch 6, so training longer would only overfit.
