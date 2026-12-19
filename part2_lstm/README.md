# Lab 3 – Part 2: Bi-LSTM + Additive-Attention NMT (French → English)

## Files
| file | content |
|---|---|
| `model.py` | `Encoder` (Bi-LSTM), `AdditiveAttention`, `Seq2SeqLSTM` (decoder init, decoder step, output layer) |
| `decoding.py` | `beam_search` (with length normalisation) + `translate_dataset` |
| `data.py` | readers (csv/tsv/json/jsonl/parquet or 2 text files), tokenizer loading (BPE, `transformers` used **only** here), dataset/collate with padding |
| `utils.py` | checkpoint save/load, BLEU (sacrebleu), attention heat-map, loss curve |
| `train.py` | training, validation, resume, best-checkpoint, test BLEU for several beam sizes, attention plots |
| `sweep.py` | one-factor-at-a-time hyper-parameter experiments -> `sweep_results.csv` |

## Run (data already inside the repo)
```bash
# 1) see what is in the folders (send me this output if something fails)
python inspect_data.py ../parallel_en_fr_corpus-.../ 
# 2) train: files + tokenizers are auto-detected inside the given folders
python train.py --data_dir ../parallel_en_fr_corpus-... --src_tok ../tokenizer_fr-... --tgt_tok ../tokenizer_en-... --out_dir runs/base

# explicit alternative

pip install -r requirements.txt
python train.py --train data/train.csv --val data/val.csv --test data/test.csv \
    --src_col fr --tgt_col en --src_tok tokenizers/fr --tgt_tok tokenizers/en --out_dir runs/base
python train.py ... --resume runs/base/last.pt --epochs 15       # resume
python train.py ... --eval_only --out_dir runs/base               # reload best.pt and test
python sweep.py  ... --out_dir runs/sweep --max_test 500          # experiments
```
`--train` accepts a single file with `fr`/`en` columns, or `file.fr,file.en` (two text files).
Defaults = handout table (embed 256, hidden 512, 1 layer, dropout 0.3, batch 32, lr 1e-3, 10 epochs).
Outputs in `--out_dir`: `best.pt`, `last.pt`, `history.json`, `loss_curve.png`, `test_translations_beam*.tsv`, `attention/*.png`, `metrics.json`.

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
- Source ends with `<eos>`; target input starts with `<bos>`, target output ends with `<eos>`.

## Experiments / justification (fill in with YOUR numbers from `sweep_results.csv`)
| run | change | val loss | BLEU beam5 | comment |
|---|---|---|---|---|
| baseline | – | | | |
| layers2 | 2 layers | | | |
| drop0.1 / drop0.5 | dropout | | | |
| lr5e-4 / lr2e-3 | learning rate | | | |
| hid256 / emb128 | capacity | | | |