"""Train / evaluate the Bi-LSTM + additive-attention French->English NMT model.

Example:
  python train.py --train data/train.csv --val data/val.csv --test data/test.csv \
      --src_col fr --tgt_col en --src_tok tokenizers/fr --tgt_tok tokenizers/en --out_dir runs/base
"""
import argparse, csv, json, os, time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import (ParallelDataset, get_special_ids, load_tokenizer, make_collate, read_parallel,
                  resolve_split)
from decoding import beam_search, translate_dataset
from model import Seq2SeqLSTM
from utils import (compute_bleu, count_params, load_checkpoint, plot_attention, plot_history,
                   save_checkpoint, set_seed)


def build_parser():
    p = argparse.ArgumentParser()
    # data
    p.add_argument("--data_dir", help="folder holding the corpus; train/val/test files are auto-detected inside it")
    p.add_argument("--train"); p.add_argument("--val"); p.add_argument("--test")
    p.add_argument("--src_col", default="fr"); p.add_argument("--tgt_col", default="en")
    p.add_argument("--src_tok", required=True); p.add_argument("--tgt_tok", required=True)
    p.add_argument("--max_len", type=int, default=32)
    p.add_argument("--no_clean_artifacts", action="store_true",
                   help="keep the BPE '@@' continuation markers that pollute 13.6%% of the training French")
    p.add_argument("--max_train", type=int, default=None, help="debug: use only first N training pairs")
    p.add_argument("--max_test", type=int, default=None, help="evaluate BLEU on first N test sentences only")
    # model (defaults = lab handout)
    p.add_argument("--embed_size", type=int, default=256)
    p.add_argument("--hidden_size", type=int, default=512)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.3)
    # optimisation
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--teacher_forcing", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    # decoding / eval
    p.add_argument("--beam_sizes", type=int, nargs="+", default=[1, 5])
    p.add_argument("--length_alpha", type=float, default=0.7)
    p.add_argument("--num_plots", type=int, default=4)
    # io
    p.add_argument("--out_dir", default="runs/base")
    p.add_argument("--resume", default=None, help="checkpoint to resume training from")
    p.add_argument("--eval_only", action="store_true", help="skip training, load <out_dir>/best.pt")
    return p


def run_epoch(model, loader, criterion, device, optimizer=None, clip=1.0, tf=1.0):
    train = optimizer is not None
    model.train(train)
    total_loss, total_tok = 0.0, 0
    with torch.set_grad_enabled(train):
        for src, src_len, tgt_in, tgt_out in loader:
            src, src_len, tgt_in, tgt_out = (x.to(device) for x in (src, src_len, tgt_in, tgt_out))
            logits, _ = model(src, src_len, tgt_in, teacher_forcing=tf if train else 1.0)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))  # mean over non-pad tokens
            if train:
                optimizer.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            n = (tgt_out != criterion.ignore_index).sum().item()
            total_loss += loss.item() * n; total_tok += n
    return total_loss / total_tok


def run(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    src_tok, tgt_tok = load_tokenizer(args.src_tok), load_tokenizer(args.tgt_tok)
    src_sp, tgt_sp = get_special_ids(src_tok), get_special_ids(tgt_tok)

    def make(name, limit=None):
        spec = getattr(args, name) or args.data_dir
        assert spec, f"give --{name} or --data_dir"
        spec = resolve_split(spec, name)
        print(f"{name}: {spec}")
        s, t = read_parallel(spec, args.src_col, args.tgt_col)
        if limit: s, t = s[:limit], t[:limit]
        return ParallelDataset(s, t, src_tok, tgt_tok, src_sp, tgt_sp, args.max_len,
                               clean=not args.no_clean_artifacts)

    collate = make_collate(src_sp.pad, tgt_sp.pad)
    model = Seq2SeqLSTM(len(src_tok), len(tgt_tok), src_sp.pad, tgt_sp.pad, args.embed_size,
                        args.hidden_size, args.num_layers, args.dropout).to(device)
    print(f"device={device}  params={count_params(model):,}  src_vocab={len(src_tok)}  tgt_vocab={len(tgt_tok)}")

    criterion = nn.CrossEntropyLoss(ignore_index=tgt_sp.pad)   # <pad> excluded from the loss
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
    history, best_val, start_epoch = [], float("inf"), 1
    best_path, last_path = os.path.join(args.out_dir, "best.pt"), os.path.join(args.out_dir, "last.pt")
    metrics = {}

    if not args.eval_only:
        train_ds, val_ds = make("train", args.max_train), make("val")
        train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, collate_fn=collate)
        val_dl = DataLoader(val_ds, args.batch_size, shuffle=False, collate_fn=collate)
        print(f"train={len(train_ds)}  val={len(val_ds)}")
        if args.resume:
            ck = load_checkpoint(args.resume, model, optimizer, scheduler, device)
            history, best_val, start_epoch = ck["history"], ck["best_val"], ck["epoch"] + 1
            print(f"resumed from {args.resume} (epoch {ck['epoch']})")
        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.time()
            tr = run_epoch(model, train_dl, criterion, device, optimizer, args.clip, args.teacher_forcing)
            va = run_epoch(model, val_dl, criterion, device)
            scheduler.step(va)
            history.append({"epoch": epoch, "train_loss": tr, "val_loss": va,
                            "val_ppl": float(torch.exp(torch.tensor(va))), "lr": optimizer.param_groups[0]["lr"]})
            print(f"epoch {epoch:2d} | train {tr:.4f} | val {va:.4f} | val ppl {history[-1]['val_ppl']:.2f} "
                  f"| {time.time()-t0:.0f}s")
            if va < best_val:
                best_val = va
                save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_val, history, vars(args))
            save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_val, history, vars(args))
        plot_history(history, os.path.join(args.out_dir, "loss_curve.png"))
        json.dump(history, open(os.path.join(args.out_dir, "history.json"), "w"), indent=1)
        metrics.update(best_val_loss=best_val)

    # -------------------- final evaluation: best checkpoint, beam search + BLEU on test --------------------
    load_checkpoint(best_path, model, device=device)
    model.eval()
    test_ds = make("test")
    print(f"test sentences: {len(test_ds)}")
    for k in args.beam_sizes:
        hyps, refs = translate_dataset(model, test_ds, tgt_tok, tgt_sp.bos, tgt_sp.eos, device,
                                       k, args.max_len, args.length_alpha, args.max_test)
        bleu = compute_bleu(hyps, refs)
        metrics[f"bleu_beam{k}"] = bleu
        print(f"BLEU (beam={k}): {bleu:.2f}")
        with open(os.path.join(args.out_dir, f"test_translations_beam{k}.tsv"), "w", encoding="utf-8") as f:
            f.write("source\treference\thypothesis\n")
            for s, r, h in zip(test_ds.src_texts, refs, hyps):
                f.write(f"{s}\t{r}\t{h}\n")

    # -------------------- attention visualisation --------------------
    k = max(args.beam_sizes)
    plot_dir = os.path.join(args.out_dir, "attention"); os.makedirs(plot_dir, exist_ok=True)
    for i in range(min(args.num_plots, len(test_ds))):
        s_ids = test_ds.items[i][0]
        out = beam_search(model, torch.tensor([s_ids], device=device), torch.tensor([len(s_ids)], device=device),
                          tgt_sp.bos, tgt_sp.eos, k, args.max_len, args.length_alpha)
        plot_attention(out["attn"], src_tok.convert_ids_to_tokens(s_ids), tgt_tok.convert_ids_to_tokens(out["tokens"]),
                       os.path.join(plot_dir, f"attention_{i}.png"),
                       title=f"{test_ds.src_texts[i]}\n-> {tgt_tok.decode(out['tokens'], skip_special_tokens=True)}")
    print(f"attention plots saved to {plot_dir}")
    metrics["params"] = count_params(model)
    json.dump(metrics, open(os.path.join(args.out_dir, "metrics.json"), "w"), indent=1)
    return metrics


if __name__ == "__main__":
    run(build_parser().parse_args())