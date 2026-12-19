import json, os, random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------------ checkpoints
def save_checkpoint(path, model, optimizer, scheduler, epoch, best_val, history, config):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict() if optimizer else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        "epoch": epoch, "best_val": best_val, "history": history, "config": config,
    }, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    if optimizer is not None and ck.get("optimizer"): optimizer.load_state_dict(ck["optimizer"])
    if scheduler is not None and ck.get("scheduler"): scheduler.load_state_dict(ck["scheduler"])
    return ck


# ------------------------------------------------------------------ BLEU
def compute_bleu(hyps, refs):
    import sacrebleu
    return sacrebleu.corpus_bleu(hyps, [refs]).score


# ------------------------------------------------------------------ plots
def plot_attention(attn, src_tokens, tgt_tokens, path, title=""):
    """attn: (T_tgt, n_src) tensor. Rows = generated English tokens, columns = French source tokens."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = attn.numpy() if hasattr(attn, "numpy") else np.asarray(attn)
    clean = lambda ts: [t.replace("Ġ", "").replace("▁", "").replace("Ċ", "") or "·" for t in ts]  # drop BPE space markers
    src_tokens, tgt_tokens = clean(src_tokens), clean(tgt_tokens)
    fig, ax = plt.subplots(figsize=(max(5, 0.5 * len(src_tokens) + 2), max(4, 0.4 * len(tgt_tokens) + 1.5)))
    im = ax.imshow(a, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(src_tokens))); ax.set_xticklabels(src_tokens, rotation=90)
    ax.set_yticks(range(len(tgt_tokens))); ax.set_yticklabels(tgt_tokens)
    ax.set_xlabel("Source (French)"); ax.set_ylabel("Generated (English)")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    plt.figure(figsize=(5, 3.5))
    plt.plot(ep, [h["train_loss"] for h in history], marker="o", label="train")
    plt.plot(ep, [h["val_loss"] for h in history], marker="o", label="val")
    plt.xlabel("epoch"); plt.ylabel("cross-entropy"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()