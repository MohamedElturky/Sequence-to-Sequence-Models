"""Beam search decoding (one sentence at a time; the K beams are batched together)."""
import torch
import torch.nn.functional as F


def tidy(text):
    """Safety net: a tokenizer without a decoder leaves the '▁' / 'Ġ' word markers in the
    decoded string, which would silently wreck the BLEU score. Collapse them to spaces."""
    return " ".join(text.replace("▁", " ").replace("Ġ", " ").split())


@torch.no_grad()
def beam_search(model, src, src_len, bos_id, eos_id, beam_size=5, max_len=32, length_alpha=0.7):
    """src: (1,n) LongTensor, src_len: (1,). Returns dict(tokens, attn, score) of the best hypothesis.
    Final ranking uses  sum(log p) / len**length_alpha  (length normalisation; alpha=0 -> raw log-prob)."""
    model.eval()
    dev = src.device
    enc_out, keys, mask, state = model.encode(src, src_len)

    alive_tok, alive_att = [[]], [[]]
    alive_score = torch.zeros(1, device=dev)
    prev = torch.full((1,), bos_id, dtype=torch.long, device=dev)
    finished = []                                   # (tokens, attn_rows, raw_logprob)

    for _ in range(max_len):
        k = prev.size(0)
        logits, state, att = model.decode_step(
            prev, state, enc_out.expand(k, -1, -1), keys.expand(k, -1, -1), mask.expand(k, -1))
        logp = F.log_softmax(logits, dim=-1)
        V = logp.size(-1)
        cand = (alive_score.unsqueeze(1) + logp).view(-1)
        topv, topi = cand.topk(min(2 * beam_size, cand.numel()))

        sel_b, sel_w, sel_s = [], [], []
        for sc, flat in zip(topv.tolist(), topi.tolist()):
            b, w = divmod(flat, V)
            if w == eos_id:
                finished.append((alive_tok[b] + [w], alive_att[b] + [att[b].cpu()], sc))
            else:
                sel_b.append(b); sel_w.append(w); sel_s.append(sc)
                if len(sel_b) == beam_size:
                    break
        if len(finished) >= beam_size or not sel_b:
            break

        alive_tok = [alive_tok[b] + [w] for b, w in zip(sel_b, sel_w)]
        alive_att = [alive_att[b] + [att[b].cpu()] for b in sel_b]
        alive_score = torch.tensor(sel_s, device=dev)
        idx = torch.tensor(sel_b, device=dev)
        state = (state[0].index_select(1, idx), state[1].index_select(1, idx))
        prev = torch.tensor(sel_w, dtype=torch.long, device=dev)
    if not finished:   # reached max_len with no <eos>: fall back to the unfinished beams
        finished = [(t, a, s) for t, a, s in zip(alive_tok, alive_att, alive_score.tolist())]

    best = max(finished, key=lambda x: x[2] / (len(x[0]) ** length_alpha))
    return {"tokens": best[0], "attn": torch.stack(best[1]), "score": best[2]}


@torch.no_grad()
def translate_dataset(model, dataset, tgt_tok, bos_id, eos_id, device, beam_size=5,
                      max_len=32, length_alpha=0.7, limit=None):
    """Returns (hypotheses, references) as raw strings."""
    hyps, refs = [], []
    n = len(dataset) if limit is None else min(limit, len(dataset))
    for i in range(n):
        src_ids, _, _ = dataset.items[i]
        src = torch.tensor([src_ids], device=device)
        src_len = torch.tensor([len(src_ids)], device=device)
        out = beam_search(model, src, src_len, bos_id, eos_id, beam_size, max_len, length_alpha)
        hyps.append(tidy(tgt_tok.decode(out["tokens"], skip_special_tokens=True)))
        refs.append(dataset.tgt_texts[i])
    return hyps, refs