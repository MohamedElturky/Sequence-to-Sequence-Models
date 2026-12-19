"""Translate one French sentence with the trained model.

    python translate.py "je vais prendre ma voiture ."

Needs runs/base/best.pt, which train.py writes at the end of a run.
"""
import sys

import torch

from data import load_all
from decoding import beam_search
from model import Seq2SeqLSTM

CHECKPOINT = "runs/base/best.pt"

src_tok, tgt_tok, src_sp, tgt_sp, _ = load_all(32)          # tokenizers only, no dataset needed
ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
model = Seq2SeqLSTM(len(src_tok), len(tgt_tok), src_sp.pad, tgt_sp.pad)
model.load_state_dict(ck["model"])
model.eval()


def translate(sentence, beam_size=5):
    ids = src_tok(sentence, add_special_tokens=False)["input_ids"] + [src_sp.eos]
    out = beam_search(model, torch.tensor([ids]), torch.tensor([len(ids)]),
                      tgt_sp.bos, tgt_sp.eos, beam_size=beam_size)
    return tgt_tok.decode(out["tokens"], skip_special_tokens=True)


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]).strip() or "je vais prendre ma voiture ."
    print(text, "->", translate(text))
