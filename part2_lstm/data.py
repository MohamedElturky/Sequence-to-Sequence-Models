import os
from dataclasses import dataclass
import pyarrow as pa
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                      # part2_lstm/ -> repo root

DATA_DIR = os.path.join(REPO, "parallel_en_fr_corpus-20261217T120815Z-1-001", "parallel_en_fr_corpus")
TOK_FR = os.path.join(REPO, "tokenizer_fr-20261217T120743Z-1-001", "tokenizer_fr")
TOK_EN = os.path.join(REPO, "tokenizer_en-20261217T120801Z-1-001", "tokenizer_en")

SPLITS = ("train", "validation", "test")
ARROW = "dataset.arrow"
SRC_COL, TGT_COL = "text_fr", "text_en"


# ------------------------------------------------------------------ the corpus
def read_split(split):
    path = os.path.join(DATA_DIR, split, ARROW)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found - check DATA_DIR at the top of data.py")
    with pa.memory_map(path, "rb") as source:
        table = pa.ipc.open_stream(source).read_all()   # save_to_disk writes an IPC stream, not a file
    return table.column(SRC_COL).to_pylist(), table.column(TGT_COL).to_pylist()


def clean_bpe_artifacts(text):
    if "@@" not in text:
        return text
    return " ".join(text.replace("@@ ", "").split())


# ------------------------------------------------------------------ tokenizers
@dataclass
class Special:
    pad: int
    bos: int
    eos: int


def load_tokenizer(path):
    from transformers import AutoTokenizer
    if not os.path.isfile(os.path.join(path, "tokenizer.json")):
        raise FileNotFoundError(f"{path}/tokenizer.json not found - check TOK_FR/TOK_EN at the top of data.py")
    return _attach_decoder(AutoTokenizer.from_pretrained(path))


def _attach_decoder(tok):
    backend = getattr(tok, "backend_tokenizer", None)
    if backend is not None and getattr(backend, "decoder", None) is None:
        from tokenizers import decoders
        backend.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always", split=True)
    return tok


def get_special_ids(tok):
    return Special(tok.pad_token_id, tok.bos_token_id, tok.eos_token_id)


# ------------------------------------------------------------------ dataset
class ParallelDataset(Dataset):

    def __init__(self, src_texts, tgt_texts, src_tok, tgt_tok, src_sp, tgt_sp, max_len=32):
        src_texts = [clean_bpe_artifacts(t) for t in src_texts]
        tgt_texts = [clean_bpe_artifacts(t) for t in tgt_texts]
        s_ids = src_tok(src_texts, add_special_tokens=False)["input_ids"]   # <s>/</s> are added by hand below
        t_ids = tgt_tok(tgt_texts, add_special_tokens=False)["input_ids"]
        self.items, self.src_texts, self.tgt_texts = [], [], []
        for s, t, st, tt in zip(s_ids, t_ids, src_texts, tgt_texts):
            if len(s) == 0 or len(t) == 0:
                continue
            s = s[: max_len - 1] + [src_sp.eos]
            t = t[: max_len - 1]
            self.items.append((s, [tgt_sp.bos] + t, t + [tgt_sp.eos]))
            self.src_texts.append(st)
            self.tgt_texts.append(tt)          # untruncated reference for BLEU

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(src_pad, tgt_pad):
    def collate(batch):
        src = pad_sequence([torch.tensor(b[0]) for b in batch], batch_first=True, padding_value=src_pad)
        src_len = torch.tensor([len(b[0]) for b in batch])
        tgt_in = pad_sequence([torch.tensor(b[1]) for b in batch], batch_first=True, padding_value=tgt_pad)
        tgt_out = pad_sequence([torch.tensor(b[2]) for b in batch], batch_first=True, padding_value=tgt_pad)
        return src, src_len, tgt_in, tgt_out
    return collate


# ------------------------------------------------------------------ everything train.py needs
def load_all(max_len=32):
    src_tok, tgt_tok = load_tokenizer(TOK_FR), load_tokenizer(TOK_EN)
    src_sp, tgt_sp = get_special_ids(src_tok), get_special_ids(tgt_tok)

    def build(split, limit=None):
        src, tgt = read_split(split)
        if limit:
            src, tgt = src[:limit], tgt[:limit]
        return ParallelDataset(src, tgt, src_tok, tgt_tok, src_sp, tgt_sp, max_len)

    return src_tok, tgt_tok, src_sp, tgt_sp, build
