"""Data loading + BPE tokenisation (transformers is used ONLY for tokenisation).

The corpus shipped in the repo is a HuggingFace `datasets` save_to_disk folder:
    parallel_en_fr_corpus/{train,validation,test}/dataset.arrow   (columns: text_fr, text_en)
`--data_dir` therefore works directly on that folder; .arrow is read with pyarrow.
"""
import csv, json, os
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


# ------------------------------------------------------------------ reading raw parallel text
ALIASES = {
    "fr": ["fr", "french", "fra", "src", "source", "text_fr", "fr_text", "sentence_fr"],
    "en": ["en", "english", "eng", "tgt", "target", "text_en", "en_text", "sentence_en"],
}
ARROW_NAME = "dataset.arrow"


def _pick(keys, wanted):
    """Return the column name to use: exact match first, then common aliases (case-insensitive)."""
    keys = list(keys)
    if wanted in keys:
        return wanted
    low = {k.lower(): k for k in keys}
    for a in [wanted.lower()] + ALIASES.get(wanted.lower(), []):
        if a in low:
            return low[a]
    raise KeyError(f"column '{wanted}' not found; available columns: {keys}")


def _from_records(records, src_col, tgt_col):
    src, tgt, sk, tk = [], [], None, None
    for r in records:
        if "translation" in r:                       # HuggingFace-style {"translation": {"fr":..,"en":..}}
            r = r["translation"]
        if sk is None:
            sk, tk = _pick(r.keys(), src_col), _pick(r.keys(), tgt_col)
        src.append(str(r[sk]).strip()); tgt.append(str(r[tk]).strip())
    return src, tgt


def is_arrow_split(path):
    """True when `path` is a folder holding a HuggingFace dataset.arrow file."""
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, ARROW_NAME))


def read_arrow_split(path, src_col="fr", tgt_col="en"):
    """Read one split folder (the one holding dataset.arrow) into two lists of strings."""
    try:
        import pyarrow as pa
    except ImportError as exc:                      # pragma: no cover - dependency hint
        raise ImportError(
            "reading the .arrow corpus needs pyarrow: pip install pyarrow "
            "(it is already installed if you have `datasets`)") from exc
    with pa.memory_map(os.path.join(path, ARROW_NAME), "rb") as source:
        table = pa.ipc.open_stream(source).read_all()   # save_to_disk writes an IPC *stream*, not a file
    sk, tk = _pick(table.column_names, src_col), _pick(table.column_names, tgt_col)
    return ([str(x).strip() for x in table.column(sk).to_pylist()],
            [str(x).strip() for x in table.column(tk).to_pylist()])


def read_parallel(spec, src_col="fr", tgt_col="en"):
    """spec = a split folder holding dataset.arrow, a file (.csv/.tsv/.json/.jsonl/.parquet),
          or 'file.fr,file.en' (two plain-text files, one sentence per line)."""
    if is_arrow_split(spec):
        return read_arrow_split(spec, src_col, tgt_col)
    if "," in spec:
        a, b = spec.split(",")
        with open(a, encoding="utf-8") as fa, open(b, encoding="utf-8") as fb:
            src, tgt = [l.rstrip("\n") for l in fa], [l.rstrip("\n") for l in fb]
        assert len(src) == len(tgt), "source/target files have different line counts"
        return src, tgt
    ext = os.path.splitext(spec)[1].lower()
    if ext in (".csv", ".tsv"):
        with open(spec, encoding="utf-8", newline="") as f:
            return _from_records(csv.DictReader(f, delimiter="\t" if ext == ".tsv" else ","), src_col, tgt_col)
    if ext == ".jsonl":
        with open(spec, encoding="utf-8") as f:
            return _from_records((json.loads(l) for l in f if l.strip()), src_col, tgt_col)
    if ext == ".json":
        with open(spec, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "translation" not in data and isinstance(next(iter(data.values())), list):
            sk, tk = _pick(data.keys(), src_col), _pick(data.keys(), tgt_col)   # {"fr":[...], "en":[...]}
            return [str(x).strip() for x in data[sk]], [str(x).strip() for x in data[tk]]
        return _from_records(data, src_col, tgt_col)
    if ext == ".parquet":
        import pandas as pd
        df = pd.read_parquet(spec)
        sk, tk = _pick(df.columns, src_col), _pick(df.columns, tgt_col)
        return df[sk].astype(str).str.strip().tolist(), df[tk].astype(str).str.strip().tolist()
    raise ValueError(f"Unsupported data spec: {spec}")


# ------------------------------------------------------------------ tokenizers
@dataclass
class Special:
    pad: int
    bos: int
    eos: int


def _attach_decoder(tok):
    """The supplied tokenizer.json has no decoder, so decode() returns '▁je ▁suis ...' with the
    word marker left in the text, and BLEU would be scored on polluted strings. Attach the
    Metaspace decoder that matches the tokenizer's Metaspace pre-tokenizer."""
    backend = getattr(tok, "backend_tokenizer", None)
    if backend is not None and getattr(backend, "decoder", None) is None:
        from tokenizers import decoders
        backend.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always", split=True)
    return tok


def load_tokenizer(path):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    path = resolve_tokenizer(path)
    if os.path.isfile(path) and path.endswith(".json"):
        tok = PreTrainedTokenizerFast(tokenizer_file=path)
    else:
        tok = AutoTokenizer.from_pretrained(path)
    return _attach_decoder(tok)


def get_special_ids(tok):
    """pad / bos / eos ids. Falls back to cls/sep, then adds <pad>/<s>/</s> if the tokenizer lacks them.
    Always use len(tok) (not tok.vocab_size) for the embedding size, as it counts added tokens."""
    need = {}
    if tok.pad_token is None: need["pad_token"] = "<pad>"
    if tok.bos_token is None and tok.cls_token is None: need["bos_token"] = "<s>"
    if tok.eos_token is None and tok.sep_token is None: need["eos_token"] = "</s>"
    if need:
        tok.add_special_tokens(need)
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    eos = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
    return Special(tok.pad_token_id, bos, eos)


# ------------------------------------------------------------------ text cleanup
def clean_bpe_artifacts(text):
    """13.6% of the training French sentences arrive pre-tokenised, e.g. 'court d u@@ fs .'.
    '@@ ' is BPE's 'join with the next piece' marker, so dropping it rejoins the word
    ('dufs'); leaving it in teaches the model to emit '@@' in its translations."""
    if "@@" not in text:
        return text
    return " ".join(text.replace("@@ ", "").split())


# ------------------------------------------------------------------ dataset
class ParallelDataset(Dataset):
    """Each item: (src_ids + [eos],  [bos] + tgt_ids,  tgt_ids + [eos]); everything <= max_len tokens."""
    def __init__(self, src_texts, tgt_texts, src_tok, tgt_tok, src_sp, tgt_sp, max_len=32, clean=True):
        if clean:
            src_texts = [clean_bpe_artifacts(t) for t in src_texts]
            tgt_texts = [clean_bpe_artifacts(t) for t in tgt_texts]
        s_ids = src_tok(src_texts, add_special_tokens=False)["input_ids"]
        t_ids = tgt_tok(tgt_texts, add_special_tokens=False)["input_ids"]
        self.items, self.src_texts, self.tgt_texts = [], [], []
        for s, t, st, tt in zip(s_ids, t_ids, src_texts, tgt_texts):
            if len(s) == 0 or len(t) == 0:
                continue
            s = s[: max_len - 1] + [src_sp.eos]
            t = t[: max_len - 1]
            self.items.append((s, [tgt_sp.bos] + t, t + [tgt_sp.eos]))
            self.src_texts.append(st); self.tgt_texts.append(tt)   # untruncated reference for BLEU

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


# ------------------------------------------------------------------ auto-discovery inside folders
SPLIT_WORDS = {"train": ["train"], "val": ["val", "valid", "dev"], "test": ["test"]}
TABULAR = (".csv", ".tsv", ".json", ".jsonl", ".parquet")


def _all_files(root):
    return sorted(os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs)


def _arrow_split(path, split):
    """Find the folder of this split inside a save_to_disk corpus (train/validation/test)."""
    for d, _, fs in os.walk(path):
        if ARROW_NAME in fs and any(w in os.path.basename(d).lower() for w in SPLIT_WORDS[split]):
            return d
    return None


def resolve_split(path, split, src_lang="fr", tgt_lang="en"):
    """If `path` is a folder, find the file(s) of this split inside it (searching sub-folders too).
    Handles a save_to_disk corpus (returns the folder holding dataset.arrow), a tabular file,
    or a plain-text pair. Otherwise return `path` unchanged (file or 'a,b' pair)."""
    if "," in path or not os.path.isdir(path):
        return path
    if is_arrow_split(path):                          # already pointed at one split folder
        return path
    arrow = _arrow_split(path, split)
    if arrow is not None:
        return arrow
    files = [f for f in _all_files(path)
             if any(w in os.path.basename(f).lower() for w in SPLIT_WORDS[split])]
    tab = [f for f in files if f.lower().endswith(TABULAR)]
    if len(tab) == 1:
        return tab[0]
    sides = {}
    for f in files:                                   # plain-text pair, e.g. train.fr / train.en, train_fr.txt ...
        b = os.path.basename(f).lower()
        for lang in (src_lang, tgt_lang):
            if b.endswith("." + lang) or f"_{lang}." in b or f".{lang}." in b or b.startswith(lang + "_") \
                    or f"-{lang}." in b:
                sides.setdefault(lang, f)
    if src_lang in sides and tgt_lang in sides:
        return f"{sides[src_lang]},{sides[tgt_lang]}"
    raise FileNotFoundError(
        f"Could not auto-detect the '{split}' file in {path}. Candidates: {files or _all_files(path)[:20]}. "
        f"Pass the file explicitly (a csv/json file, or 'file.fr,file.en').")


def resolve_tokenizer(path):
    """Accept the tokenizer folder, its parent (nested folders from a zip), or a tokenizer.json file."""
    if os.path.isfile(path):
        return path
    for d, _, fs in os.walk(path):
        if "tokenizer.json" in fs or "tokenizer_config.json" in fs or "vocab.json" in fs:
            return d
    raise FileNotFoundError(f"No tokenizer files (tokenizer.json / tokenizer_config.json / vocab.json) under {path}")
