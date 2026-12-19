"""Print what is inside the dataset / tokenizer folders (run this first if training complains).

   python inspect_data.py <corpus_folder> [<tokenizer_fr_folder> <tokenizer_en_folder>]
"""
import os
import sys


def tree(root, max_files=40):
    print(f"\n=== {root} ===")
    n = 0
    for d, _, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            p = os.path.join(d, f)
            n += 1
            if n <= max_files:
                print(f"  {os.path.relpath(p, root)}   ({os.path.getsize(p) / 1e6:.2f} MB)")
    if n > max_files:
        print(f"  ... {n - max_files} more files")


def show_arrow(root):
    """The corpus ships as HuggingFace save_to_disk folders: <split>/dataset.arrow."""
    found = False
    for d, _, fs in sorted(os.walk(root)):
        if "dataset.arrow" in fs:
            found = True
            try:
                import pyarrow as pa
                with pa.memory_map(os.path.join(d, "dataset.arrow"), "rb") as source:
                    table = pa.ipc.open_stream(source).read_all()
                print(f"\n--- {d}")
                print(f"    rows: {table.num_rows}   columns: {table.column_names}")
                for name in table.column_names:
                    sample = table.column(name).to_pylist()[:2]
                    print(f"    {name}: {sample}")
            except Exception as exc:                       # pragma: no cover - diagnostic only
                print(f"\n--- {d}\n    could not read dataset.arrow: {exc}")
    if found:
        print("\n(pyarrow is required to read this corpus: pip install pyarrow)")


def head(p, k=3):
    if p.lower().endswith((".csv", ".tsv", ".txt", ".json", ".jsonl", ".fr", ".en")):
        print(f"\n--- first {k} lines of {p}")
        with open(p, encoding="utf-8", errors="replace") as f:
            for _, l in zip(range(k), f):
                print("  ", l.rstrip()[:200])
        with open(p, encoding="utf-8", errors="replace") as f:
            print("   total lines:", sum(1 for _ in f))


for r in sys.argv[1:]:
    tree(r)
corpus = sys.argv[1] if len(sys.argv) > 1 else None
if corpus:
    show_arrow(corpus)
    for d, _, fs in sorted(os.walk(corpus)):
        for f in sorted(fs):
            head(os.path.join(d, f))
