"""Print what is inside the dataset / tokenizer folders (run this first and send me the output if anything fails).
   python inspect_data.py <corpus_folder> <tokenizer_fr_folder> <tokenizer_en_folder>"""
import os, sys

def tree(root, max_files=40):
    print(f"\n=== {root} ===")
    n = 0
    for d, _, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            p = os.path.join(d, f); n += 1
            if n <= max_files:
                print(f"  {os.path.relpath(p, root)}   ({os.path.getsize(p)/1e6:.2f} MB)")
    if n > max_files: print(f"  ... {n - max_files} more files")

def head(p, k=3):
    if p.lower().endswith((".csv", ".tsv", ".txt", ".json", ".jsonl", ".fr", ".en")) :
        print(f"\n--- first {k} lines of {p}")
        with open(p, encoding="utf-8", errors="replace") as f:
            for _, l in zip(range(k), f): print("  ", l.rstrip()[:200])
        with open(p, encoding="utf-8", errors="replace") as f: print("   total lines:", sum(1 for _ in f))

for r in sys.argv[1:]:
    tree(r)
corpus = sys.argv[1] if len(sys.argv) > 1 else None
if corpus:
    for d, _, fs in sorted(os.walk(corpus)):
        for f in sorted(fs): head(os.path.join(d, f))