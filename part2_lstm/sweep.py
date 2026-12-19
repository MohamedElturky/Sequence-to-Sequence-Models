"""Hyper-parameter experiments (the lab asks you to experiment + justify). Results -> <root>/sweep_results.csv

  python sweep.py --train ... --val ... --test ... --src_tok ... --tgt_tok ... --out_dir runs/sweep --max_test 500
"""
import copy, csv, os

from train import build_parser, run

GRID = [  # one-factor-at-a-time around the handout baseline
    {"name": "baseline"},
    {"name": "layers2",   "num_layers": 2},
    {"name": "drop0.1",   "dropout": 0.1},
    {"name": "drop0.5",   "dropout": 0.5},
    {"name": "lr5e-4",    "lr": 5e-4},
    {"name": "lr2e-3",    "lr": 2e-3},
    {"name": "hid256",    "hidden_size": 256},
    {"name": "emb128",    "embed_size": 128},
]

if __name__ == "__main__":
    base = build_parser().parse_args()
    root = base.out_dir
    rows = []
    for cfg in GRID:
        a = copy.deepcopy(base)
        for k, v in cfg.items():
            if k != "name": setattr(a, k, v)
        a.out_dir = os.path.join(root, cfg["name"])
        print(f"\n===== {cfg['name']} =====")
        m = run(a)
        rows.append({**cfg, **m})
        keys = sorted({k for r in rows for k in r})
        with open(os.path.join(root, "sweep_results.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)