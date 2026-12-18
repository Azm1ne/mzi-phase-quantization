"""P1 lr picks (MASTER_PLAN §5.7): mean ± sd val acc over seeds per (regime, lr); the pick is the best mean.

    .venv/bin/python -m analysis.p1_report results_kaggle

val_acc is measured at the run's own training condition for FP32 and QAT (b = 4), but without noise for NAT
(`finetune` builds val_t without σ), so the NAT row ranks clean accuracy, not robustness at σ = 0.02.
"""
import json
import statistics
import sys
from pathlib import Path


def table(root):
    """(regime, lr) -> {"val": [val acc % per seed], "wall_s": [train seconds per seed]}."""
    t = {}
    for f in sorted(Path(root).rglob("P1-*.json")):
        d = json.loads(f.read_text())
        row = t.setdefault((d["cfg"]["regime"], d["cfg"]["lr"]), {"val": [], "wall_s": []})
        row["val"].append(100 * d["metrics"]["val_acc"])
        row["wall_s"].append(d["provenance"]["wall_s"])
    return t


if __name__ == "__main__":
    t = table(sys.argv[1] if len(sys.argv) > 1 else "results_kaggle")
    for regime in sorted({k[0] for k in t}):
        rows = {lr: v for (r, lr), v in t.items() if r == regime}
        best = max(rows, key=lambda lr: statistics.mean(rows[lr]["val"]))
        for lr, v in sorted(rows.items()):
            print(f"{regime:5s} lr {lr:g}  val {statistics.mean(v['val']):.2f} ± {statistics.stdev(v['val']):.2f} %"
                  f"  (n = {len(v['val'])})  train {statistics.mean(v['wall_s']):.0f} s" + ("  <- pick" if lr == best else ""))
