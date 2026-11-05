"""
summary.py - one compact table of all saved results.
 
Run from the project folder:
    python data/summary.py          (reads results/pilot_prompt-v2_results.csv)
    python data/summary.py v1       (not available: v1 results are in pilot_results_v2.csv)
"""
 
import csv
import sys
from pathlib import Path
 
PROJECT_DIR = Path(__file__).resolve().parent.parent
version = sys.argv[1] if len(sys.argv) > 1 else "v2"
path = PROJECT_DIR / "results" / f"pilot_prompt-{version}_results.csv"
 
if not path.exists():
    sys.exit(f"No results file found: {path}")
 
with open(path, newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
 
 
def short(value, width):
    text = "-" if value in ("", None) else str(value)
    return text[:width].ljust(width)
 
 
print(f"Results: {path.name}   ({len(rows)} rows)\n")
header = ["model", "task", "expected", "predicted", "invented", "precision", "recall", "param_acc", "sec"]
widths = [14, 16, 18, 18, 8, 9, 6, 9, 5]
print(" ".join(h.ljust(w) for h, w in zip(header, widths)))
print("-" * (sum(widths) + len(widths)))
 
for r in sorted(rows, key=lambda r: (r["model"], r["task_id"])):
    cells = [
        r["model"], r["task_id"], r["expected_action"], r["predicted_action"],
        r["invented_values"], r["missing_precision"], r["missing_recall"],
        r["parameter_accuracy"], r["seconds"],
    ]
    print(" ".join(short(c, w) for c, w in zip(cells, widths)))
 
print("\nHow to read it:")
print("  predicted != expected  -> wrong decision")
print("  invented               -> values the model made up for information the user never gave")
print("  precision              -> of the parameters it flagged missing, how many really were")
print("  recall                 -> of the parameters really missing, how many it caught")
print("  param_acc              -> share of parameters filled correctly (complete instructions)")
 