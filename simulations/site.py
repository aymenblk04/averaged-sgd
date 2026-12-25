"""Results of the study for the web page: results/rates.csv to docs/results.json."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent

if __name__ == "__main__":
    out = {}
    with open(HERE / "results" / "rates.csv") as f:
        for r in csv.DictReader(f):
            out.setdefault(f"{r['method']},{r['c']}", []).append([int(r["N"]), float(r["excess"])])
    (HERE.parent / "docs" / "results.json").write_text(json.dumps(out) + "\n")
