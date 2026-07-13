import csv
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench import BIN_DIR, FIELDS, GRAPH_DIR, RESULTS_CSV, measure, run_once


def main() -> None:
    topo, n = sys.argv[1], int(sys.argv[2])
    graph = GRAPH_DIR / f"{topo}_{n}.txt"
    seq_bin = BIN_DIR / "seq_reference"
    binaries = sorted(p for p in BIN_DIR.iterdir() if p.name != "seq_reference")

    ref_stdout, _, ref_to = run_once(seq_bin, graph, capture_stdout=True)
    assert not ref_to
    ref_sorted = sorted(ref_stdout.splitlines())
    seq_times, _ = measure(seq_bin, graph)
    seq_med = statistics.median(seq_times)
    print(f"seq_reference: median {seq_med:.1f} ms "
          f"(min {min(seq_times):.1f}, max {max(seq_times):.1f})", flush=True)

    new_rows = {}
    for b in binaries:
        mm = re.match(r"(\w+?)_trial(\d+)_(winner|nearmiss)", b.name)
        row = {
            "file": b.name, "model": mm.group(1), "trial": int(mm.group(2)),
            "status": mm.group(3), "topology": topo, "n": n,
            "seq_ms": round(seq_med, 3), "seq_min": round(min(seq_times), 3),
            "seq_max": round(max(seq_times), 3),
            "par_ms": "", "par_min": "", "par_max": "",
            "speedup": "", "correct": False, "timeout": False, "reps": 0,
        }
        stdout, _, to = run_once(b, graph, capture_stdout=True)
        if to:
            row["timeout"] = True
        else:
            row["correct"] = sorted(stdout.splitlines()) == ref_sorted
            times, to2 = measure(b, graph)
            row["reps"] = len(times)
            row["timeout"] = to2
            if times:
                med = statistics.median(times)
                row["par_ms"] = round(med, 3)
                row["par_min"] = round(min(times), 3)
                row["par_max"] = round(max(times), 3)
                row["speedup"] = round(seq_med / med, 3)
        print(f"  {b.name}: correct={row['correct']} speedup={row['speedup']}", flush=True)
        new_rows[b.name] = row

    with open(RESULTS_CSV) as f:
        rows = list(csv.DictReader(f))
    replaced = 0
    for i, r in enumerate(rows):
        if r["topology"] == topo and int(r["n"]) == n:
            rows[i] = {k: str(v) for k, v in new_rows[r["file"]].items()}
            replaced += 1
    with open(RESULTS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"replaced {replaced} rows in {RESULTS_CSV}")


if __name__ == "__main__":
    main()
