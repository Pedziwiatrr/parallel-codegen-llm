import csv
import json
import os
import platform
import re
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIN_DIR = HERE / "bin"
GRAPH_DIR = HERE / "graphs"
RESULTS_CSV = HERE / "results.csv"
METADATA_JSON = HERE / "metadata.json"

SIZES = [10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
TOPOLOGIES = ["random", "tree", "line"]
REPS = 5
TIMEOUT_S = 120

FIELDS = [
    "file", "model", "trial", "status", "topology", "n",
    "seq_ms", "seq_min", "seq_max",
    "par_ms", "par_min", "par_max",
    "speedup", "correct", "timeout", "reps",
]


def run_once(binary: Path, graph: Path, capture_stdout: bool):
    with open(graph) as f:
        try:
            result = subprocess.run(
                [str(binary)],
                stdin=f,
                stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return None, None, True
    m = re.search(r"BENCH_MS ([0-9.]+)", result.stderr)
    ms = float(m.group(1)) if m else None
    return (result.stdout if capture_stdout else None), ms, False


def measure(binary: Path, graph: Path):
    times = []
    for i in range(REPS):
        _, ms, to = run_once(binary, graph, capture_stdout=False)
        if to:
            return times, True
        if ms is None:
            print(f"    WARNING: missing BENCH_MS ({binary.name}, {graph.name}, rep {i+1})", flush=True)
            return times, False
        times.append(ms)
    return times, False


def main() -> None:
    binaries = sorted(p for p in BIN_DIR.iterdir() if p.name != "seq_reference")
    seq_bin = BIN_DIR / "seq_reference"

    METADATA_JSON.write_text(json.dumps({
        "date": datetime.now().isoformat(timespec="seconds"),
        "nproc": os.cpu_count(),
        "cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?"),
        "gxx": subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
        "platform": platform.platform(),
        "reps": REPS,
        "timeout_s": TIMEOUT_S,
        "sizes": SIZES,
        "compile_flags": "-std=c++17 -O2 -pthread",
    }, indent=2))

    csv_file = open(RESULTS_CSV, "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
    writer.writeheader()

    timeout_at: dict[tuple[str, str], int] = {}

    for topo in TOPOLOGIES:
        for n in SIZES:
            graph = GRAPH_DIR / f"{topo}_{n}.txt"
            print(f"\n=== {topo} N={n} ===", flush=True)

            ref_stdout, _, ref_to = run_once(seq_bin, graph, capture_stdout=True)
            if ref_to:
                print("  sequential reference: TIMEOUT, skipping entire point", flush=True)
                continue
            ref_sorted = sorted(ref_stdout.splitlines())
            seq_times, seq_to = measure(seq_bin, graph)
            seq_med = statistics.median(seq_times) if seq_times else None
            print(f"  seq_reference: median {seq_med:.1f} ms "
                  f"(min {min(seq_times):.1f}, max {max(seq_times):.1f})", flush=True)

            for b in binaries:
                mm = re.match(r"(\w+?)_trial(\d+)_(winner|nearmiss)", b.name)
                model, trial, status = mm.group(1), int(mm.group(2)), mm.group(3)
                row = {
                    "file": b.name, "model": model, "trial": trial, "status": status,
                    "topology": topo, "n": n,
                    "seq_ms": round(seq_med, 3), "seq_min": round(min(seq_times), 3),
                    "seq_max": round(max(seq_times), 3),
                    "par_ms": "", "par_min": "", "par_max": "",
                    "speedup": "", "correct": False, "timeout": False, "reps": 0,
                }

                prior = timeout_at.get((b.name, topo))
                if prior is not None and n > prior:
                    row["timeout"] = True
                    print(f"  {b.name}: SKIPPED (timeout at N={prior})", flush=True)
                    writer.writerow(row)
                    csv_file.flush()
                    continue

                stdout, _, to = run_once(b, graph, capture_stdout=True)
                if to:
                    row["timeout"] = True
                    timeout_at[(b.name, topo)] = n
                    print(f"  {b.name}: TIMEOUT (correctness run)", flush=True)
                    writer.writerow(row)
                    csv_file.flush()
                    continue

                row["correct"] = sorted(stdout.splitlines()) == ref_sorted
                times, to = measure(b, graph)
                row["reps"] = len(times)
                if to:
                    row["timeout"] = True
                    timeout_at[(b.name, topo)] = n
                if times:
                    med = statistics.median(times)
                    row["par_ms"] = round(med, 3)
                    row["par_min"] = round(min(times), 3)
                    row["par_max"] = round(max(times), 3)
                    row["speedup"] = round(seq_med / med, 3)
                flag = "OK" if row["correct"] else "WRONG OUTPUT"
                if row["timeout"]:
                    flag += " + TIMEOUT"
                sp = f"speedup {row['speedup']}" if row["speedup"] != "" else "no measurement"
                print(f"  {b.name}: {flag}, {sp}", flush=True)
                writer.writerow(row)
                csv_file.flush()

    csv_file.close()
    print(f"\nSaved {RESULTS_CSV}", flush=True)


if __name__ == "__main__":
    main()
