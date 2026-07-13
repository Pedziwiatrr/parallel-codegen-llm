import csv
import statistics
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "verify"
SEQ_SRC = ROOT / "experiments/bfs/sequential.cpp"
N = 100_000
TOPOLOGIES = ["random", "tree", "line"]
REPS = 5


def measure_total(binary: Path, graph: Path) -> float:
    times = []
    for _ in range(REPS):
        with open(graph) as f:
            t0 = time.perf_counter()
            subprocess.run([str(binary)], stdin=f, capture_output=True, text=True, timeout=120)
            times.append((time.perf_counter() - t0) * 1000)
    return times


def main() -> None:
    OUT.mkdir(exist_ok=True)
    bin_dir = OUT / "bin"
    bin_dir.mkdir(exist_ok=True)
    seq_bin = bin_dir / "seq_pipeline"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-pthread", str(SEQ_SRC), "-o", str(seq_bin)],
        check=True,
    )

    with open(HERE / "results.csv") as f:
        algo = {
            r["topology"]: float(r["seq_ms"])
            for r in csv.DictReader(f)
            if int(r["n"]) == N and r["file"] == "gemini_trial1_winner"
        }

    rows = []
    for topo in TOPOLOGIES:
        graph = HERE / "graphs" / f"{topo}_{N}.txt"
        times = measure_total(seq_bin, graph)
        total = statistics.median(times)
        share = (1 - algo[topo] / total) * 100
        rows.append({
            "topology": topo,
            "n": N,
            "total_ms": round(total, 3),
            "total_min": round(min(times), 3),
            "total_max": round(max(times), 3),
            "algo_ms": round(algo[topo], 3),
            "io_share_percent": round(share, 1),
        })
        print(f"{topo}: total={total:.1f} ms (min {min(times):.1f}, max {max(times):.1f}), "
              f"algo={algo[topo]:.1f} ms, io+startup={share:.1f}%")

    path = OUT / "io_share.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
