import csv
import re
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_DIR = HERE / "verify" / "phase_src"
BIN_DIR = HERE / "verify" / "bin"
OUT = HERE / "verify"
N = 100_000
TOPOLOGIES = ["random", "tree", "line"]
REPS = 5
CHAIN_FILES = ["seq_reference", "sonnet_trial6_winner", "sonnet_trial10_winner",
               "gemini_trial4_winner"]


def run_phases(binary: Path, graph: Path) -> dict[str, float]:
    result = subprocess.run(
        [str(binary)], stdin=open(graph), stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE, text=True, timeout=120,
    )
    return {
        m.group(1): float(m.group(2))
        for m in re.finditer(r"PHASE_(\w+)_MS ([0-9.]+)", result.stderr)
    }


def main() -> None:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in SRC_DIR.glob("*.cpp"))
    for name in names:
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-pthread",
             str(SRC_DIR / f"{name}.cpp"), "-o", str(BIN_DIR / f"phase_{name}")],
            check=True,
        )

    rows = []
    for name in names:
        for topo in TOPOLOGIES:
            graph = HERE / "graphs" / f"{topo}_{N}.txt"
            samples: dict[str, list[float]] = {}
            for _ in range(REPS):
                for k, v in run_phases(BIN_DIR / f"phase_{name}", graph).items():
                    samples.setdefault(k, []).append(v)
            row = {"file": name, "topology": topo, "n": N, "reps": REPS}
            for k in ("PARSE", "BFS", "PRINT", "BFS_PRINT", "TOTAL"):
                key = k.lower() + "_ms"
                row[key] = round(statistics.median(samples[k]), 3) if k in samples else ""
            rows.append(row)
            print(f"{name} {topo}: parse={row['parse_ms']} bfs={row['bfs_ms']} "
                  f"print={row['print_ms']} bfs+print={row['bfs_print_ms']} total={row['total_ms']}")

    fields = list(rows[0].keys())
    with open(OUT / "phases_100k.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "chain_decomposition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([r for r in rows if r["topology"] == "line" and r["file"] in CHAIN_FILES])
    print(f"saved {OUT / 'phases_100k.csv'} and {OUT / 'chain_decomposition.csv'}")


if __name__ == "__main__":
    main()
