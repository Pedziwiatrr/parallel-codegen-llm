"""Scores the v5 reference BFS like the v5 pipeline, with 4, 8 and 16 threads."""

import argparse
import csv
import os
import subprocess
import sys
import time
import types
from pathlib import Path

for mod in ("anthropic", "google", "google.genai", "dotenv"):
    sys.modules[mod] = types.ModuleType(mod)
sys.modules["google"].genai = sys.modules["google.genai"]
sys.modules["dotenv"].load_dotenv = lambda *a, **k: None

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)  # the pipeline's paths are relative to the repository root
sys.path.insert(0, str(ROOT))

import gen_graphs  # noqa: E402
import parallelize as P  # noqa: E402

REF_SRC = ROOT / "experiments/bfs/parallel/reference/bfs_tree_levelsync_v5.cpp"
OUT = Path(__file__).resolve().parent / "reference_check_v5.csv"
TMP = Path.home() / ".cache" / "pgllm_refcheck_v5"
THREADS = [4, 8, 16]
GRAPH_N = 1_000_000


def load_now() -> str:
    up = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    return f"{up} | loadavg {Path('/proc/loadavg').read_text().strip()}"


def build(source: str, name: str) -> Path:
    src, binary = TMP / f"{name}.cpp", TMP / name
    src.write_text(P.instrument(source))
    ok, err = P.compile_cpp(src, binary, tsan=False)
    if not ok:
        sys.exit(f"{name} failed to compile:\n{err}")
    return binary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / gen_graphs.output_dir_for(GRAPH_N)
    )
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    assert P.PROMPT_VERSION == 5, "this script needs the v5 pipeline"
    TMP.mkdir(parents=True, exist_ok=True)
    inputs = [args.inputs / name for name, _ in P.INPUT_FILES]
    missing = [str(p) for p in inputs if not p.exists()]
    if missing:
        sys.exit("missing graphs: " + ", ".join(missing))
    seq_bin = build(P.SEQUENTIAL_CPP.read_text(), "refcheck_v5_sequential")
    rows = []
    t0 = time.time()
    for threads in THREADS:
        par_bin = build(
            f"#define BFS_THREADS {threads}\n" + REF_SRC.read_text(),
            f"refcheck_v5_ref_{threads}",
        )
        load = load_now()
        print(f"{threads} threads, load before: {load}", flush=True)
        seq_data = P.measure_baseline(seq_bin, inputs)  # again for each thread count
        for inp in inputs:
            seq_stdout, seq_ms, seq_print_ms, seq_runs = seq_data[inp.name]
            expected = P.reference_distances(seq_stdout)
            par, prints, diff, timed_out = [], [], None, False
            for _ in range(P.PAR_REPS):
                out, err, _, timed_out, _ = P.run_binary(par_bin, inp, P.TIMEOUT_S)
                if timed_out:
                    break
                par.append(P.parse_bench_ms(err))
                prints.append(P.parse_bench_ms(err, "BENCH_PRINT_MS"))
                d = P.compare_output(expected, out)
                if diff is None or d["missing"] or d["extra"] or d["wrong_distance"]:
                    diff = d
            matches = not timed_out and not (
                diff["missing"] or diff["extra"] or diff["wrong_distance"]
            )
            par_ms, par_print = P.median_or_none(par), P.median_or_none(prints)
            excess = (
                max(0.0, par_print - seq_print_ms) if par_print is not None else None
            )
            scored = (
                par_ms + excess if par_ms is not None and excess is not None else None
            )
            speedup = seq_ms / scored if scored else None
            threshold = P.SPEEDUP_THRESHOLDS.get(inp.name)
            if timed_out:
                outcome = "TIMEOUT"
            elif not matches:
                outcome = "MISMATCH"
            elif P.INPUT_MODES[inp.name] != "full":
                outcome = "OK"
            else:
                outcome = (
                    "OK" if speedup is not None and speedup >= threshold else "SLOWER"
                )
            rows.append(
                {
                    "threads": threads,
                    "graph": inp.name.removesuffix(".txt"),
                    "seq_ms": round(seq_ms, 3),
                    "seq_print_ms": round(seq_print_ms, 3),
                    "par_ms": round(par_ms, 3) if par_ms is not None else "",
                    "par_print_ms": round(par_print, 3)
                    if par_print is not None
                    else "",
                    "print_excess_ms": round(excess, 3) if excess is not None else "",
                    "scored_ms": round(scored, 3) if scored is not None else "",
                    "speedup": round(speedup, 3) if speedup is not None else "",
                    "threshold": threshold if threshold is not None else "",
                    "outcome": outcome,
                    "reachable": len(expected),
                    "missing": diff["missing"] if diff else "",
                    "extra": diff["extra"] if diff else "",
                    "wrong_distance": diff["wrong_distance"] if diff else "",
                    "seq_runs_ms": ";".join(f"{x:.3f}" for x in seq_runs["traversal"]),
                    "par_runs_ms": ";".join(f"{x:.3f}" for x in par if x is not None),
                    "load_before": load,
                }
            )
            r = rows[-1]
            print(
                f"{threads:>2} threads {r['graph']:<13} seq {r['seq_ms']:>8} ms  scored {r['scored_ms']:>8} ms"
                f"  speedup {r['speedup']}  {outcome}",
                flush=True,
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"written {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
