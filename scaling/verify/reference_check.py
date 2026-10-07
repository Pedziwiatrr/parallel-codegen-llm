"""Scores the hand-written reference BFS like the pipeline, with 4, 8 and 16 threads."""

import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import gen_graphs  # noqa: E402
from parallelize import (  # noqa: E402
    INPUT_FILES,
    INPUT_MODES,
    PAR_REPS,
    SPEEDUP_THRESHOLDS,
    TIMEOUT_S,
    TMP_DIR,
    compile_cpp,
    instrument,
    measure_baseline,
    median_or_none,
    parse_bench_ms,
    run_binary,
)

SEQ_SRC = ROOT / "experiments/bfs/sequential.cpp"
REF_SRC = ROOT / "experiments/bfs/parallel/reference/bfs_tree_levelsync.cpp"
OUT = Path(__file__).resolve().parent / "reference_check.csv"
THREADS = [4, 8, 16]
GRAPH_N = 1_000_000


def build(source: str, name: str) -> Path:
    src, binary = TMP_DIR / f"{name}.cpp", TMP_DIR / name
    src.write_text(instrument(source))
    ok, err = compile_cpp(src, binary, tsan=False)
    if not ok:
        sys.exit(f"{name} failed to compile:\n{err}")
    return binary


def main() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    inputs = [gen_graphs.output_dir_for(GRAPH_N) / name for name, _ in INPUT_FILES]
    inputs = [ROOT / p if not p.is_absolute() else p for p in inputs]
    seq_bin = build(SEQ_SRC.read_text(), "refcheck_sequential")
    rows = []
    t0 = time.time()
    for threads in THREADS:
        par_bin = build(
            f"#define BFS_THREADS {threads}\n" + REF_SRC.read_text(),
            f"refcheck_ref_{threads}",
        )
        seq_data = measure_baseline(
            seq_bin, inputs
        )  # measured again for each thread count
        for inp in inputs:
            seq_stdout, seq_ms, seq_print_ms, seq_runs = seq_data[inp.name]
            expected = sorted(seq_stdout.splitlines())
            par, prints, matches = [], [], True
            for _ in range(PAR_REPS):
                out, err, _, timed_out, _ = run_binary(par_bin, inp, TIMEOUT_S)
                if timed_out:
                    matches = False
                    break
                par.append(parse_bench_ms(err))
                prints.append(parse_bench_ms(err, "BENCH_PRINT_MS"))
                matches = matches and sorted(out.splitlines()) == expected
            par_ms, par_print = median_or_none(par), median_or_none(prints)
            excess = (
                max(0.0, par_print - seq_print_ms) if par_print is not None else None
            )
            scored = (
                par_ms + excess if par_ms is not None and excess is not None else None
            )
            speedup = seq_ms / scored if scored else None
            threshold = SPEEDUP_THRESHOLDS.get(inp.name)
            if not matches:
                outcome = "MISMATCH"
            elif INPUT_MODES[inp.name] != "full":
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
                    "seq_runs_ms": ";".join(f"{x:.3f}" for x in seq_runs["traversal"]),
                    "par_runs_ms": ";".join(f"{x:.3f}" for x in par if x is not None),
                }
            )
            r = rows[-1]
            print(
                f"{threads:>2} threads {r['graph']:<13} seq {r['seq_ms']:>8} ms  scored {r['scored_ms']:>8} ms"
                f"  speedup {r['speedup']}  {outcome}",
                flush=True,
            )
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"written {OUT.relative_to(ROOT)} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
