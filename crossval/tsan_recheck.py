"""Reruns TSan on sample programs where the pipeline's TSan run did not finish."""

import argparse
import csv
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from analyze import truth, tsan_finished  # noqa: E402
from parallelize import (
    INPUT_FILES,
    MEMORY_LIMIT_GB,
    TIMEOUT_S,
    _looks_like_oom,
    compile_cpp,
)  # noqa: E402

SAMPLE_FILE = HERE / "sample.json"
CSV_FILE = HERE / "tsan_recheck.csv"
STDERR_DIR = HERE / "tsan_recheck"
LOCK_FILE = HERE / "tsan_recheck.lock"
GRAPH_N = 1_000_000  # graph_n of all four run files
INPUTS_DIR = ROOT / "experiments" / "bfs" / f"inputs_{GRAPH_N}"
BUILD_DIR = Path.home() / ".cache" / "pgllm_tsan_recheck"
RACE_REPORT = "WARNING: ThreadSanitizer: data race"
_REPORT_RE = re.compile(
    r"(?:WARNING|ERROR): ThreadSanitizer: ([A-Za-z][A-Za-z\- ]*[A-Za-z])"
)
FIELDS = [
    "code_id",
    "graph",
    "status",
    "returncode",
    "seconds",
    "data_race_report",
    "tsan_reports",
    "stderr_bytes",
    "stderr_file",
    "finished_at",
]


def tsan_env() -> dict:
    """The environment run_binary gives a TSan binary."""
    env = dict(os.environ)
    env["TSAN_OPTIONS"] = (
        f"max_allocation_size_mb={MEMORY_LIMIT_GB * 1024 // 2}"
        f":hard_rss_limit_mb={MEMORY_LIMIT_GB * 1024}"
    )
    return env


def run_tsan(binary: Path, graph: Path) -> tuple[str, int | None, float, str]:
    """Status (finished, timeout or oom), return code, seconds and stderr."""
    t0 = time.perf_counter()
    with open(graph) as f:
        try:
            result = subprocess.run(
                [str(binary)],
                stdin=f,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=TIMEOUT_S,
                env=tsan_env(),
            )
        except subprocess.TimeoutExpired as e:
            stderr = (
                e.stderr.decode(errors="replace")
                if isinstance(e.stderr, bytes)
                else (e.stderr or "")
            )
            return "timeout", None, time.perf_counter() - t0, stderr
    seconds = time.perf_counter() - t0
    stderr = result.stderr.decode(errors="replace")
    status = "oom" if _looks_like_oom(result.returncode, stderr) else "finished"
    return status, result.returncode, seconds, stderr


def selected(unknown_only: bool) -> list[dict]:
    codes = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))["codes"]
    picked = [
        c for c in codes if not all(tsan_finished(f) for f in c["graphs"].values())
    ]
    if unknown_only:
        picked = [c for c in picked if truth(c)["data_race"] is None]
    return picked


def done_pairs() -> set[tuple[str, str]]:
    if not CSV_FILE.exists():
        return set()
    with open(CSV_FILE, newline="", encoding="utf-8") as f:
        return {(row["code_id"], row["graph"]) for row in csv.DictReader(f)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--unknown-only",
        action="store_true",
        help="only programs whose data_race ground truth is unknown (no race report yet)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list the work and the worst-case time, run nothing",
    )
    args = parser.parse_args()

    graphs = [name for name, _ in INPUT_FILES]
    programs = selected(args.unknown_only)
    done = done_pairs()
    todo = [(c, g) for c in programs for g in graphs if (c["id"], g) not in done]
    worst_h = len(todo) * TIMEOUT_S / 3600
    print(
        f"programs: {len(programs)}, graphs: {len(graphs)}, runs done: {len(programs) * len(graphs) - len(todo)},"
        f" runs to do: {len(todo)}, worst case {worst_h:.2f} h of TSan runs plus compilation"
    )
    if args.dry_run or not todo:
        return
    missing = [g for g in graphs if not (INPUTS_DIR / g).exists()]
    if missing:
        sys.exit(f"missing graphs in {INPUTS_DIR}: {missing}")

    lock = open(LOCK_FILE, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another tsan_recheck.py is running")

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    STDERR_DIR.mkdir(exist_ok=True)
    new_file = not CSV_FILE.exists()
    with open(CSV_FILE, "a", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        if new_file:
            writer.writeheader()
            out.flush()
        for c in programs:
            pending = [g for g in graphs if (c["id"], g) not in done]
            if not pending:
                continue
            tag = c["id"].replace("/", "_")
            src, binary = BUILD_DIR / f"{tag}.cpp", BUILD_DIR / f"{tag}_tsan"
            src.write_text(c["code"])
            ok, err = compile_cpp(src, binary, tsan=True)
            if not ok:
                print(f"{c['id']}: compile failed, skipped\n{err[:500]}", flush=True)
                continue
            for g in pending:
                status, rc, seconds, stderr = run_tsan(binary, INPUTS_DIR / g)
                stderr_file = STDERR_DIR / f"{tag}_{g.removesuffix('.txt')}.txt"
                stderr_file.write_text(stderr, encoding="utf-8")
                kinds = sorted({m.group(1) for m in _REPORT_RE.finditer(stderr)})
                writer.writerow(
                    {
                        "code_id": c["id"],
                        "graph": g,
                        "status": status,
                        "returncode": "" if rc is None else rc,
                        "seconds": f"{seconds:.2f}",
                        "data_race_report": RACE_REPORT in stderr,
                        "tsan_reports": ";".join(kinds),
                        "stderr_bytes": len(stderr.encode()),
                        "stderr_file": stderr_file.relative_to(ROOT).as_posix(),
                        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )
                out.flush()
                os.fsync(out.fileno())
                print(
                    f"{c['id']} {g}: {status} {seconds:.1f} s race={RACE_REPORT in stderr}",
                    flush=True,
                )
            binary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
