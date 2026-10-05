"""Control measurement: wall time and peak RSS of the 13 scaling implementations under ThreadSanitizer and
without it, on the 1M random graph of the pipeline.

Each program is compiled as parallelize.compile_cpp does (g++ -std=c++17 -O2 -pthread, plus -g
-fsanitize=thread for the TSan variant) and run REPS times through /usr/bin/time -v, with a TIMEOUT_S limit
and no memory limit (no RLIMIT_AS, no TSAN_OPTIONS). Binaries go to ~/.cache/tsan_check.

Run from the project root under WSL: python3 scaling/verify/tsan_check.py
"""

import csv
import os
import re
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC_DIR = HERE.parent / "extracted"
GRAPH = ROOT / "experiments/bfs/inputs_1000000/random.txt"
BIN_DIR = Path.home() / ".cache" / "tsan_check"
OUT_CSV = HERE / "tsan_check.csv"
REPS = 3
TIMEOUT_S = 120
FLAGS = ["-std=c++17", "-O2", "-pthread"]
TSAN_FLAGS = ["-g", "-fsanitize=thread"]
FIELDS = ["date", "nproc", "cpu", "implementation", "variant", "rep", "wall_s", "max_rss_kib",
          "exit_status", "timed_out", "tsan_report"]


def cpu_model() -> str:
    with open("/proc/cpuinfo") as f:
        return next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), "?")


def compile_variant(src: Path, out: Path, tsan: bool) -> None:
    flags = FLAGS + (TSAN_FLAGS if tsan else [])
    subprocess.run(["g++", *flags, str(src), "-o", str(out)], check=True)


def wall_seconds(text: str) -> float | None:
    """Parse 'Elapsed (wall clock) time (h:mm:ss or m:ss): 1:02.34' into seconds."""
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)", text)
    if not m:
        return None
    seconds = 0.0
    for part in m.group(1).split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def run_once(binary: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "TSAN_OPTIONS"}  # no sanitizer memory caps
    with open(GRAPH) as fin:
        proc = subprocess.run(
            ["/usr/bin/time", "-v", "timeout", str(TIMEOUT_S), str(binary)],
            stdin=fin, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env=env,
        )
    err = proc.stderr
    rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", err)
    status = re.search(r"Exit status: (\d+)", err)
    exit_status = int(status.group(1)) if status else proc.returncode
    return {
        "wall_s": wall_seconds(err),
        "max_rss_kib": int(rss.group(1)) if rss else None,
        "exit_status": exit_status,
        "timed_out": exit_status == 124,  # the status timeout(1) returns when it stops the program
        "tsan_report": "WARNING: ThreadSanitizer" in err or "ERROR: ThreadSanitizer" in err,
    }


def main() -> None:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    sources = sorted(SRC_DIR.glob("*.cpp"))
    date = datetime.now().isoformat(timespec="seconds")
    nproc = os.cpu_count()
    cpu = cpu_model()
    print(f"{date}  nproc {nproc}  {cpu}  load {open('/proc/loadavg').read().split()[:3]}", flush=True)

    for src in sources:
        for tsan in (True, False):
            compile_variant(src, BIN_DIR / f"{src.stem}_{'tsan' if tsan else 'plain'}", tsan)
    print(f"compiled {2 * len(sources)} binaries", flush=True)

    rows = []
    for src in sources:
        for variant in ("tsan", "plain"):
            binary = BIN_DIR / f"{src.stem}_{variant}"
            for rep in range(1, REPS + 1):
                r = run_once(binary)
                rows.append({"date": date, "nproc": nproc, "cpu": cpu, "implementation": src.stem,
                             "variant": variant, "rep": rep, **r})
                print(f"{src.stem:26s} {variant:5s} rep {rep}: {r['wall_s']} s, {r['max_rss_kib']} KiB,"
                      f" exit {r['exit_status']}{' TIMEOUT' if r['timed_out'] else ''}"
                      f"{' TSAN_REPORT' if r['tsan_report'] else ''}", flush=True)
                with open(OUT_CSV, "w", newline="") as f:  # rewritten after every run, so a stop loses nothing
                    w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
                    w.writeheader()
                    w.writerows(rows)

    for variant in ("tsan", "plain"):
        rs = [r for r in rows if r["variant"] == variant and r["wall_s"] is not None]
        walls = sorted(rs, key=lambda r: r["wall_s"])
        peak = max(rs, key=lambda r: r["max_rss_kib"] or 0)
        print(f"{variant}: wall min {walls[0]['wall_s']} s ({walls[0]['implementation']}),"
              f" median {statistics.median(r['wall_s'] for r in rs)} s,"
              f" max {walls[-1]['wall_s']} s ({walls[-1]['implementation']});"
              f" peak RSS {peak['max_rss_kib']} KiB ({peak['implementation']})", flush=True)
    print(f"saved {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
