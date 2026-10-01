"""Programs of the pipeline runs with the labels the tools gave them, for the cross-verification experiment.

Run from the project root under WSL (parallelize.py needs the API SDKs): python3 crossval/dataset.py
"""

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from parallelize import dominant_failure, extract_cpp, speedup_of  # noqa: E402

RUN_FILES = [
    "20260906_102507.json",  # v2: Haiku 4.5, Sonnet 4.6, Gemini 2.5 Flash
    "20260910_002757.json",  # v2: Opus 5, one trial
    "20260911_011933.json",  # v3: Sonnet 4.6, Opus 5
    "20260912_015236.json",  # v4: Sonnet 4.6, Gemini 2.5 Flash, Opus 5
]
GENERATORS = {
    "claude-haiku-4-5-20251001": "Haiku",
    "claude-sonnet-4-6": "Sonnet",
    "gemini-2.5-flash": "Gemini",
    "claude-opus-5": "Opus",
}
CLASSES = ["CORRECT", "MISMATCH", "TSAN_RACE", "TSAN_TIMEOUT", "TIMEOUT"]
# The pipeline files every TSan stderr containing "ThreadSanitizer" as TSAN_RACE, which also covers a
# double lock, a use after free, a SEGV under TSan and an internal CHECK failure. Only a data race
# report makes TSAN_RACE here; the rest is TSAN_OTHER and stays out of the sample.
RACE_REPORT = "WARNING: ThreadSanitizer: data race"
_REPORT_RE = re.compile(r"(?:WARNING|ERROR): ThreadSanitizer: ([A-Za-z][A-Za-z\- ]*[A-Za-z])")


def code_hash(code: str) -> str:
    """Hash of the program with every run of whitespace collapsed to one space."""
    return hashlib.sha256(" ".join(code.split()).encode()).hexdigest()[:16]


def tsan_reports(stderr: str) -> list[str]:
    """Kinds of the TSan reports in a stderr, e.g. ["data race", "double lock of a mutex"]."""
    kinds = {m.group(1).removesuffix(" on unknown address") for m in _REPORT_RE.finditer(stderr)}
    if "ThreadSanitizer CHECK failed" in stderr:
        kinds.add("CHECK failed")
    return sorted(kinds)


def classify(evaluation: dict) -> str:
    """Class of one iteration: CORRECT, a failure from the pipeline's priority list, or TSAN_OTHER."""
    if all(e["outcome"] in ("OK", "SLOWER") for e in evaluation.values()):
        return "CORRECT"
    dominant = dominant_failure(evaluation)
    if dominant == "TSAN_RACE" and not any(RACE_REPORT in e["tsan_stderr"] for e in evaluation.values()):
        return "TSAN_OTHER"
    return dominant


def graph_facts(entry: dict) -> dict:
    """What the tools established on one graph, without the raw stderr."""
    # The timed runs were made and ended on their own; a crash counts, its output is then compared too.
    finished = (
        entry["instrument_ok"]
        and entry["skipped"] is None
        and not entry["timed_out"]
        and not entry.get("oom")
    )
    return {
        "outcome": entry["outcome"],
        "tsan_reports": tsan_reports(entry["tsan_stderr"]),
        "tsan_timed_out": entry["tsan_timed_out"],
        "timed_out": entry["timed_out"],
        "oom": entry.get("oom"),  # absent in the v2 files, which predate the memory limit
        "skipped": entry["skipped"],
        "finished": finished,
        "output_matches": entry["output_matches"],
        "speedup": speedup_of(entry) if finished else None,
    }


def load_items() -> list[dict]:
    """Every iteration of the run files in run, trial and iteration order."""
    items = []
    for fname in RUN_FILES:
        run = json.load(open(ROOT / "runs" / fname))
        for trial in run["trials"]:
            for h in trial["history"]:
                code = extract_cpp(h["response"])
                items.append({
                    "run": Path(fname).stem,
                    "prompt_version": run["prompt_version"],
                    "trial": trial["trial"],
                    "iteration": h["iteration"],
                    "generator": trial["model"],
                    "class": classify(h["evaluation"]),
                    "hash": code_hash(code),
                    "fenced": "```cpp" in h["response"],
                    "graphs": {g: graph_facts(e) for g, e in h["evaluation"].items()},
                    "code": code,
                })
    return items


def dedupe(items: list[dict]) -> tuple[list[dict], list[list[dict]]]:
    """First occurrence of every program, and the groups of identical programs with differing classes."""
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(it["hash"], []).append(it)
    firsts = [g[0] for g in groups.values()]
    conflicts = [g for g in groups.values() if len({it["class"] for it in g}) > 1]
    return firsts, conflicts


def table(items: list[dict], columns: list[str]) -> str:
    """Generator x class counts as a Markdown table."""
    counts = Counter((GENERATORS[it["generator"]], it["class"]) for it in items)
    rows = ["| Generator | " + " | ".join(columns) + " | Total |", "|---" * (len(columns) + 2) + "|"]
    for gen in GENERATORS.values():
        cells = [counts[(gen, c)] for c in columns]
        rows.append(f"| {gen} | " + " | ".join(map(str, cells)) + f" | {sum(cells)} |")
    totals = [sum(counts[(g, c)] for g in GENERATORS.values()) for c in columns]
    rows.append("| Total | " + " | ".join(map(str, totals)) + f" | {sum(totals)} |")
    return "\n".join(rows)


def ident(it: dict) -> str:
    return f"{it['run']} {GENERATORS[it['generator']]} t{it['trial']} i{it['iteration']}"


def main() -> None:
    items = load_items()
    excluded = sorted({it["class"] for it in items} - set(CLASSES))
    print(f"iterations: {len(items)}, without a ```cpp block: {sum(not it['fenced'] for it in items)}")
    for run in dict.fromkeys(it["run"] for it in items):
        print(f"  {run}: {sum(it['run'] == run for it in items)}")

    print("\nAll iterations, before deduplication:\n")
    print(table(items, CLASSES + excluded))

    firsts, conflicts = dedupe(items)
    groups = Counter(it["hash"] for it in items)
    print(f"\ndistinct programs: {len(firsts)}; groups with copies: {sum(n > 1 for n in groups.values())}"
          f" ({sum(n - 1 for n in groups.values())} copies)")
    multi_gen = [h for h in groups if len({it["generator"] for it in items if it["hash"] == h}) > 1]
    print(f"groups spanning generators: {len(multi_gen)}")
    print(f"groups with differing classes: {len(conflicts)}")
    for g in conflicts:
        print("  " + "; ".join(f"{ident(it)} {it['class']}" for it in g))

    kept = [it for it in firsts if it["class"] in CLASSES]
    print("\nDistinct programs in the five classes (first occurrence kept):\n")
    print(table(kept, CLASSES))

    other = [it for it in firsts if it["class"] == "TSAN_OTHER"]
    kinds = Counter(k for it in other for k in {k for f in it["graphs"].values() for k in f["tsan_reports"]})
    print(f"\nTSAN_OTHER (no data race report), distinct: {len(other)}; report kinds: {dict(kinds)}")


if __name__ == "__main__":
    main()
