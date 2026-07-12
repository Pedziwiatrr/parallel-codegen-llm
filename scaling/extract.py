import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "extracted"

SOURCES = [
    (ROOT / "runs/20260615_184325_partial.json", "claude-haiku-4-5-20251001", "haiku"),
    (ROOT / "runs/20260615_184325_partial.json", "claude-sonnet-4-6", "sonnet"),
    (ROOT / "runs/20260615_195219.json", "gemini-2.5-flash", "gemini"),
]

GRAPHS = ["random.txt", "tree.txt", "line.txt"]
TREE_OVERHEAD_LIMIT = 1.10


def extract_cpp(text: str) -> str:
    start = text.find("```cpp")
    if start == -1:
        return text
    start += len("```cpp")
    end = text.find("```", start)
    if end == -1:
        return text[start:].strip()
    return text[start:end].strip()


def entry_clean(e: dict) -> bool:
    return (
        e["compile_ok"]
        and e["tsan_clean"]
        and e["output_matches"]
        and not e["timed_out"]
        and e["parallel_ms"] is not None
    )


def iteration_qualifies_nearmiss(evaluation: dict) -> bool:
    for g in GRAPHS:
        if g not in evaluation or not entry_clean(evaluation[g]):
            return False
    for g in ("random.txt", "line.txt"):
        e = evaluation[g]
        if e["parallel_ms"] > e["sequential_ms"]:
            return False
    t = evaluation["tree.txt"]
    return t["parallel_ms"] / t["sequential_ms"] <= TREE_OVERHEAD_LIMIT


def tree_ratio(evaluation: dict) -> float:
    t = evaluation["tree.txt"]
    return t["parallel_ms"] / t["sequential_ms"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    all_qualifying = []

    for path, model_full, model_short in SOURCES:
        data = json.loads(path.read_text())
        trials = [t for t in data["trials"] if t["model"] == model_full]
        print(f"{model_short}: {len(trials)} trials from {path.name}")

        for t in trials:
            if t["success"]:
                h = t["history"][-1]
                code = extract_cpp(h["response"])
                status, iteration, ev = "winner", h["iteration"], h["evaluation"]
            else:
                qualifying = [
                    h for h in t["history"] if iteration_qualifies_nearmiss(h["evaluation"])
                ]
                for h in qualifying:
                    all_qualifying.append(
                        (model_short, t["trial"], h["iteration"], tree_ratio(h["evaluation"]))
                    )
                if not qualifying:
                    continue
                best = min(qualifying, key=lambda h: (tree_ratio(h["evaluation"]), -h["iteration"]))
                code = extract_cpp(best["response"])
                status, iteration, ev = "nearmiss", best["iteration"], best["evaluation"]

            fname = f"{model_short}_trial{t['trial']}_{status}.cpp"
            (OUT_DIR / fname).write_text(code + "\n")
            row = {
                "file": fname,
                "model": model_short,
                "trial": t["trial"],
                "iteration": iteration,
                "status": status,
            }
            for g in GRAPHS:
                key = g.removesuffix(".txt")
                row[f"{key}_par_ms"] = round(ev[g]["parallel_ms"], 1)
                row[f"{key}_seq_ms"] = round(ev[g]["sequential_ms"], 1)
            rows.append(row)
            print(f"  {fname}  (iteration {iteration})")

    with open(OUT_DIR / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nTotal: {len(rows)} files "
          f"({sum(1 for r in rows if r['status'] == 'winner')} winner, "
          f"{sum(1 for r in rows if r['status'] == 'nearmiss')} near-miss)")
    print("\nAll qualifying near-miss iterations (model, trial, iteration, tree speedup):")
    for m, tr, it, ratio in all_qualifying:
        print(f"  {m} trial {tr} iter {it}: tree speedup = {1 / ratio:.3f}")


if __name__ == "__main__":
    main()
