import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "verify"
N = 100_000
TOPOLOGIES = ["random", "tree", "line"]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with open(HERE / "results.csv") as f:
        rows = [r for r in csv.DictReader(f)
                if r["status"] == "winner" and int(r["n"]) == N]

    files = sorted({r["file"] for r in rows})
    out_rows = []
    verdicts = {}
    for fname in files:
        per_topo = {r["topology"]: r for r in rows if r["file"] == fname}
        passes_all = all(
            float(per_topo[t]["par_ms"]) <= float(per_topo[t]["seq_ms"])
            for t in TOPOLOGIES
        )
        verdicts[fname] = passes_all
        for t in TOPOLOGIES:
            r = per_topo[t]
            out_rows.append({
                "file": fname,
                "topology": t,
                "n": N,
                "seq_ms": r["seq_ms"],
                "par_ms": r["par_ms"],
                "speedup": r["speedup"],
                "pass_topo": float(r["par_ms"]) <= float(r["seq_ms"]),
                "pass_all_topos": passes_all,
            })

    path = OUT / "winners_100k.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    n_pass = sum(verdicts.values())
    print(f"saved {path}")
    for fname, v in verdicts.items():
        sp = {r['topology']: r['speedup'] for r in out_rows if r['file'] == fname}
        print(f"  {fname}: pass={v}  speedup random={sp['random']} tree={sp['tree']} line={sp['line']}")
    print(f"pipeline speed criterion (par <= seq on all graphs) under algorithm-only "
          f"measurement: {n_pass} of {len(files)} winners pass")


if __name__ == "__main__":
    main()
