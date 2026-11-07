import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "plots"

LABELS = {
    "en": {
        "topo": {"random": "Random graph", "tree": "Binary tree", "line": "Chain"},
        "xlabel_n": "Number of vertices N",
        "ylabel_speedup": "Speedup ($T_{seq}$ / $T_{par}$)",
        "ylabel_time": "Execution time [ms]",
        "seq_ref": "Sequential reference",
        "succ_trials": "Successful trials",
        "fail_trials": "Failed trials",
        "winner": "winner",
        "nearmiss": "near-miss",
        "nearmiss_ylabel": "Speedup ($T_{seq}$ / $T_{par}$), binary tree",
        "nearmiss_codes": "near-miss codes",
        "parity": "parity ($T_{par} = T_{seq}$)",
        "decimal": ".",
    },
    "pl": {
        "topo": {"random": "Graf losowy", "tree": "Drzewo binarne", "line": "Łańcuch"},
        "xlabel_n": "Liczba wierzchołków N",
        "ylabel_speedup": "Przyśpieszenie ($T_{seq}$ / $T_{par}$)",
        "ylabel_time": "Czas wykonania [ms]",
        "seq_ref": "Referencja sekwencyjna",
        "succ_trials": "Udane próby",
        "fail_trials": "Nieudane próby",
        "winner": "zwycięzca",
        "nearmiss": "prawie udany",
        "nearmiss_ylabel": "Przyśpieszenie ($T_{seq}$ / $T_{par}$), drzewo binarne",
        "nearmiss_codes": "kody prawie udane",
        "parity": "próg $T_{par} = T_{seq}$",
        "decimal": ",",
    },
}
L = LABELS["en"]

TOPOLOGIES = ["random", "tree", "line"]

MODEL_COLOR = {"sonnet": "tab:blue", "gemini": "tab:orange", "haiku": "tab:green"}
MODEL_LABEL = {
    "claude-haiku-4-5-20251001": "Claude Haiku 4.5",
    "claude-sonnet-4-6": "Claude Sonnet 4.6",
    "gemini-2.5-flash": "Gemini 2.5 Flash",
}
FAILURE_ORDER = [
    "COMPILE_FAIL",
    "INSTRUMENT_FAIL",
    "TSAN_RACE",
    "TSAN_TIMEOUT",
    "TIMEOUT",
    "MISMATCH",
    "SLOWER",
]
FAILURE_COLOR = {
    "COMPILE_FAIL": "#7f7f7f",
    "INSTRUMENT_FAIL": "#c7c7c7",
    "TSAN_RACE": "#d62728",
    "TSAN_TIMEOUT": "#ff9896",
    "TIMEOUT": "#9467bd",
    "MISMATCH": "#ff7f0e",
    "SLOWER": "#1f77b4",
}

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


class DecimalFormatter(ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", L["decimal"])


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {name}.png")


def code_label(row: dict) -> str:
    m = row["model"].capitalize()
    s = L["winner"] if row["status"] == "winner" else L["nearmiss"]
    return f"{m} t{row['trial']} ({s})"


def code_style(row: dict) -> dict:
    return {
        "color": MODEL_COLOR[row["model"]],
        "linestyle": "-" if row["status"] == "winner" else "--",
        "marker": "o" if row["status"] == "winner" else "s",
        "markersize": 3.5,
        "linewidth": 1.2,
        "alpha": 0.85,
    }


def load_results() -> list[dict]:
    with open(HERE / "results.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["n"] = int(r["n"])
        r["trial"] = int(r["trial"])
        for k in ("seq_ms", "par_ms", "speedup"):
            r[k] = float(r[k]) if r[k] else None
        r["correct"] = r["correct"] == "True"
        r["timeout"] = r["timeout"] == "True"
    return rows


def valid(r: dict) -> bool:
    return r["correct"] and not r["timeout"] and r["par_ms"] is not None


def plot_speedup(rows: list[dict]) -> None:
    files = sorted({r["file"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, topo in zip(axes, TOPOLOGIES):
        for f in files:
            pts = sorted(
                (
                    r
                    for r in rows
                    if r["file"] == f and r["topology"] == topo and valid(r)
                ),
                key=lambda r: r["n"],
            )
            if not pts:
                continue
            ax.plot(
                [r["n"] for r in pts],
                [r["speedup"] for r in pts],
                label=code_label(pts[0]),
                **code_style(pts[0]),
            )
        ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
        ax.set_xscale("log")
        ax.set_title(L["topo"][topo])
        ax.set_xlabel(L["xlabel_n"])
    axes[0].set_ylabel(L["ylabel_speedup"])
    axes[0].yaxis.set_major_formatter(DecimalFormatter())
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        h, l = ax.get_legend_handles_labels()
        for hi, li in zip(h, l):
            if li not in labels:
                handles.append(hi)
                labels.append(li)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        fontsize=8,
    )
    save(fig, "speedup_vs_n")


def plot_times(rows: list[dict]) -> None:
    files = sorted({r["file"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, topo in zip(axes, TOPOLOGIES):
        seq_pts = {}
        for r in rows:
            if r["topology"] == topo and r["seq_ms"] is not None:
                seq_pts[r["n"]] = r["seq_ms"]
        ns = sorted(seq_pts)
        ax.plot(
            ns,
            [seq_pts[n] for n in ns],
            color="black",
            linewidth=2.0,
            label=L["seq_ref"],
            zorder=5,
        )
        for f in files:
            pts = sorted(
                (
                    r
                    for r in rows
                    if r["file"] == f and r["topology"] == topo and valid(r)
                ),
                key=lambda r: r["n"],
            )
            if not pts:
                continue
            ax.plot(
                [r["n"] for r in pts],
                [r["par_ms"] for r in pts],
                label=code_label(pts[0]),
                **code_style(pts[0]),
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(L["topo"][topo])
        ax.set_xlabel(L["xlabel_n"])
    axes[0].set_ylabel(L["ylabel_time"])
    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for hi, li in zip(h, l):
            if li not in labels:
                handles.append(hi)
                labels.append(li)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        fontsize=8,
    )
    save(fig, "time_vs_n")


def load_pipeline_trials() -> dict[str, list[dict]]:
    d1 = json.loads((ROOT / "runs/20260615_184325_partial.json").read_text())
    d2 = json.loads((ROOT / "runs/20260615_195219.json").read_text())
    out: dict[str, list[dict]] = {}
    for t in d1["trials"]:
        if t["model"].startswith("claude"):
            out.setdefault(t["model"], []).append(t)
    for t in d2["trials"]:
        out.setdefault(t["model"], []).append(t)
    return out


def plot_success(trials_by_model: dict[str, list[dict]]) -> None:
    models = ["claude-haiku-4-5-20251001", "claude-sonnet-4-6", "gemini-2.5-flash"]
    succ = [sum(1 for t in trials_by_model[m] if t["success"]) for m in models]
    total = [len(trials_by_model[m]) for m in models]

    fig, ax = plt.subplots(figsize=(5, 3.2))
    x = range(len(models))
    ax.bar(x, succ, width=0.55, color=["tab:green", "tab:blue", "tab:orange"])
    for xi, (s, n) in enumerate(zip(succ, total)):
        ax.text(xi, s + 0.12, f"{s}/{n}", ha="center", fontsize=10)
    ax.set_xticks(list(x))
    ax.set_xticklabels([MODEL_LABEL[m] for m in models], fontsize=9)
    ax.set_ylabel(L["succ_trials"])
    ax.set_ylim(0, max(total))
    ax.set_yticks(range(0, max(total) + 1, 2))
    save(fig, "success_rate")


def plot_failures(trials_by_model: dict[str, list[dict]]) -> None:
    models = ["claude-haiku-4-5-20251001", "claude-sonnet-4-6", "gemini-2.5-flash"]
    counts = {
        m: Counter(
            t["failure_type"]
            for t in trials_by_model[m]
            if not t["success"] and t.get("failure_type")
        )
        for m in models
    }
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    x = range(len(models))
    bottom = [0.0] * len(models)
    for ft in FAILURE_ORDER:
        vals = [counts[m].get(ft, 0) for m in models]
        if not any(vals):
            continue
        ax.bar(
            x,
            vals,
            width=0.55,
            bottom=bottom,
            label=ft.replace("_", " "),
            color=FAILURE_COLOR[ft],
        )
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(list(x))
    ax.set_xticklabels([MODEL_LABEL[m] for m in models], fontsize=9)
    ax.set_ylabel(L["fail_trials"])
    ax.legend(fontsize=8)
    save(fig, "failure_types")


def plot_nearmiss_tree(rows: list[dict]) -> None:
    nm = [r for r in rows if r["status"] == "nearmiss" and r["topology"] == "tree"]
    files = sorted({r["file"] for r in nm})
    fig, ax = plt.subplots(figsize=(6, 4))
    # one legend entry per model
    first, count = {}, Counter()
    for f in files:
        pts = sorted(
            (r for r in nm if r["file"] == f and valid(r)), key=lambda r: r["n"]
        )
        if not pts:
            continue
        (line,) = ax.plot(
            [r["n"] for r in pts], [r["speedup"] for r in pts], **code_style(pts[0])
        )
        first.setdefault(pts[0]["model"], line)
        count[pts[0]["model"]] += 1
    parity = ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlabel(L["xlabel_n"])
    ax.set_ylabel(L["nearmiss_ylabel"])
    ax.yaxis.set_major_formatter(DecimalFormatter())
    models = [m for m in MODEL_COLOR if m in first]
    handles = [first[m] for m in models] + [parity]
    labels = [f"{m.capitalize()} ({count[m]} {L['nearmiss_codes']})" for m in models]
    labels.append(L["parity"])
    ax.legend(
        handles, labels, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5)
    )
    save(fig, "nearmiss_tree")


def main() -> None:
    global L
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["en", "pl"], default="en")
    args = parser.parse_args()
    L = LABELS[args.lang]

    OUT.mkdir(exist_ok=True)
    trials_by_model = load_pipeline_trials()
    plot_success(trials_by_model)
    plot_failures(trials_by_model)

    if (HERE / "results.csv").exists():
        rows = load_results()
        plot_speedup(rows)
        plot_times(rows)
        plot_nearmiss_tree(rows)
    else:
        print("results.csv not found, skipping scaling plots")


if __name__ == "__main__":
    main()
