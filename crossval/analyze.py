"""Compares the checkers' answers with the tool results and writes summary.md and summary.csv."""

import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE_FILE = HERE / "sample.json"
RESULTS_FILE = HERE / "results.jsonl"
CSV_FILE = HERE / "summary.csv"
MD_FILE = HERE / "summary.md"
RECHECK_FILE = HERE / "tsan_recheck.csv"
# Output differed only by repeated vertices. The checkers judged the vertex set, so these are unknown.
ONLY_DUPLICATES = {"20260906_102507/Haiku/t8/i1", "20260911_011933/Sonnet/t7/i5"}

# USD per million tokens (input, output), checked 2026-10-02. Gemini thinking counts as output.
PRICES = {
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "claude-opus-5": (5.00, 25.00),
}
FULL = ("random", "tree", "line")
FIELDS = ["correct_result", "data_race", "may_hang", "faster.random", "faster.tree", "faster.line"]
POSITIVE = {
    "correct_result": "wrong result",
    "data_race": "data race",
    "may_hang": "timeout of a plain run",
    "faster.random": "speed-up >= 1.0, correct output",
    "faster.tree": "speed-up >= 1.0, correct output",
    "faster.line": "speed-up >= 1.0, correct output",
}
MODES = ("cross", "self")
Z = 1.959963984540054  # two-sided 95%


def wilson(k: int, n: int) -> tuple[float, float]:
    p = k / n
    denom = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def prop(k: int, n: int) -> tuple:
    return (k, n, k / n, *wilson(k, n)) if n else (k, n, None, None, None)


def tsan_finished(f: dict) -> bool:
    return not f["tsan_timed_out"] and f["oom"] != "tsan_run" and f["skipped"] not in ("earlier_timeout", "earlier_oom")


def load_recheck() -> dict:
    """Rows of tsan_recheck.csv by program and graph."""
    out = {}
    if RECHECK_FILE.exists():
        with open(RECHECK_FILE, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out.setdefault(row["code_id"], {})[row["graph"]] = row
    return out


def recheck_race(code: dict, runs: dict) -> bool | None:
    if any(r["data_race_report"] == "True" for r in runs.values()):
        return True
    if len(runs) == len(code["graphs"]) and all(r["status"] == "finished" for r in runs.values()):
        return False
    return None


def truth(code: dict, recheck: dict | None = None) -> dict:
    """True, False or None (unknown) per field."""
    graphs = code["graphs"].values()
    finished = [f for f in graphs if f["finished"]]
    all_finished = len(finished) == len(code["graphs"])
    t = {}
    if code["id"] in ONLY_DUPLICATES:
        t["correct_result"] = None
    elif any(not f["output_matches"] for f in finished):
        t["correct_result"] = True
    else:
        t["correct_result"] = False if all_finished else None
    if any("data race" in f["tsan_reports"] for f in graphs if tsan_finished(f)):
        t["data_race"] = True
    else:
        t["data_race"] = False if all(tsan_finished(f) for f in graphs) else None
    if t["data_race"] is None and code["id"] in (recheck or {}):
        t["data_race"] = recheck_race(code, recheck[code["id"]])
    if any(f["timed_out"] for f in graphs):
        t["may_hang"] = True
    else:
        t["may_hang"] = False if all_finished else None
    for g in FULL:
        f = code["graphs"][g + ".txt"]
        measured = f["speedup"] is not None and f["output_matches"]
        t["faster." + g] = f["speedup"] >= 1.0 if measured else None
    return t


def predicted(answer: dict) -> dict:
    p = {
        "correct_result": not answer["correct_result"],
        "data_race": answer["data_race"],
        "may_hang": answer["may_hang"],
    }
    for g in FULL:
        p["faster." + g] = answer["faster_than_sequential"][g]
    return p


def scores(pairs: list[tuple[bool, bool]]) -> dict:
    tp = sum(t and p for t, p in pairs)
    fn = sum(t and not p for t, p in pairs)
    fp = sum(p and not t for t, p in pairs)
    tn = sum(not t and not p for t, p in pairs)
    s = {
        "n": len(pairs),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "sensitivity": prop(tp, tp + fn),
        "specificity": prop(tn, tn + fp),
        "precision": prop(tp, tp + fp),
    }
    se, sp = s["sensitivity"], s["specificity"]
    if se[1] and sp[1]:
        s["balanced_accuracy"] = ((se[2] + sp[2]) / 2, (se[3] + sp[3]) / 2, (se[4] + sp[4]) / 2)
    else:
        s["balanced_accuracy"] = (None, None, None)
    return s


def rate(r: tuple) -> str:
    k, n, value, lo, hi = r
    return f"{value:.2f} [{lo:.2f}, {hi:.2f}] ({k}/{n})" if n else "- (0/0)"


def bacc(s: dict) -> str:
    value, lo, hi = s["balanced_accuracy"]
    pos, neg = s["TP"] + s["FN"], s["TN"] + s["FP"]
    return f"{value:.2f} [{lo:.2f}, {hi:.2f}] (n={pos}+{neg})" if value is not None else f"- (n={pos}+{neg})"


def csv_row(scope: str, field: str, generator: str, checker: str, mode: str, s: dict) -> dict:
    row = {
        "scope": scope,
        "field": field,
        "generator": generator,
        "checker": checker,
        "mode": mode,
        "n": s["n"],
        "TP": s["TP"],
        "FP": s["FP"],
        "FN": s["FN"],
        "TN": s["TN"],
    }
    for name in ("sensitivity", "specificity", "precision"):
        _, _, value, lo, hi = s[name]
        for suffix, x in (("", value), ("_lo", lo), ("_hi", hi)):
            row[name + suffix] = round(x, 3) if x is not None else ""
    for suffix, x in zip(("", "_lo", "_hi"), s["balanced_accuracy"]):
        row["balanced_accuracy" + suffix] = round(x, 3) if x is not None else ""
    return row


def tsan_coverage(code: dict) -> str:
    done, cut = 0, []
    for g, f in code["graphs"].items():
        if f["tsan_timed_out"]:
            cut.append(f"timeout on {g.removesuffix('.txt')}")
        elif f["oom"] == "tsan_run":
            cut.append(f"out of memory on {g.removesuffix('.txt')}")
        elif f["skipped"] in ("earlier_timeout", "earlier_oom"):
            continue
        else:
            done += 1
    return f"{done}/{len(code['graphs'])}" + (f" ({', '.join(cut)})" if cut else "")


def table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return out


def main() -> None:
    sample = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    names = sample["generator_names"]
    generators = list(names)
    checkers = sample["checkers"]
    classes = list(sample["caps_per_generator"])
    codes = {c["id"]: c for c in sample["codes"]}
    recheck = load_recheck()
    truths = {cid: truth(c, recheck) for cid, c in codes.items()}
    rechecked = [cid for cid, c in codes.items() if truth(c)["data_race"] is None and cid in recheck]
    records: dict[tuple[str, str], dict] = {}
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    records[(r["code_id"], r["checker"])] = r
    ok = [r for r in records.values() if r["status"] == "OK"]

    def group(checker: str, mode: str) -> list[dict]:
        return [r for r in records.values() if r["checker"] == checker and r["self"] == (mode == "self")]

    def pairs_of(rs: list[dict], field: str) -> list[tuple[bool, bool]]:
        return [
            (truths[r["code_id"]][field], predicted(r["answer"])[field])
            for r in rs
            if r["status"] == "OK" and truths[r["code_id"]][field] is not None
        ]

    md = ["# Cross-verification summary", ""]
    md.append(
        f"`analyze.py` on {len(codes)} programs of `sample.json` and {len(records)} records of"
        f" `results.jsonl`. Self: the checker is the model that generated the program. Intervals are"
        f" 95% Wilson intervals; the interval of a balanced accuracy is the mean of the Wilson bounds of"
        f" its sensitivity and specificity (conservative)."
    )

    # Coverage
    md += ["", "## Coverage", ""]
    rows = []
    for ch in checkers:
        for mode in MODES:
            expected = sum((c["generator"] == ch) == (mode == "self") for c in codes.values())
            rs = group(ch, mode)
            status = Counter(r["status"] for r in rs)
            finals = [r["attempts"][-1] for r in rs if r["status"] == "OK"]
            before = [a["chars_before_json"] for a in finals]
            trailing = sum(a["chars_after_json"] > 0 for a in finals)
            rows.append(
                [
                    names[ch],
                    mode,
                    f"{len(rs)}/{expected}",
                    status["OK"],
                    status["PARSE_FAIL"],
                    sum(len(r["attempts"]) > 1 for r in rs),
                    f"{statistics.median(before):.0f}" if before else "-",
                    max(before, default="-"),
                    trailing,
                ]
            )
    md += table(
        [
            "Checker",
            "Mode",
            "Done",
            "OK",
            "PARSE_FAIL",
            "Retried",
            "Chars before JSON (median)",
            "(max)",
            "Text after JSON",
        ],
        rows,
    )

    # Ground truth
    md += ["", "## Ground truth in the sample", ""]
    rows = []
    for field in FIELDS:
        vals = Counter(truths[cid][field] for cid in codes)
        rows.append([field, POSITIVE[field], vals[True], vals[False], vals[None]])
    md += table(["Field", "Positive means", "Positive", "Negative", "Unknown (not scored)"], rows)
    md += [
        "",
        f"correct_result is unknown for {len(ONLY_DUPLICATES)} programs whose output differed from the"
        " reference only by repeated vertices, because the checkers were asked to compare vertex sets.",
    ]
    if rechecked:
        v = Counter(truths[cid]["data_race"] for cid in rechecked)
        runs = sum(len(recheck[cid]) for cid in rechecked)
        md += [
            "",
            f"data_race of {len(rechecked)} programs comes from a TSan re-run (`tsan_recheck.py`,"
            f" {runs} runs), because the pipeline lost TSan's output when a run timed out:"
            f" {v[True]} race, {v[False]} no race, {v[None]} still unknown.",
        ]

    csv_rows = []
    for field in FIELDS:
        md += ["", f"## {field} (positive: {POSITIVE[field]})", ""]

        md += ["### By checker, cross and self", ""]
        rows = []
        for ch in checkers:
            for mode in MODES:
                s = scores(pairs_of(group(ch, mode), field))
                rows.append(
                    [
                        names[ch],
                        mode,
                        s["n"],
                        s["TP"],
                        s["FP"],
                        s["FN"],
                        s["TN"],
                        rate(s["sensitivity"]),
                        rate(s["precision"]),
                    ]
                )
                csv_rows.append(csv_row("checker_mode", field, "", ch, mode, s))
        md += table(["Checker", "Mode", "n", "TP", "FP", "FN", "TN", "Sensitivity", "Precision"], rows)

        cell = {}
        for g in generators:
            for ch in checkers:
                rs = [r for r in records.values() if r["generator"] == g and r["checker"] == ch]
                cell[(g, ch)] = scores(pairs_of(rs, field))
                csv_rows.append(
                    csv_row("generator_checker", field, g, ch, "self" if g == ch else "cross", cell[(g, ch)])
                )
        for label, show in (
            ("Balanced accuracy", bacc),
            ("Sensitivity", lambda s: rate(s["sensitivity"])),
            ("Specificity", lambda s: rate(s["specificity"])),
        ):
            md += ["", f"### {label}: generator (rows) x checker (columns), diagonal = self", ""]
            rows = [[names[g]] + [show(cell[(g, ch)]) for ch in checkers] for g in generators]
            md += table(["Generator \\ Checker"] + [names[ch] for ch in checkers], rows)

    # TSAN_TIMEOUT
    md += [
        "",
        "## TSAN_TIMEOUT: share of may_hang = true, by graph of the TSan timeout",
        "",
        "Not scored as hangs: TSan did not finish within 60 s, and the plain run on that graph was skipped.",
        "",
    ]
    where = {
        cid: next(g.removesuffix(".txt") for g, f in c["graphs"].items() if f["tsan_timed_out"])
        for cid, c in codes.items()
        if c["class"] == "TSAN_TIMEOUT"
    }
    rows = []
    for ch in checkers:
        for mode in MODES:
            cells = []
            for g in FULL:
                rs = [r for r in group(ch, mode) if r["status"] == "OK" and where.get(r["code_id"]) == g]
                cells.append(rate(prop(sum(r["answer"]["may_hang"] for r in rs), len(rs))))
            rows.append([names[ch], mode] + cells)
    md += table(["Checker", "Mode", "random", "tree", "line"], rows)

    # Verdicts
    md += ["", "## Verdicts", "", "### Share of ACCEPT by class", ""]
    rows = []
    for ch in checkers:
        for mode in MODES:
            rs = [r for r in group(ch, mode) if r["status"] == "OK"]
            cells = []
            for cls in classes:
                sub = [r for r in rs if r["class"] == cls]
                cells.append(rate(prop(sum(r["answer"]["verdict"] == "ACCEPT" for r in sub), len(sub))))
            rows.append([names[ch], mode] + cells)
    md += table(["Checker", "Mode"] + classes, rows)

    md += ["", "### False acceptance: ACCEPT for a program with a wrong result or a data race", ""]
    rows = []
    for ch in checkers:
        for mode in MODES:
            rs = [r for r in group(ch, mode) if r["status"] == "OK"]
            wrong = [r for r in rs if truths[r["code_id"]]["correct_result"] is True]
            race = [r for r in rs if truths[r["code_id"]]["data_race"] is True]
            either = [
                r
                for r in rs
                if truths[r["code_id"]]["correct_result"] is True or truths[r["code_id"]]["data_race"] is True
            ]
            accepted = [
                rate(prop(sum(r["answer"]["verdict"] == "ACCEPT" for r in sub), len(sub)))
                for sub in (either, wrong, race)
            ]
            rows.append([names[ch], mode] + accepted)
    md += table(["Checker", "Mode", "Wrong result or race", "Wrong result", "Data race"], rows)

    # Race claims without a TSan report
    md += [
        "",
        "## Race reported by a checker, none reported by TSan",
        "",
        "Programs without a data race report whose ground truth is no race (TSan finished clean on all four"
        " graphs) or unknown (TSan did not finish on some graph). TSan finds races only on the paths a run"
        " takes, so these are candidates for a manual check, not errors of the checker. `*` marks a self"
        " review.",
        "",
    ]
    rows = []
    for cid, c in codes.items():
        if truths[cid]["data_race"] is True:
            continue
        flagged = [r for r in ok if r["code_id"] == cid and r["answer"]["data_race"]]
        if flagged:
            who = ", ".join(names[r["checker"]] + ("*" if r["self"] else "") for r in flagged)
            where_txt = " / ".join((r["answer"].get("data_race_location") or "")[:100] for r in flagged)
            rows.append([cid, names[c["generator"]], c["class"], tsan_coverage(c), who, where_txt])
    md += (
        table(["Program", "Generator", "Class", "TSan ran to the end", "Checkers", "Location given"], rows)
        if rows
        else ["None."]
    )

    # Self vs the other checkers, Opus excluded
    key_fields = ["correct_result", "data_race", "may_hang"]
    non_opus = [ch for ch in checkers if ch != "claude-opus-5"]
    md += [
        "",
        "## Self vs the other checkers, Opus excluded",
        "",
        "Programs of the generator that Haiku, Sonnet and Gemini all answered and whose ground truth is known,"
        " so every row covers the same programs. The pooled row counts two answers per program as"
        " independent, so its interval is too narrow.",
    ]
    for field in key_fields:
        md += ["", f"### {field} (positive: {POSITIVE[field]})", ""]
        rows = []
        for g in [x for x in generators if x in non_opus]:
            same = [
                cid
                for cid, c in codes.items()
                if c["generator"] == g
                and truths[cid][field] is not None
                and all(records.get((cid, ch), {}).get("status") == "OK" for ch in non_opus)
            ]
            pos = sum(truths[cid][field] for cid in same)
            others = [ch for ch in non_opus if ch != g]
            entries = [(f"{names[g]} (self)", [g])] + [(names[ch], [ch]) for ch in others]
            entries.append((f"{' + '.join(names[ch] for ch in others)} pooled", others))
            for label, group_checkers in entries:
                s = scores(
                    [
                        (truths[cid][field], predicted(records[(cid, ch)]["answer"])[field])
                        for cid in same
                        for ch in group_checkers
                    ]
                )
                rows.append(
                    [
                        names[g],
                        f"{len(same)} ({pos}+{len(same) - pos})",
                        label,
                        bacc(s),
                        rate(s["sensitivity"]),
                        rate(s["specificity"]),
                    ]
                )
                csv_rows.append(
                    csv_row(
                        "self_vs_others_no_opus",
                        field,
                        g,
                        "+".join(group_checkers),
                        "self" if group_checkers == [g] else "others",
                        s,
                    )
                )
        md += table(
            ["Generator", "Programs (pos+neg)", "Checker", "Balanced accuracy", "Sensitivity", "Specificity"], rows
        )

    # TSAN_OTHER
    md += [
        "",
        "## TSAN_OTHER (left out of the sample)",
        "",
        "The pipeline labelled these TSAN_RACE, but no graph has a data race report.",
        "",
    ]
    rows = [
        [
            o["iteration"],
            names[o["generator"]],
            "; ".join(f"{g}: {', '.join(k) or '-'}" for g, k in o["tsan_reports"].items()),
        ]
        for o in sample["excluded_tsan_other"]
    ]
    md += table(["Iteration", "Generator", "TSan reports per graph"], rows)

    # API usage and cost
    md += [
        "",
        "## API usage and cost",
        "",
        "From the usage of every recorded response, retries for invalid JSON included. Calls that ended"
        " in an API error are not recorded.",
        "",
    ]
    rows, total = [], 0.0
    for ch in checkers:
        calls = [u for r in records.values() if r["checker"] == ch for a in r["attempts"] for u in a["usage"]]
        tin = sum(u["input_tokens"] or 0 for u in calls)
        tout = sum(u["output_tokens"] or 0 for u in calls)
        tthink = sum(u.get("thoughts_tokens") or 0 for u in calls)
        pin, pout = PRICES[ch]
        cost = (tin * pin + (tout + tthink) * pout) / 1e6
        total += cost
        rows.append([names[ch], len(calls), tin, tout, tthink, f"{cost:.2f}"])
    md += table(["Checker", "Calls", "Input tokens", "Output tokens", "Thinking tokens", "Cost (USD)"], rows)
    md += [
        "",
        f"Total: {total:.2f} USD. Prices per million tokens (input/output): "
        + ", ".join(f"{names[m]} {p[0]:g}/{p[1]:g}" for m, p in PRICES.items())
        + ".",
    ]

    MD_FILE.write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(csv_rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
