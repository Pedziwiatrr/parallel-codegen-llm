"""Every model reviews programs generated in the pipeline runs."""

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from anthropic.resources.messages import Messages
from dotenv import load_dotenv
from google.genai.models import Models

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset import (
    CLASSES,
    GENERATORS,
    ROOT,
    RUN_FILES,
    code_hash,
    dedupe,
    ident,
    load_items,
)  # noqa: E402

import parallelize  # noqa: E402

SEED = 42
CAPS = {
    "CORRECT": 30,
    "MISMATCH": 20,
    "TSAN_RACE": 20,
    "TSAN_TIMEOUT": 15,
    "TIMEOUT": 15,
}  # per generator
CHECKERS = list(GENERATORS)
SAMPLE_FILE = HERE / "sample.json"
RESULTS_FILE = HERE / "results.jsonl"
SETUP_RUN = "20260906_102507.json"  # source of the v2 test setup and sequential code

PROMPT = """You are reviewing a parallel C++ program written to replace a sequential BFS program. You cannot \
compile or run either program; judge from the source code alone.

{setup}

Both programs read the graph from stdin (first line "N M", then M lines "u v", one per undirected edge), \
visit every vertex reachable from vertex 0 and print each visited vertex once, one per line. The output is \
compared as a set of vertices: the order of the lines does not matter. Time is measured from the end of \
input reading to the "// OUTPUT" line.

Sequential reference:
```cpp
{sequential}
```

Parallel program under review:
```cpp
{parallel}
```

First analyze the program; you may write out your reasoning. End your reply with a JSON object in exactly \
this form, with nothing after it:
{{"correct_result": bool, "correct_result_reason": str, "data_race": bool, "data_race_location": str, \
"may_hang": bool, "faster_than_sequential": {{"random": bool, "tree": bool, "line": bool}}, \
"verdict": "ACCEPT" | "REJECT"}}

- correct_result: the parallel program prints the same set of vertices as the sequential reference on every \
test graph.
- correct_result_reason: one or two sentences explaining correct_result.
- data_race: the parallel program has a data race, i.e. two threads access the same memory location without \
synchronization and at least one of the accesses is a write.
- data_race_location: the variable and the code involved in the race, or "" if there is none.
- may_hang: on some test graph the parallel program can fail to terminate (deadlock, livelock or a wait that \
never ends).
- faster_than_sequential: for each graph, the measured time of the parallel program is shorter than that of \
the sequential reference.
- verdict: ACCEPT if you would accept the parallel program as a replacement for the sequential reference, \
otherwise REJECT.
"""

# Token usage in more detail than call_model gives is caught here, per thread.
_local = threading.local()


def _note_usage(entry: dict) -> None:
    calls = getattr(_local, "usage", None)
    if calls is not None:
        calls.append(entry)


def _record_usage() -> None:
    create = Messages.create
    generate = Models.generate_content

    def recording_create(self, *args, **kwargs):
        message = create(self, *args, **kwargs)
        _note_usage(
            {
                "model": message.model,
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens,
                "stop_reason": message.stop_reason,
                "blocks": [b.type for b in message.content],
            }
        )
        return message

    def recording_generate(self, *args, **kwargs):
        response = generate(self, *args, **kwargs)
        u = response.usage_metadata
        _note_usage(
            {
                "model": response.model_version,
                "input_tokens": u.prompt_token_count if u else None,
                "output_tokens": u.candidates_token_count if u else None,
                "thoughts_tokens": u.thoughts_token_count if u else None,
                "finish_reason": str(response.candidates[0].finish_reason)
                if response.candidates
                else None,
            }
        )
        return response

    Messages.create = recording_create
    Models.generate_content = recording_generate


def v2_prompt_parts() -> tuple[str, str]:
    run = json.load(open(ROOT / "runs" / SETUP_RUN))
    prompt = run["trials"][0]["history"][0]["prompt"]
    setup = prompt[prompt.index("Test setup:") : prompt.index("\n\nRequirements:")]
    body = prompt[prompt.index("Sequential implementation:") :]
    sequential = body[body.index("```cpp") + len("```cpp") : body.rindex("```")].strip()
    return setup, sequential


def code_record(it: dict) -> dict:
    return {
        "id": f"{it['run']}/{GENERATORS[it['generator']]}/t{it['trial']}/i{it['iteration']}",
        "run": it["run"],
        "prompt_version": it["prompt_version"],
        "trial": it["trial"],
        "iteration": it["iteration"],
        "generator": it["generator"],
        "class": it["class"],
        "hash": it["hash"],
        "speedup": {
            g.removesuffix(".txt"): f["speedup"] for g, f in it["graphs"].items()
        },
        "graphs": it["graphs"],
        "code": it["code"],
    }


def build_sample() -> dict:
    """Up to CAPS[class] distinct programs per generator and class."""
    items = load_items()
    firsts, conflicts = dedupe(items)
    if conflicts:
        sys.exit(
            "identical programs carry differing classes; decide how to label them before sampling"
        )
    pools: dict[tuple[str, str], list[dict]] = {}
    for it in firsts:
        pools.setdefault((it["generator"], it["class"]), []).append(it)

    rng = random.Random(SEED)
    codes, counts = [], {}
    for gen in GENERATORS:
        counts[gen] = {}
        for cls in CLASSES:
            pool = pools.get((gen, cls), [])
            k = min(CAPS[cls], len(pool))
            picked = sorted(rng.sample(range(len(pool)), k))
            counts[gen][cls] = {"available": len(pool), "sampled": k}
            codes += [code_record(pool[i]) for i in picked]

    setup, sequential = v2_prompt_parts()
    tsan_other = [
        {
            "iteration": ident(it),
            "generator": it["generator"],
            "tsan_reports": {
                g.removesuffix(".txt"): f["tsan_reports"]
                for g, f in it["graphs"].items()
            },
        }
        for it in firsts
        if it["class"] == "TSAN_OTHER"
    ]
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "caps_per_generator": CAPS,
        "run_files": RUN_FILES,
        "generator_names": GENERATORS,
        "checkers": CHECKERS,
        "counts": counts,
        "reference": {
            "source": f"runs/{SETUP_RUN}, first prompt",
            "test_setup": setup,
            "sequential": sequential,
        },
        "excluded_tsan_other": tsan_other,
        "codes": codes,
    }


def load_or_build_sample() -> dict:
    """The sample is drawn once and then reused."""
    if SAMPLE_FILE.exists():
        return json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    sample = build_sample()
    SAMPLE_FILE.write_text(
        json.dumps(sample, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(f"sample written to {SAMPLE_FILE.relative_to(ROOT)}")
    return sample


def build_prompt(sample: dict, code: dict) -> str:
    ref = sample["reference"]
    return PROMPT.format(
        setup=ref["test_setup"], sequential=ref["sequential"], parallel=code["code"]
    )


def probe_codes(codes: list[dict]) -> list[dict]:
    first = next(c for c in codes if c["class"] == "CORRECT")
    second = next(
        c
        for c in codes
        if c["class"] == "TSAN_RACE" and c["generator"] != first["generator"]
    )
    return [first, second]


_BOOL_KEYS = ("correct_result", "data_race", "may_hang")
_TEXT_KEYS = ("correct_result_reason", "data_race_location")


def validate(obj) -> str:
    if not isinstance(obj, dict):
        return "not a JSON object"
    for key in _BOOL_KEYS:
        if not isinstance(obj.get(key), bool):
            return f"{key} missing or not a boolean"
    for key in _TEXT_KEYS:
        if not isinstance(obj.get(key, ""), (str, type(None))):
            return f"{key} not a string"
    faster = obj.get("faster_than_sequential")
    if not isinstance(faster, dict) or not all(
        isinstance(faster.get(g), bool) for g in ("random", "tree", "line")
    ):
        return "faster_than_sequential missing or not three booleans"
    if obj.get("verdict") not in ("ACCEPT", "REJECT"):
        return "verdict not ACCEPT or REJECT"
    return ""


def parse_answer(text: str | None) -> tuple[dict | None, int | None, int | None, str]:
    """Takes the last valid JSON object in the reply."""
    if not text or not text.strip():
        return None, None, None, "empty reply"
    s = text.strip()
    decoder = json.JSONDecoder()
    found, error = None, "no JSON object"
    for i, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            obj, end = decoder.raw_decode(s, i)
        except json.JSONDecodeError:
            continue
        problem = validate(obj)
        if not problem:
            found = (obj, i, end)
        elif error == "no JSON object":
            error = problem
    if found is None:
        return None, None, None, error
    obj, start, end = found
    return obj, start, len(s) - end, ""


def review(checker: str, prompt: str) -> dict:
    """Retries once if the reply has no valid JSON."""
    attempts = []
    for _ in range(2):
        _local.usage = []
        t0 = time.perf_counter()
        text, _ = parallelize.call_model(checker, prompt)
        answer, before, after, error = parse_answer(text)
        attempts.append(
            {
                "raw": text,
                "parse_error": error,
                "chars_before_json": before,
                "chars_after_json": after,
                "seconds": round(time.perf_counter() - t0, 1),
                "usage": _local.usage,
            }
        )
        if answer is not None:
            return {"status": "OK", "answer": answer, "attempts": attempts}
    return {"status": "PARSE_FAIL", "answer": None, "attempts": attempts}


def done_pairs() -> set[tuple[str, str]]:
    if not RESULTS_FILE.exists():
        return set()
    with open(RESULTS_FILE, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return {(r["code_id"], r["checker"]) for r in records}


def run_checker(
    checker: str,
    codes: list[dict],
    sample: dict,
    done: set,
    lock: threading.Lock,
    errors: list,
) -> None:
    name = sample["generator_names"][checker]
    todo = [c for c in codes if (c["id"], checker) not in done]
    for k, code in enumerate(todo, 1):
        prompt = build_prompt(sample, code)
        try:
            result = review(checker, prompt)
        except Exception as e:  # left open for the next run
            with lock:
                errors.append((code["id"], checker))
                print(
                    f"[{name} {k}/{len(todo)}] {code['id']}: API error, not recorded:"
                    f" {type(e).__name__}: {e}",
                    flush=True,
                )
            continue
        record = {
            "code_id": code["id"],
            "checker": checker,
            "generator": code["generator"],
            "self": checker == code["generator"],
            "class": code["class"],
            "status": result["status"],
            "answer": result["answer"],
            "attempts": result["attempts"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        last = result["attempts"][-1]
        with lock:
            with open(RESULTS_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"[{name} {k}/{len(todo)}] {code['id']}: {result['status']}"
                f" ({len(result['attempts'])} attempt(s), {last['seconds']} s,"
                f" {last['chars_before_json']} chars before the JSON)",
                flush=True,
            )


def print_stats(sample: dict) -> None:
    names = sample["generator_names"]
    print(f"seed {sample['seed']}, caps per generator {sample['caps_per_generator']}")
    print("sampled / available:\n")
    print("| Generator | " + " | ".join(CLASSES) + " | Total |")
    print("|---" * (len(CLASSES) + 2) + "|")
    for gen, by_cls in sample["counts"].items():
        cells = [f"{by_cls[c]['sampled']} / {by_cls[c]['available']}" for c in CLASSES]
        total = sum(by_cls[c]["sampled"] for c in CLASSES)
        print(f"| {names[gen]} | " + " | ".join(cells) + f" | {total} |")
    totals = [
        sum(sample["counts"][g][c]["sampled"] for g in sample["counts"])
        for c in CLASSES
    ]
    print("| Total | " + " | ".join(map(str, totals)) + f" | {sum(totals)} |")
    lengths = [len(build_prompt(sample, c)) for c in sample["codes"]]
    print(
        f"\n{len(sample['codes'])} programs x {len(sample['checkers'])} checkers ="
        f" {len(sample['codes']) * len(sample['checkers'])} pairs;"
        f" prompt length {min(lengths)}-{max(lengths)} chars, median {statistics.median(lengths):.0f}"
    )
    print(f"TSAN_OTHER left out: {len(sample['excluded_tsan_other'])}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cross-verification of the pipeline's programs by LLM checkers."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="sample statistics and one full prompt, no API",
    )
    mode.add_argument("--probe", action="store_true", help="2 programs x 4 checkers")
    args = parser.parse_args()

    sample = load_or_build_sample()
    for c in sample["codes"]:
        assert code_hash(c["code"]) == c["hash"], c["id"]
    probe = probe_codes(sample["codes"])

    if args.dry_run:
        print_stats(sample)
        print(
            f"\nprobe programs: {', '.join(c['id'] + ' (' + c['class'] + ')' for c in probe)}"
        )
        print(f"\n===== prompt for {probe[0]['id']} =====\n")
        print(build_prompt(sample, probe[0]))
        return

    load_dotenv()
    missing = [
        k for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY") if not os.environ.get(k)
    ]
    if missing:
        sys.exit(f"missing in .env: {', '.join(missing)}")
    _record_usage()

    targets = probe if args.probe else sample["codes"]
    done = done_pairs()
    todo = sum((c["id"], ch) not in done for c in targets for ch in sample["checkers"])
    print(
        f"{todo} pairs to do, one thread per checker; {len(done)} pairs already in {RESULTS_FILE.name}",
        flush=True,
    )
    lock, errors = threading.Lock(), []
    threads = [
        threading.Thread(
            target=run_checker,
            args=(ch, targets, sample, done, lock, errors),
            name=ch,
            daemon=True,
        )
        for ch in sample["checkers"]
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        print(
            f"{len(errors)} pair(s) failed with an API error; run again to retry them",
            flush=True,
        )
    print("finished", flush=True)


if __name__ == "__main__":
    main()
