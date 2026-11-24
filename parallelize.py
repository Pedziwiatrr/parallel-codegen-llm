import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

try:  # Linux only, on Windows this module only analyses run files
    import resource
except ImportError:
    resource = None

import anthropic
from dotenv import load_dotenv
from google import genai

sys.path.insert(0, str(Path(__file__).resolve().parent / "scaling"))
from instrument import OUTPUT_MARKER, instrument

import gen_graphs

SEQUENTIAL_CPP = Path("experiments/bfs/sequential_v5.cpp")  # v1-v4 used sequential.cpp
RUNS_DIR = Path("runs")
INPUT_FILES = [
    ("random.txt", "full"),
    ("tree.txt", "full"),
    ("line.txt", "full"),
    ("disconnected.txt", "correctness_only"),
]
INPUT_MODES = dict(INPUT_FILES)
SPEEDUP_THRESHOLDS = {"random.txt": 1.1, "tree.txt": 1.0, "line.txt": 0.85}
MAX_ITERATIONS = 8
NUM_TRIALS = 8
TIMEOUT_S = 60  # per run of a binary
API_TIMEOUT_S = 300  # per API call, a timeout is retried
MEMORY_LIMIT_GB = 8  # per process, a runaway allocation dies instead of hanging
MAX_OUTPUT_TOKENS = 16000  # a truncated answer costs a whole iteration
SEQ_REPS = 5  # median of this many sequential runs per graph
PAR_REPS = 3  # median of this many timed parallel runs per graph
TMP_DIR = Path.home() / ".cache" / "pgllm"
MODELS = [
    "claude-haiku-4-5-20251001",
    "claude-sonnet-4-6",
    "gemini-2.5-flash",
    "claude-opus-5-5",
]
PROMPT_VERSION = 6  # v2-v5 are the commits 6440404, b102c4b, e2c3120 and 8ec0715
EFFORTS = ("low", "medium", "high", "xhigh", "max")
CLAUDE_MODELS = {
    "claude-haiku-4-5-20251001": {
        "max_tokens": 64000,
        "thinking": "budget",
        "effort": None,
        "efforts": (),
        "efforts_no_thinking": (),
    },
    "claude-sonnet-4-6": {
        "max_tokens": 128000,
        "thinking": "adaptive",
        "effort": "high",
        "efforts": ("low", "medium", "high", "max"),
        "efforts_no_thinking": ("low", "medium", "high", "max"),
    },
    "claude-opus-5": {  # v4 and crossval
        "max_tokens": 128000,
        "thinking": "adaptive",
        "effort": "high",
        "efforts": EFFORTS,
        "efforts_no_thinking": ("low", "medium", "high"),
    },
    "claude-opus-5-5": {
        "max_tokens": 128000,
        "thinking": "always",
        "effort": "medium",
        "efforts": EFFORTS,
        "efforts_no_thinking": (),  # thinking cannot be disabled
    },
}
THREADS_ENV = "PGLLM_THREADS"
THREAD_COUNTS = [4, 8, 16]
THREAD_COSTS_CPP = Path("experiments/bfs/thread_costs.cpp")


class EmptyResponse(RuntimeError):
    """An answer without a text block."""


def _is_timeout(e: Exception) -> bool:
    """True for timeouts and connection failures of either SDK."""
    name = type(e).__name__.lower()
    return (
        isinstance(e, TimeoutError)
        or "timeout" in name
        or "connecterror" in name
        or "timed out" in str(e).lower()
    )


def _usage(input_tokens: int, output_tokens: int, stop_reason: str) -> dict:
    """Token counts and stop reason of one response."""
    if stop_reason == "max_tokens":
        print(f"  stop_reason max_tokens after {output_tokens} output tokens")
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "stop_reason": stop_reason,
    }


def _call_gemini(model_name: str, prompt: str) -> tuple[str, list[dict]]:
    """Call Gemini, retrying transient errors and timeouts."""
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"timeout": API_TIMEOUT_S * 1000},  # milliseconds
    )
    attempt = 0
    while True:
        attempt += 1
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            u = response.usage_metadata
            finish = (
                response.candidates[0].finish_reason if response.candidates else None
            )
            usage = _usage(
                u and u.prompt_token_count,
                # thinking counts as output, as for Claude
                u and (u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
                finish and finish.lower(),
            )
            return response.text, [usage]
        except Exception as e:
            if attempt == 8:
                raise
            code = getattr(e, "status_code", None) or getattr(e, "code", None)
            if code not in (429, 503) and not _is_timeout(e):
                raise
            wait = 30 * attempt
            print(f"  [{code or type(e).__name__}] retrying in {wait}s...")
            time.sleep(wait)


def claude_settings(
    model_name: str, thinking: bool = False, effort: str | None = None
) -> dict:
    """Request settings for one Claude model, ValueError for an effort it rejects."""
    model = CLAUDE_MODELS[model_name]
    thinking = thinking or model["thinking"] == "always"
    if not thinking:
        # effort only when given, as the model's default applies without it
        settings = {"max_tokens": MAX_OUTPUT_TOKENS, "thinking": {"type": "disabled"}}
        level, levels = effort, model["efforts_no_thinking"]
    else:
        settings = {"max_tokens": model["max_tokens"]}
        if model["thinking"] == "budget":
            budget = model["max_tokens"] - MAX_OUTPUT_TOKENS
            settings["thinking"] = {"type": "enabled", "budget_tokens": budget}
        else:
            settings["thinking"] = {"type": "adaptive"}
        level, levels = effort or model["effort"], model["efforts"]
    if level:
        if level not in levels:
            raise ValueError(
                f"{model_name} {'with' if thinking else 'without'} thinking"
                f" accepts effort {', '.join(levels) or 'none'}, not {level}"
            )
        settings["output_config"] = {"effort": level}
    return settings


def _status_code(e: Exception) -> int | None:
    """Status code of an API error, also of one inside a stream."""
    body = getattr(e, "body", None)
    kind = body.get("error", {}).get("type") if isinstance(body, dict) else None
    stream_codes = {"overloaded_error": 529, "rate_limit_error": 429}
    return stream_codes.get(kind) or getattr(e, "status_code", None)


def _is_dropped_stream(e: Exception) -> bool:
    """True for a connection lost while a stream is read."""
    # the SDK does not wrap these, matched by name for httpx2 and httpx
    return any(c.__name__ == "TransportError" for c in type(e).__mro__)


def _call_claude(
    model_name: str, prompt: str, settings: dict
) -> tuple[str, list[dict]]:
    """Call Claude, retrying transient errors and timeouts."""
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]).with_options(
        timeout=API_TIMEOUT_S,
        max_retries=0,  # retries only in the loop below
    )
    request = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        **settings,
    }
    usage = []  # every response, also retried empty ones
    attempt = 0
    while True:
        attempt += 1
        try:
            if settings["max_tokens"] > MAX_OUTPUT_TOKENS:
                # long answers must be streamed
                with client.messages.stream(**request) as stream:
                    message = stream.get_final_message()
            else:
                message = client.messages.create(**request)
            usage.append(
                _usage(
                    message.usage.input_tokens,
                    message.usage.output_tokens,
                    message.stop_reason,
                )
            )
            text = next((b.text for b in message.content if b.type == "text"), None)
            if text is None:
                raise EmptyResponse(
                    f"no text block (stop_reason={message.stop_reason},"
                    f" blocks={[b.type for b in message.content]})"
                )
            return text, usage
        except Exception as e:
            if attempt == 5:
                raise
            code = _status_code(e)
            if (
                code not in (429, 503, 529)
                and not isinstance(
                    e,
                    (
                        anthropic.APIConnectionError,  # includes APITimeoutError
                        EmptyResponse,  # a retry usually returns code
                    ),
                )
                and not _is_dropped_stream(e)
            ):
                raise
            wait = 30 * attempt
            print(f"  [{code or type(e).__name__}] retrying in {wait}s...")
            time.sleep(wait)


def call_model(
    model_name: str, prompt: str, settings: dict | None = None
) -> tuple[str, list[dict]]:
    """Answer text and usage of every response, from the right provider."""
    if model_name.startswith("gemini"):
        return _call_gemini(model_name, prompt)
    if model_name.startswith("claude"):
        return _call_claude(model_name, prompt, settings or claude_settings(model_name))
    raise ValueError(f"Unknown model: {model_name}")


# most to least severe
_OUTCOME_PRIORITY = [
    "COMPILE_FAIL",
    "INSTRUMENT_FAIL",
    "NO_TIMING",
    "TSAN_RACE",
    "TSAN_TIMEOUT",
    "OOM",
    "TIMEOUT",
    "SKIPPED",
    "MISMATCH",
    "SLOWER",
    "OK",
]


def speedup_of(entry: dict) -> float | None:
    """Sequential traversal time over the scored parallel time."""
    scored = entry["parallel_scored_ms"]
    if scored is None:
        return None
    return entry["sequential_ms"] / scored if scored > 0 else float("inf")


def compute_outcome(entry: dict) -> str:
    """Classify one graph's result as OK or its worst failure."""
    if not entry["compile_ok"]:
        return "COMPILE_FAIL"
    if not entry["instrument_ok"]:
        return "INSTRUMENT_FAIL"
    if entry.get("skipped") in ("earlier_timeout", "earlier_oom"):
        return "SKIPPED"
    # before the race check, a sanitizer OOM abort also prints "ThreadSanitizer"
    if entry.get("oom"):
        return "OOM"
    if "ThreadSanitizer" in entry["tsan_stderr"]:
        return "TSAN_RACE"
    if entry["tsan_timed_out"]:
        return "TSAN_TIMEOUT"
    if entry["timed_out"]:
        return "TIMEOUT"
    if not entry["output_matches"]:
        return "MISMATCH"
    if entry["mode"] == "full":
        speedup = speedup_of(entry)
        if speedup is None:
            # matched but printed no BENCH_MS line
            return "NO_TIMING"
        if speedup < entry["speedup_threshold"]:
            return "SLOWER"
    return "OK"


def dominant_failure(evaluation: dict) -> str:
    """Pick the most severe outcome across graphs."""
    outcomes = {e["outcome"] for e in evaluation.values()}
    for outcome in _OUTCOME_PRIORITY:
        if outcome in outcomes:
            return outcome
    return "OK"


def iteration_rank(evaluation: dict) -> tuple[int, float]:
    """Sort key for the best iteration, lower is better."""
    severity = _OUTCOME_PRIORITY.index(dominant_failure(evaluation))
    total_ms = sum(
        e["parallel_scored_ms"]
        if e["parallel_scored_ms"] is not None and not e["timed_out"]
        else float("inf")
        for e in evaluation.values()
        if e["mode"] == "full"
    )
    return (-severity, total_ms)


def extract_cpp(text: str) -> str:
    """Extract the C++ code block from a model response."""
    start = text.find("```cpp")
    if start == -1:
        return text
    start += len("```cpp")
    end = text.find("```", start)
    if end == -1:
        return text[start:].strip()
    return text[start:end].strip()


def compile_cpp(source_path: Path, out_path: Path, tsan: bool) -> tuple[bool, str]:
    """Compile with g++, optionally under ThreadSanitizer."""
    flags = ["-std=c++17", "-O2", "-pthread"]
    if tsan:
        flags += ["-g", "-fsanitize=thread"]
    result = subprocess.run(
        ["g++"] + flags + [str(source_path), "-o", str(out_path)],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0, result.stderr


# stderr fragments of a process that ran out of memory
_OOM_SIGNATURES = (
    "std::bad_alloc",
    "bad_array_new_length",
    "cannot allocate memory",
    "out of memory",
    "hard rss limit exhausted",  # sanitizer resident-set cap
    "exceeds maximum supported size",  # sanitizer single-allocation cap
    "failed to allocate",  # sanitizer could not map its shadow memory
    "allocator is terminating the process",
)


def _looks_like_oom(returncode: int, stderr: str) -> bool:
    """True when a child died because it ran out of memory."""
    if returncode == 0:
        return False
    if returncode == -9:  # SIGKILL from the kernel OOM killer
        return True
    low = stderr.lower()
    return any(sig in low for sig in _OOM_SIGNATURES)


def _limit_address_space() -> None:
    """Cap the child process at MEMORY_LIMIT_GB of address space."""
    limit = MEMORY_LIMIT_GB * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def run_binary(
    binary: Path,
    input_file: Path,
    timeout_s: int,
    tsan: bool = False,
    threads: int | None = None,
) -> tuple[str, str, float, bool, bool]:
    """Run a binary on an input file, timed and capped at MEMORY_LIMIT_GB.

    A TSan binary reserves terabytes for shadow memory and fails under RLIMIT_AS,
    so it is capped by the sanitizer's own limits.
    Returns (stdout, stderr, duration_ms, timed_out, out_of_memory).
    """
    env = {k: v for k, v in os.environ.items() if k != THREADS_ENV}
    if threads is not None:
        env[THREADS_ENV] = str(threads)
    preexec = None
    if tsan:
        env["TSAN_OPTIONS"] = (
            f"max_allocation_size_mb={MEMORY_LIMIT_GB * 1024 // 2}"
            f":hard_rss_limit_mb={MEMORY_LIMIT_GB * 1024}"
        )
    elif resource is not None:
        preexec = _limit_address_space

    try:
        with open(input_file) as f:
            t0 = time.perf_counter()
            result = subprocess.run(
                [str(binary)],
                stdin=f,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
                preexec_fn=preexec,
            )
        duration_ms = (time.perf_counter() - t0) * 1000
        oom = _looks_like_oom(result.returncode, result.stderr)
        return result.stdout, result.stderr, duration_ms, False, oom
    except subprocess.TimeoutExpired:
        return "", "", float(timeout_s * 1000), True, False


def parse_bench_ms(stderr: str, tag: str = "BENCH_MS") -> float | None:
    """Extract a timing value printed by an instrumented binary."""
    for line in stderr.splitlines():
        if line.startswith(tag + " "):
            try:
                return float(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


BENCH_TAGS = ("BENCH_MS", "BENCH_PRINT_MS")
_STDOUT_RE = re.compile(
    r"\bcout\s*(<<|\.\s*(write|put)\s*\()"
    r"|\b(printf|puts|putchar)\s*\("
    r"|\b(fputs|fwrite|fprintf|fputc)\s*\([^;]*\bstdout\b"
)


def stdout_before_marker(source: str) -> bool:
    """True if the source writes to stdout before the output marker."""
    lines = source.splitlines()
    marker = next((i for i, l in enumerate(lines) if l.strip() == OUTPUT_MARKER), None)
    if marker is None:
        return False
    prefix = "\n".join(lines[:marker])
    prefix = re.sub(r"/\*.*?\*/", " ", prefix, flags=re.S)
    prefix = re.sub(r"//[^\n]*", "", prefix)
    return _STDOUT_RE.search(prefix) is not None


def median_or_none(values: list) -> float | None:
    """Median of the timings, None if the list is empty or a value is missing."""
    if not values or any(v is None for v in values):
        return None
    return float(statistics.median(values))


def parse_pair(line: str) -> tuple[int, int] | None:
    """One output line as (vertex, distance), None if it is not two integers."""
    try:
        vertex, distance = map(int, line.split())
    except ValueError:
        return None
    return vertex, distance


def reference_distances(stdout: str) -> dict[int, int]:
    """{vertex: distance} from the sequential reference output."""
    return dict(parse_pair(line) for line in stdout.splitlines())


def compare_output(expected: dict[int, int], stdout: str) -> dict:
    """Compare printed (vertex, distance) lines with the reference in any order.

    extra counts unreadable, unreachable and repeated lines, repeats also in duplicates.
    """
    lines = stdout.splitlines()
    printed: dict[int, int] = {}
    extra, wrong = [], []
    duplicates = 0
    for line in lines:
        pair = parse_pair(line)
        if pair is None or pair[0] not in expected:
            extra.append(line)
        elif pair[0] in printed:
            extra.append(line)
            duplicates += 1
        else:
            vertex, distance = pair
            printed[vertex] = distance
            if distance != expected[vertex]:
                wrong.append((vertex, distance, expected[vertex]))
    missing = sorted(v for v in expected if v not in printed)
    return {
        "expected": len(expected),
        "received": len(lines),
        "missing": len(missing),
        "extra": len(extra),
        "duplicates": duplicates,
        "wrong_distance": len(wrong),
        "missing_sample": missing[:5],
        "extra_sample": extra[:5],
        "wrong_distance_sample": sorted(wrong)[:5],
    }


def timed_runs(
    binary: Path, inp: Path, expected: dict[int, int], threads: int | None = None
) -> dict:
    """PAR_REPS timed runs on one graph."""
    runs = {
        "parallel_ms_runs": [],
        "print_ms_runs": [],
        "timed_out": False,
        "oom": False,
        "matches": True,
        "diff": None,
    }
    for _ in range(PAR_REPS):
        out, err, _, timed_out, oom = run_binary(
            binary, inp, TIMEOUT_S, threads=threads
        )
        if oom or timed_out:
            runs["oom"], runs["timed_out"] = oom, timed_out
            break
        runs["parallel_ms_runs"].append(parse_bench_ms(err))
        runs["print_ms_runs"].append(parse_bench_ms(err, "BENCH_PRINT_MS"))
        if runs["matches"]:
            diff = compare_output(expected, out)
            runs["diff"] = diff
            runs["matches"] = not (
                diff["missing"] or diff["extra"] or diff["wrong_distance"]
            )
    return runs


def thread_run(
    binary: Path,
    inp: Path,
    expected: dict[int, int],
    threads: int,
    seq_ms: float,
    seq_print_ms: float,
) -> dict:
    """Timed runs with THREADS_ENV set, only reported."""
    runs = timed_runs(binary, inp, expected, threads)
    finished = not (runs["timed_out"] or runs["oom"])
    par = median_or_none(runs["parallel_ms_runs"]) if finished else None
    prints = median_or_none(runs["print_ms_runs"]) if finished else None
    scored = None
    if par is not None and prints is not None:
        scored = par + max(0.0, prints - seq_print_ms)
    return {
        "threads": threads,
        "parallel_ms": par,
        "print_ms": prints,
        "parallel_scored_ms": scored,
        "speedup": seq_ms / scored if scored else None,
        "output_matches": runs["matches"] and finished,
        "timed_out": runs["timed_out"],
        "oom": runs["oom"],
        "parallel_ms_runs": runs["parallel_ms_runs"],
        "print_ms_runs": runs["print_ms_runs"],
    }


def thread_run_text(t: dict) -> str:
    """Feedback for one thread count."""
    if t.get("skipped"):
        status = "not run after a timeout or memory kill on an earlier graph"
    elif t["timed_out"]:
        status = f"exceeded the {TIMEOUT_S} s time limit"
    elif t["oom"]:
        status = f"exceeded the {MEMORY_LIMIT_GB} GB memory limit"
    elif not t["output_matches"]:
        status = "wrong output"
    elif t["speedup"] is None:
        status = "no timing line"
    else:
        status = f"{t['speedup']:.2f}x"
    return f"{t['threads']} threads {status}"


def measure_sequential(
    sequential_binary: Path, inputs: list[Path]
) -> dict[str, tuple[str, float, float, dict]]:
    """SEQ_REPS runs of the instrumented sequential binary per input.

    Returns {name: (stdout, median traversal ms, median print ms, raw runs)}.
    """
    data = {}
    for inp in inputs:
        stdout = ""
        traversal, prints = [], []
        for rep in range(SEQ_REPS):
            out, stderr, _, _, _ = run_binary(sequential_binary, inp, TIMEOUT_S)
            if rep == 0:
                stdout = out
            traversal.append(parse_bench_ms(stderr))
            prints.append(parse_bench_ms(stderr, "BENCH_PRINT_MS"))
        runs = {"traversal": traversal, "print": prints}
        data[inp.name] = (
            stdout,
            median_or_none(traversal),
            median_or_none(prints),
            runs,
        )
    return data


def measure_baseline(
    sequential_binary: Path, inputs: list[Path]
) -> dict[str, tuple[str, float, float, dict]]:
    """measure_sequential with one retry, raises if a timer line is still missing."""
    for _ in range(2):
        seq_data = measure_sequential(sequential_binary, inputs)
        if all(
            ms is not None and print_ms is not None
            for _, ms, print_ms, _ in seq_data.values()
        ):
            return seq_data
    raise RuntimeError(
        "Failed to read BENCH_MS/BENCH_PRINT_MS from the sequential baseline"
    )


def baseline_record(seq_data: dict[str, tuple[str, float, float, dict]]) -> dict:
    """Baseline medians and raw runs for JSON, without stdout."""
    return {
        name: {"traversal_ms": ms, "print_ms": print_ms, **runs}
        for name, (_, ms, print_ms, runs) in seq_data.items()
    }


def baseline_summary(seq_data: dict[str, tuple[str, float, float, dict]]) -> str:
    """One-line console summary of a baseline measurement."""
    return ", ".join(
        f"{name.removesuffix('.txt')} {ms:.1f} ms"
        for name, (_, ms, _, _) in seq_data.items()
    )


def evaluate(
    parallel_cpp_source: str,
    seq_data: dict[str, tuple[str, float, float, dict]],
    inputs: list[Path],
    thread_counts: list[int] | None = None,
) -> dict:
    """Compile a generated program and check it on every graph."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    parallel_src = TMP_DIR / "parallel.cpp"
    parallel_src.write_text(parallel_cpp_source)

    parallel_tsan = TMP_DIR / "parallel_tsan"
    parallel_bin = TMP_DIR / "parallel"

    compile_ok, compile_stderr = compile_cpp(parallel_src, parallel_tsan, tsan=True)

    instrument_ok = False
    instrument_error = ""
    instrument_stderr = ""
    if compile_ok:
        if any(tag in parallel_cpp_source for tag in BENCH_TAGS):
            instrument_error = "bench_string_in_source"
        elif stdout_before_marker(parallel_cpp_source):
            instrument_error = "stdout_before_marker"
        else:
            try:
                instrumented_source = instrument(parallel_cpp_source)
            except Exception:
                instrument_error = "pattern_mismatch"
            else:
                instr_src = TMP_DIR / "parallel_instr.cpp"
                instr_src.write_text(instrumented_source)
                instrument_ok, instrument_stderr = compile_cpp(
                    instr_src, parallel_bin, tsan=False
                )
                if not instrument_ok:
                    instrument_error = "instrumented_compile_fail"

    results = {}
    # after a timeout or OOM kill the remaining graphs are not run
    abort_seen = False
    abort_reason = ""
    stalled = set()  # thread counts that timed out or ran out of memory
    for inp in inputs:
        name = inp.name
        seq_stdout, seq_ms, seq_print_ms, _ = seq_data[name]

        entry: dict = {
            "mode": INPUT_MODES[name],
            "speedup_threshold": SPEEDUP_THRESHOLDS.get(name),
            "compile_ok": compile_ok,
            "compile_stderr": compile_stderr,
            "instrument_ok": instrument_ok,
            "instrument_error": instrument_error,
            "instrument_stderr": instrument_stderr,
            "tsan_clean": False,
            "tsan_stderr": "",
            "tsan_timed_out": False,
            "output_matches": False,
            "timed_out": False,
            "parallel_ms": None,
            "sequential_ms": seq_ms,
            "print_ms": None,
            "sequential_print_ms": seq_print_ms,
            "print_excess_ms": None,
            "parallel_scored_ms": None,
            "parallel_ms_runs": [],
            "print_ms_runs": [],
            # tsan_timeout or tsan_oom: TSan run failed, timed runs skipped
            # earlier_timeout or earlier_oom: an earlier graph failed, not run
            "skipped": None,
            # tsan_run or timed_run: the run that exceeded MEMORY_LIMIT_GB
            "oom": None,
        }

        if abort_seen:
            entry["skipped"] = (
                "earlier_oom" if abort_reason == "oom" else "earlier_timeout"
            )
        elif compile_ok:
            _, tsan_stderr, _, tsan_timed_out, tsan_oom = run_binary(
                parallel_tsan, inp, TIMEOUT_S, tsan=True
            )
            entry["tsan_clean"] = (
                "ThreadSanitizer" not in tsan_stderr
                and not tsan_timed_out
                and not tsan_oom
            )
            entry["tsan_stderr"] = tsan_stderr
            entry["tsan_timed_out"] = tsan_timed_out
            if tsan_oom:
                entry["oom"] = "tsan_run"
                entry["skipped"] = "tsan_oom"
                abort_seen, abort_reason = True, "oom"
            elif tsan_timed_out:
                entry["skipped"] = "tsan_timeout"
                abort_seen, abort_reason = True, "timeout"

        if instrument_ok and entry["skipped"] is None:
            expected = reference_distances(seq_stdout)
            runs = timed_runs(parallel_bin, inp, expected)
            timed_out = runs["timed_out"]
            entry["parallel_ms_runs"] = runs["parallel_ms_runs"]
            entry["print_ms_runs"] = runs["print_ms_runs"]
            entry["timed_out"] = timed_out
            if runs["oom"]:
                entry["oom"] = "timed_run"
                abort_seen, abort_reason = True, "oom"
            elif timed_out:
                abort_seen, abort_reason = True, "timeout"
            entry["output_matches"] = (
                runs["matches"] and not timed_out and not entry["oom"]
            )
            if timed_out:
                entry["parallel_ms"] = float(TIMEOUT_S * 1000)
                entry["print_excess_ms"] = 0.0
            elif entry["oom"]:
                pass  # no median of a run that never finished
            else:
                entry["parallel_ms"] = median_or_none(entry["parallel_ms_runs"])
                entry["print_ms"] = median_or_none(entry["print_ms_runs"])
                if entry["print_ms"] is not None:
                    entry["print_excess_ms"] = max(
                        0.0, entry["print_ms"] - seq_print_ms
                    )
            if (
                entry["parallel_ms"] is not None
                and entry["print_excess_ms"] is not None
            ):
                entry["parallel_scored_ms"] = (
                    entry["parallel_ms"] + entry["print_excess_ms"]
                )
            if not entry["output_matches"] and not timed_out and not entry["oom"]:
                entry["output_diff"] = runs["diff"]
            if thread_counts is not None:
                entry["thread_runs"] = []
                if (
                    entry["mode"] == "full"
                    and entry["parallel_scored_ms"] is not None
                    and not timed_out
                ):
                    for k in thread_counts:
                        if k in stalled:
                            entry["thread_runs"].append({"threads": k, "skipped": True})
                            continue
                        t = thread_run(
                            parallel_bin, inp, expected, k, seq_ms, seq_print_ms
                        )
                        entry["thread_runs"].append(t)
                        if t["timed_out"] or t["oom"]:
                            stalled.add(k)

        entry["outcome"] = compute_outcome(entry)
        results[name] = entry

    return results


def graph_sizes(inputs: list[Path]) -> dict[str, tuple[int, int]]:
    """{file name: (N, M)} read from the first line of every input graph."""
    sizes = {}
    for inp in inputs:
        with open(inp) as f:
            n, m = f.readline().split()
        sizes[inp.name] = (int(n), int(m))
    return sizes


def hardware_threads() -> int:
    """CPUs this process may run on, honouring taskset."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def physical_cores() -> int | None:
    """Physical cores this process may use, None if unknown."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    cores = set()
    for cpu in os.sched_getaffinity(0):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            package = (topology / "physical_package_id").read_text()
            cores.add((package, (topology / "core_id").read_text()))
        except OSError:
            return None
    return len(cores)


def measure_thread_costs(counts: list[int]) -> dict[str, dict[int, float]]:
    """Compile and run THREAD_COSTS_CPP once."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    binary = TMP_DIR / "thread_costs"
    ok, err = compile_cpp(THREAD_COSTS_CPP, binary, tsan=False)
    if not ok:
        raise RuntimeError(f"{THREAD_COSTS_CPP} failed to compile:\n{err}")
    out = subprocess.run(
        [str(binary), *map(str, counts)],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout
    costs: dict[str, dict[int, float]] = {}
    for line in out.splitlines():
        kind, threads, us = line.split()
        costs.setdefault(kind, {})[int(threads)] = float(us)
    return costs


def _and_list(values: list) -> str:
    """Join as "4, 8 and 16"."""
    words = [str(v) for v in values]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def thread_costs_text(costs: dict[str, dict[int, float]]) -> str:
    """The Test setup line with the thread costs."""

    def row(kind: str) -> str:
        return ", ".join(f"{us:.2f}" for us in costs[kind].values())

    return (
        "- Thread costs measured on this machine at the start of the run, as medians in"
        f" microseconds for {_and_list(list(costs['spawn_join']))} threads."
        f" Creating and joining the threads: {row('spawn_join')}."
        f" One crossing of a barrier between levels: {row('spin_barrier')} with an atomic spin"
        f" barrier and {row('cv_barrier')} with a mutex and a condition variable."
    )


def test_setup_text(
    sizes: dict[str, tuple[int, int]],
    threads: int,
    cores: int | None = None,
    costs: dict[str, dict[int, float]] | None = None,
) -> str:
    """Test setup section of both prompts."""
    graphs = "; ".join(f"{name} N={n} M={m}" for name, (n, m) in sizes.items())
    on_cores = f" on {cores} physical cores" if cores else ""
    text = (
        f"- The test machine has {threads} hardware threads{on_cores} available to the program.\n"
        f"- The program is run on these graphs (N vertices, M undirected edges): {graphs}.\n"
        "- The program is compiled with g++ -std=c++17 -O2 -pthread. Features from C++20 or later"
        " (std::barrier, std::latch, std::counting_semaphore, std::jthread) are not available."
        " Include every header you use."
    )
    if costs:
        text += "\n" + thread_costs_text(costs)
    return text


def acceptance_criteria_text() -> str:
    """Acceptance criteria section, built from the thresholds."""
    full = [name for name, mode in INPUT_FILES if mode == "full"]
    correctness_only = [name for name, mode in INPUT_FILES if mode != "full"]
    speeds = ", ".join(
        f"at least {SPEEDUP_THRESHOLDS[name]:.2f}x on {name}" for name in full
    )
    if len(correctness_only) == 1:
        rest = f"{correctness_only[0]} is checked for correctness only"
    else:
        rest = f"{' and '.join(correctness_only)} are checked for correctness only"
    return (
        "Acceptance criteria, checked on every graph:\n"
        f"- No data races reported by ThreadSanitizer, and every run finishes within {TIMEOUT_S} s.\n"
        "- The printed (vertex, distance) pairs match the sequential program: every reachable vertex"
        " exactly once, with its distance from vertex 0.\n"
        "- Speedup over the sequential program, timed without the edge-reading loop:"
        f" {speeds}; {rest}."
    )


def requirements_text(input_line: str, thread_counts: list[int] | None = None) -> str:
    """Requirements list of both prompts."""
    rules = [
        input_line,
        '- Read all edges directly in main, inside a for loop containing "std::cin >> u >> v" written exactly like this, as the sequential implementation does. The harness leaves only this loop out of its timer, so do not replace it with your own input reader. Inside this loop only read the edges and add them to the graph.',
        "- Visit all vertices reachable from vertex 0 and find the distance of each one from vertex 0 (the number of edges on a shortest path). The output is one line per reachable vertex: the vertex and its distance separated by a space, as the sequential implementation prints them. Print every reachable vertex exactly once and no other lines. Line order does not matter because the harness compares the set of (vertex, distance) pairs, not their sequence.",
        "- Do not write anything to stdout during the traversal. Collect the results and print them at the end. Put a line containing only // OUTPUT immediately before the section that prints the pairs. If main has an early exit, the marker before the final printing section is the one that counts. The marker is a C++ comment; the program must not print it.",
        '- The harness measures time from the start of main to the "// OUTPUT" line. All traversal work, including finding the distances, must happen before it, and the section after it only prints. Everything in main except the edge-reading loop counts, and no threads may be started and no work done before main, for example in constructors of global objects.',
        '- End main with "return 0;" on a line of its own after the printing section. Every run on the test graphs must reach this line, so do not end the program with exit(), _exit() or abort(). The harness stops its output timer there.',
        '- Make main the last function in the file. Put the edge-reading for loop, the // OUTPUT line and the final "return 0;" directly in the body of main, not inside a nested block such as an if, a loop, a lambda or a pair of braces. No code that writes to stdout may come before the // OUTPUT line anywhere in the file, not even in a helper function that is only called after it.',
        '- Use "\\n" for line breaks in the output, not std::endl.',
        "- Use std::thread for parallelism. No OpenMP, no TBB.",
    ]
    if thread_counts is not None:
        rule = (
            f"- Read the number of threads from the environment variable {THREADS_ENV} when it is"
            " set, for example with std::getenv. It is the largest number of threads that may work"
            " on the traversal at the same time, counting the main thread if it takes part."
            f" When {THREADS_ENV} is not set, use a default that you choose for this machine and"
            f" these graphs. Only the runs without {THREADS_ENV} count for the acceptance criteria."
        )
        if thread_counts:
            rule += (
                f" The harness also runs the program with {THREADS_ENV} set to"
                f" {_and_list(thread_counts)} and reports those speedups."
            )
        rules.append(rule)
    rules.append(
        "- Return a single ```cpp code block with the complete program, no explanation."
    )
    return "\n".join(rules)


def build_initial_prompt(
    sequential_code: str, setup: str, thread_counts: list[int] | None = None
) -> str:
    """Build the first prompt asking for a parallel BFS."""
    criteria = acceptance_criteria_text()
    requirements = requirements_text(
        '- The program must read the graph from stdin in the same format: first line "N M" (vertex count and edge count), then M lines of "u v" (undirected edges).',
        thread_counts,
    )
    return f"""You are an expert C++ programmer. Parallelize the following BFS implementation using std::thread.

Test setup:
{setup}

{criteria}

Guidelines for parallel graph algorithms:
- Decide per level, at run time, how many threads to use for that level: process small frontiers on one thread with plain non-atomic operations, and scale the number of active threads with the frontier size instead of always using every hardware thread.
- Start a thread pool once and reuse it across levels; never create threads per level.
- On hot paths, prefer spinning on an atomic for short waits over condition variables; waking a sleeping thread costs tens of microseconds. Every spin loop must also check a shutdown flag so workers can exit when the pool is destroyed.
- Use one synchronization point per level in level-synchronous algorithms.
- Build the next frontier in place in a shared array by reserving blocks with an atomic counter, instead of merging per-thread buffers.
- Mark vertices as visited with an atomic compare-and-exchange on a per-vertex flag, not with a mutex.
- Partition the current frontier into contiguous blocks, one per thread, rather than handing out single vertices through a shared queue.

Requirements:
{requirements}

Sequential implementation:
```cpp
{sequential_code}
```"""


def describe_results(evaluation: dict) -> list[str]:
    """Feedback lines per graph for a program that compiled and was instrumented."""
    lines = []
    for name, r in evaluation.items():
        lines.append(f"Input: {name}")
        if r.get("skipped") in ("earlier_timeout", "earlier_oom"):
            reason = (
                f"exceeded the {MEMORY_LIMIT_GB} GB memory limit"
                if r["skipped"] == "earlier_oom"
                else "exceeded the time limit"
            )
            lines.append(f"  Not run: an earlier graph in this evaluation {reason}")
            continue
        lines.append(f"  TSan clean: {r['tsan_clean']}")
        if not r["tsan_clean"] and r["tsan_stderr"]:
            lines.append(f"  TSan output:\n{r['tsan_stderr'][:2000]}")
        if r.get("tsan_timed_out"):
            lines.append(
                f"  TSan run exceeded the {TIMEOUT_S} s time limit"
                " (possible deadlock or livelock, not a data race report)"
            )
        if r.get("oom") == "tsan_run":
            lines.append(
                f"  TSan run exceeded the {MEMORY_LIMIT_GB} GB memory limit and was killed"
                " (the sequential reference needs well under 1 GB on these graphs)"
            )
        if r.get("skipped") == "tsan_timeout":
            lines.append("  Timed run skipped because the TSan run did not finish")
        elif r.get("skipped") == "tsan_oom":
            lines.append("  Timed run skipped because the TSan run ran out of memory")
        elif r.get("oom") == "timed_run":
            lines.append(
                f"  Timed run exceeded the {MEMORY_LIMIT_GB} GB memory limit and was killed"
                " (the sequential reference needs well under 1 GB on these graphs),"
                " no output to compare"
            )
        elif r["timed_out"]:
            lines.append(
                f"  Timed run exceeded the {TIMEOUT_S} s time limit"
                " (possible deadlock or livelock), no output to compare"
            )
        else:
            lines.append(f"  Output matches sequential: {r['output_matches']}")
            diff = r.get("output_diff")
            if diff:
                lines.append(
                    f"  Expected {diff['expected']} lines, one per reachable vertex, got {diff['received']}."
                    f" Missing vertices: {diff['missing']}, extra lines: {diff['extra']}"
                    f" (repeated vertices among them: {diff['duplicates']}),"
                    f" wrong distances: {diff['wrong_distance']}"
                )
                if diff["missing_sample"]:
                    lines.append(
                        f"  Example missing vertices: {', '.join(map(str, diff['missing_sample']))}"
                    )
                if diff["extra_sample"]:
                    lines.append(
                        f"  Example extra lines: {', '.join(repr(x) for x in diff['extra_sample'])}"
                    )
                if diff["wrong_distance_sample"]:
                    examples = ", ".join(
                        f"vertex {v} has {d} instead of {e}"
                        for v, d, e in diff["wrong_distance_sample"]
                    )
                    lines.append(f"  Example wrong distances: {examples}")
            if r["parallel_ms"] is not None:
                lines.append(
                    f"  Measured time: parallel {r['parallel_ms']:.1f} ms,"
                    f" sequential {r['sequential_ms']:.1f} ms"
                )
                if r["print_excess_ms"]:
                    lines.append(
                        f"  Output section: parallel {r['print_ms']:.1f} ms,"
                        f" sequential {r['sequential_print_ms']:.1f} ms;"
                        f" the excess {r['print_excess_ms']:.1f} ms is added to the parallel time"
                    )
            if r["mode"] == "full":
                speedup = speedup_of(r)
                if speedup is None:
                    lines.append(
                        "  The output was correct but the run could not be timed: the harness"
                        " timing line never appeared. main must reach its own final"
                        ' "return 0;" after the printing section; do not call exit(),'
                        " _exit() or abort(), and do not return from main anywhere else."
                    )
                else:
                    lines.append(
                        f"  Speedup: {speedup:.2f}x (required: >= {r['speedup_threshold']:.2f}x)"
                    )
                    if speedup < r["speedup_threshold"]:
                        lines.append("  WARNING: below the required speedup threshold")
                if r.get("thread_runs"):
                    lines.append(
                        f"  Speedup with {THREADS_ENV} set (reported only, not scored): "
                        + ", ".join(thread_run_text(t) for t in r["thread_runs"])
                    )
    return lines


def has_abort(evaluation: dict) -> bool:
    """True if any graph hit the time limit or the memory limit."""
    return any(
        r["tsan_timed_out"] or r["timed_out"] or r.get("oom")
        for r in evaluation.values()
    )


def finished_everywhere(evaluation: dict) -> bool:
    """True if the program compiled, was instrumented and ran to completion on every graph."""
    first = next(iter(evaluation.values()))
    return bool(first["compile_ok"] and first["instrument_ok"]) and not has_abort(
        evaluation
    )


def build_refine_prompt(
    sequential_code: str,
    previous_parallel: str,
    evaluation: dict,
    setup: str,
    best: tuple[int, dict] | None = None,
    thread_counts: list[int] | None = None,
) -> str:
    """Build the retry prompt with evaluation feedback.

    best is an earlier finished (iteration, evaluation), given after a timeout.
    """
    lines = []
    first = next(iter(evaluation.values()))
    if not first["compile_ok"]:
        lines.append(f"Compile error:\n{first['compile_stderr']}")
    elif not first["instrument_ok"]:
        if first["instrument_error"] == "pattern_mismatch":
            lines.append(
                "The harness could not insert its timing code into the program."
                " Keep the structure of the sequential reference: read all edges in main"
                ' inside a for loop containing "std::cin >> u >> v", put a line containing'
                ' exactly "// OUTPUT" directly before the section that prints the result,'
                ' and end main with "return 0;".'
            )
        elif first["instrument_error"] == "stdout_before_marker":
            lines.append(
                'The program writes to stdout before the "// OUTPUT" marker.'
                " Nothing may be printed during the traversal; print only after that line."
            )
        elif first["instrument_error"] == "bench_string_in_source":
            lines.append(
                'The source must not contain the strings "BENCH_MS" or "BENCH_PRINT_MS";'
                " they are reserved for the harness timing output."
            )
        else:
            lines.append(
                "The program stopped compiling after the harness inserted its timing code."
                f" Compile error:\n{first['instrument_stderr']}"
            )
    else:
        lines.extend(describe_results(evaluation))
    if best is not None:
        best_iteration, best_evaluation = best
        lines.append("")
        lines.append(
            "This attempt did not finish within the time limit. An earlier version of this program"
            f" (attempt {best_iteration}) did run to completion on every graph, with these results:"
        )
        lines.extend(describe_results(best_evaluation))
    feedback = "\n".join(lines)
    criteria = acceptance_criteria_text()
    requirements = requirements_text(
        '- Read from stdin: first line "N M", then M lines "u v" (undirected edges).',
        thread_counts,
    )

    return f"""The following parallel BFS implementation has issues that need to be fixed.

Evaluation results:
{feedback}

Test setup:
{setup}

{criteria}

Requirements:
{requirements}

Sequential reference:
```cpp
{sequential_code}
```

Previous parallel attempt (fix this):
```cpp
{previous_parallel}
```"""


def compute_summary(all_trials: list[dict], models: list[str], num_trials: int) -> dict:
    """Aggregate trial results per model."""
    per_model = {}
    for model in models:
        trials = [t for t in all_trials if t["model"] == model]
        successes = [t for t in trials if t["success"]]
        failures = [t for t in trials if not t["success"]]

        iter_list = [t["iterations_used"] for t in successes]
        failure_counts: dict[str, int] = {}
        for t in failures:
            ft = t.get("failure_type")
            if ft:
                failure_counts[ft] = failure_counts.get(ft, 0) + 1

        per_model[model] = {
            "num_trials": len(trials),
            "successes": len(successes),
            "success_rate": round(100 * len(successes) / len(trials), 1)
            if trials
            else 0.0,
            "mean_iter_to_success": round(statistics.mean(iter_list), 2)
            if iter_list
            else None,
            "median_iter_to_success": float(statistics.median(iter_list))
            if iter_list
            else None,
            "failure_types": failure_counts,
        }

    return {
        "models": models,
        "num_trials_per_model": num_trials,
        "max_iterations": MAX_ITERATIONS,
        "per_model": per_model,
    }


def print_summary_table(summary: dict) -> None:
    """Print the summary as a text table."""
    col_w = max(len(m) for m in summary["per_model"]) + 2
    width = col_w + 56
    hdr = (
        f"{'Model':<{col_w}} {'n':>5} {'Success':>9} "
        f"{'Mean.it':>8} {'Med.iter':>9}  Failure types"
    )
    print(f"\n{'=' * width}")
    print("RESULTS SUMMARY")
    print(f"{'=' * width}")
    print(hdr)
    print("-" * width)
    for model, s in summary["per_model"].items():
        mean_s = (
            f"{s['mean_iter_to_success']:.2f}"
            if s["mean_iter_to_success"] is not None
            else "N/A"
        )
        median_s = (
            f"{s['median_iter_to_success']:.1f}"
            if s["median_iter_to_success"] is not None
            else "N/A"
        )
        ft_str = (
            ", ".join(
                f"{k}:{v}"
                for k, v in sorted(s["failure_types"].items(), key=lambda x: -x[1])
            )
            or "-"
        )
        print(
            f"{model:<{col_w}} {s['num_trials']:>5} {s['success_rate']:>8.1f}%"
            f" {mean_s:>8} {median_s:>9}  {ft_str}"
        )
    print(f"{'=' * width}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command line options."""
    parser = argparse.ArgumentParser(description="Run every trial for every model.")
    parser.add_argument(
        "graph_n",
        nargs="?",
        type=int,
        default=gen_graphs.DEFAULT_N,
        help="vertices per test graph",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODELS,
        metavar="MODEL",
        help=f"models to run (default: {' '.join(MODELS)})",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=NUM_TRIALS,
        help=f"trials per model (default: {NUM_TRIALS})",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="extended thinking for Claude models, with their largest output limit",
    )
    parser.add_argument(
        "--effort",
        choices=EFFORTS,
        help="effort of Claude models, also sent without --thinking (default: none"
        " without --thinking, each model's own with it)",
    )
    parser.add_argument(
        "--thread-env",
        action="store_true",
        help=f"programs read {THREADS_ENV} and are also timed at each --thread-counts value",
    )
    parser.add_argument(
        "--thread-counts",
        type=int,
        nargs="*",
        default=THREAD_COUNTS,
        metavar="K",
        help="thread counts for --thread-env and --thread-costs (default: 4 8 16)",
    )
    parser.add_argument(
        "--thread-costs",
        action="store_true",
        help="measure thread start-up and barrier costs once and add them to the test setup",
    )
    parser.add_argument(
        "--cores-info",
        action="store_true",
        help="add the number of physical cores to the test setup (on by default with --thread-env)",
    )
    parser.add_argument(
        "--no-cores-info",
        action="store_true",
        help="leave the number of physical cores out of the test setup with --thread-env",
    )
    args = parser.parse_args(argv)
    unknown = [
        m for m in args.models if m not in CLAUDE_MODELS and not m.startswith("gemini")
    ]
    if unknown:
        parser.error(f"unknown models: {' '.join(unknown)}")
    if args.trials < 1:
        parser.error("--trials must be positive")
    if any(k < 1 for k in args.thread_counts):
        parser.error("--thread-counts must be positive")
    if args.thread_costs and not args.thread_counts:
        parser.error("--thread-costs needs at least one thread count")
    if args.cores_info and args.no_cores_info:
        parser.error("--cores-info and --no-cores-info exclude each other")
    for m in args.models:
        if m in CLAUDE_MODELS:
            try:
                claude_settings(m, args.thinking, args.effort)
            except ValueError as e:
                parser.error(str(e))
    return args


def main() -> None:
    """Run all trials for every model and save results."""
    args = parse_args()
    models = args.models
    claude = {
        m: claude_settings(m, args.thinking, args.effort)
        for m in models
        if m.startswith("claude")
    }
    thread_counts = args.thread_counts if args.thread_env else None
    load_dotenv()
    required = {
        "GEMINI_API_KEY" if m.startswith("gemini") else "ANTHROPIC_API_KEY"
        for m in models
    }
    missing = sorted(k for k in required if not os.environ.get(k))
    if missing:
        print(f"Missing API key(s) in .env: {', '.join(missing)}")
        return

    graph_n = args.graph_n
    inputs_dir = gen_graphs.output_dir_for(graph_n)

    inputs_dir.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    for name, _ in INPUT_FILES:
        if not (inputs_dir / name).exists():
            gen_graphs.main(graph_n)
            break

    sequential_code = SEQUENTIAL_CPP.read_text()
    seq_bin = TMP_DIR / "sequential"
    seq_instr_src = TMP_DIR / "sequential_instr.cpp"
    seq_instr_src.write_text(instrument(sequential_code))
    ok, stderr = compile_cpp(seq_instr_src, seq_bin, tsan=False)
    if not ok:
        print(f"Failed to compile instrumented sequential reference: {stderr}")
        return

    inputs = [inputs_dir / name for name, _ in INPUT_FILES]
    hw_threads = hardware_threads()
    with_cores = args.cores_info or (args.thread_env and not args.no_cores_info)
    cores = physical_cores() if with_cores else None
    thread_costs = (
        measure_thread_costs(args.thread_counts) if args.thread_costs else None
    )
    setup = test_setup_text(graph_sizes(inputs), hw_threads, cores, thread_costs)
    print(f"Claude requests: {claude}")
    print(f"Test setup given to the models:\n{setup}")

    print(
        f"Start-up sequential baseline (median of {SEQ_REPS} runs per graph; re-measured before every iteration)..."
    )
    try:
        startup_baseline = measure_baseline(seq_bin, inputs)
    except RuntimeError as e:
        print(e)
        return
    for name, (_, ms, print_ms, runs) in startup_baseline.items():
        print(
            f"  {name}: traversal {ms:.1f} ms (runs {min(runs['traversal']):.1f}-{max(runs['traversal']):.1f}),"
            f" print {print_ms:.1f} ms"
        )

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_trials = []

    def save_results(label: str = "") -> Path:
        suffix = f"_{label}" if label else ""
        out_path = RUNS_DIR / f"{run_ts}{suffix}.json"
        out_path.write_text(
            json.dumps(
                {
                    "models": models,
                    "num_trials": args.trials,
                    "max_iterations": MAX_ITERATIONS,
                    "graph_n": graph_n,
                    "prompt_version": PROMPT_VERSION,
                    "hardware_threads": hw_threads,
                    "skip_after_timeout": True,
                    "memory_limit_gb": MEMORY_LIMIT_GB,
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "thinking": args.thinking,
                    "claude_settings": claude,
                    "thread_env": args.thread_env,
                    "cores_info": args.cores_info,
                    "no_cores_info": args.no_cores_info,
                    "thread_counts": thread_counts,
                    "physical_cores": cores,
                    "thread_costs_us": thread_costs,
                    "seq_reps": SEQ_REPS,
                    "par_reps": PAR_REPS,
                    "sequential_baseline_startup": baseline_record(startup_baseline),
                    "trials": all_trials,
                },
                indent=2,
            )
        )
        return out_path

    for model in models:
        print(f"\n{'#' * 50}")
        print(f"MODEL: {model}")
        print(f"{'#' * 50}")

        for trial in range(1, args.trials + 1):
            print(f"\n{'=' * 50}")
            print(f"TRIAL {trial}/{args.trials}  [{model}]")
            print(f"{'=' * 50}")

            history = []
            parallel_code = ""
            prompt = build_initial_prompt(sequential_code, setup, thread_counts)
            trial_success = False
            best_iteration = None
            best_rank = None
            best_outcome = None
            api_error = None

            for iteration in range(1, MAX_ITERATIONS + 1):
                print(f"\n=== Iteration {iteration} ===")

                try:
                    response, usage = call_model(model, prompt, claude.get(model))
                except Exception as e:
                    # retries exhausted, end the trial as API_ERROR and go on
                    api_error = f"{type(e).__name__}: {e}"
                    print(
                        f"  API error on trial {trial} iteration {iteration}: {api_error}"
                    )
                    break
                try:
                    seq_data = measure_baseline(seq_bin, inputs)
                except Exception as e:
                    print(f"  Error on trial {trial} iteration {iteration}: {e}")
                    if all_trials:
                        print(f"  Completed trials are saved in {save_results()}")
                    raise
                print(f"  baseline: {baseline_summary(seq_data)}")
                parallel_code = extract_cpp(response)
                evaluation = evaluate(parallel_code, seq_data, inputs, thread_counts)

                history.append(
                    {
                        "iteration": iteration,
                        "prompt": prompt,
                        "response": response,
                        "usage": usage,
                        "baseline": baseline_record(seq_data),
                        "evaluation": evaluation,
                    }
                )

                rank = iteration_rank(evaluation)
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_iteration = iteration
                    best_outcome = dominant_failure(evaluation)

                all_ok = all(r["outcome"] == "OK" for r in evaluation.values())

                for name, r in evaluation.items():
                    ok_str = "OK" if r["outcome"] == "OK" else "FAIL"
                    par_ms = (
                        f"{r['parallel_scored_ms']:.0f}ms"
                        if r["parallel_scored_ms"] is not None
                        else "N/A"
                    )
                    if r["skipped"]:
                        par_ms = "skipped"
                    if r["oom"]:
                        par_ms = "OOM"
                    if r["print_excess_ms"]:
                        par_ms += f"(+{r['print_excess_ms']:.0f} print)"
                    seq_ms = f"{r['sequential_ms']:.0f}ms"
                    print(
                        f"  {name}: {ok_str} | compile={r['compile_ok']} tsan={r['tsan_clean']} match={r['output_matches']} par={par_ms} seq={seq_ms}"
                    )
                    if r.get("thread_runs"):
                        runs_text = ", ".join(map(thread_run_text, r["thread_runs"]))
                        print(f"    {runs_text}")

                if all_ok:
                    print(
                        f"Trial {trial}: All checks passed in {iteration} iteration(s)."
                    )
                    trial_success = True
                    break

                if iteration < MAX_ITERATIONS:
                    best = None
                    if has_abort(evaluation) and best_iteration != iteration:
                        best_evaluation = history[best_iteration - 1]["evaluation"]
                        if finished_everywhere(best_evaluation):
                            best = (best_iteration, best_evaluation)
                    prompt = build_refine_prompt(
                        sequential_code,
                        parallel_code,
                        evaluation,
                        setup,
                        best,
                        thread_counts,
                    )

            if api_error is not None:
                print(
                    f"Trial {trial}: Aborted after an API error ({len(history)} iteration(s) kept)."
                )
            elif not trial_success:
                print(
                    f"Trial {trial}: Did not pass all checks within {MAX_ITERATIONS} iterations."
                )

            last_eval = history[-1]["evaluation"] if history else {}
            trial_record: dict = {
                "model": model,
                "trial": trial,
                "success": trial_success,
                "iterations_used": len(history),
                "history": history,
            }
            if not trial_success and last_eval:
                trial_record["failure_type"] = dominant_failure(last_eval)
            if api_error is not None:
                trial_record["failure_type"] = "API_ERROR"
                trial_record["api_error"] = api_error
            if not trial_success and best_iteration is not None:
                trial_record["best_iteration"] = best_iteration
                trial_record["best_outcome"] = best_outcome
            all_trials.append(trial_record)
            save_results()  # the run file holds every completed trial

    print(f"\n{'=' * 50}")
    print("TRIAL LOG")
    print(f"{'=' * 50}")
    for model in models:
        print(f"\n  {model}")
        for t in (x for x in all_trials if x["model"] == model):
            status = "PASS" if t["success"] else f"FAIL({t.get('failure_type', '?')})"
            print(f"    Trial {t['trial']:>2}: {status} - {t['iterations_used']} iter.")

    summary = compute_summary(all_trials, models, args.trials)
    print_summary_table(summary)

    out_path = save_results()
    print(f"\nResults  : {out_path}")

    summary_path = RUNS_DIR / f"{run_ts}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Summary  : {summary_path}")


if __name__ == "__main__":
    main()
