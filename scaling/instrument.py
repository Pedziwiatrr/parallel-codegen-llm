import re
import shutil
from pathlib import Path

from instrument_common import INCLUDES, find_read_loop, strip_comments

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC_DIR = HERE / "extracted"
OUT_DIR = HERE / "instrumented"
SEQ_SRC = ROOT / "experiments/bfs/sequential.cpp"

OUTPUT_MARKER = "// OUTPUT"
# BENCH_MS covers main from its first statement to the marker, minus the edge-reading loop
START_LINE = "    auto bench_t0 = std::chrono::steady_clock::now(); // BENCH"
READ_START_LINE = "    auto bench_r0 = std::chrono::steady_clock::now(); // BENCH"
READ_END_LINE = "    auto bench_r1 = std::chrono::steady_clock::now(); // BENCH"
STOP_LINES = [
    "    auto bench_t1 = std::chrono::steady_clock::now(); // BENCH",
    "    std::fprintf(stderr, \"BENCH_MS %.3f\\n\", std::chrono::duration<double, std::milli>((bench_t1 - bench_t0) - (bench_r1 - bench_r0)).count()); // BENCH",
]
END_LINES = [
    "    std::cout.flush(); // BENCH",
    "    std::fprintf(stderr, \"BENCH_PRINT_MS %.3f\\n\", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bench_t1).count()); // BENCH",
]


def instrument(text: str) -> str:
    lines = text.splitlines()
    code = strip_comments(lines)  # anchors other than the marker must not match inside a comment

    last_include = max(i for i, l in enumerate(code) if l.lstrip().startswith("#include"))
    main_line = next(i for i, l in enumerate(code) if re.search(r"\bint\s+main\s*\(", l))
    brace = next(i for i in range(main_line, len(code)) if "{" in code[i])
    # code after the brace on the same line must also be timed
    col = lines[brace].index("{", lines[brace].index("main") if brace == main_line else 0) + 1
    read_start, read_end = find_read_loop(lines)
    last_return = max(i for i, l in enumerate(code) if l.strip() == "return 0;")
    # A program may carry several markers, typically one on an early-exit path and one before the
    # real printing section. Take the last marker that precedes the final "return 0;".
    markers = [i for i, l in enumerate(lines) if l.strip() == OUTPUT_MARKER]
    if not markers:
        raise ValueError(f"no {OUTPUT_MARKER} marker found")
    candidates = [i for i in markers if read_end < i < last_return]
    if not candidates:
        raise ValueError(
            f"no {OUTPUT_MARKER} marker between the edge-reading loop and the final return"
        )
    marker = candidates[-1]
    assert last_include < brace < read_start <= read_end < marker < last_return

    out = []
    for i, line in enumerate(lines):
        if i == marker:
            out.extend(STOP_LINES)
        if i == last_return:
            out.extend(END_LINES)
        if i == read_start:
            out.append(READ_START_LINE)
        if i == brace:
            out += [line[:col], START_LINE] + ([line[col:]] if line[col:].strip() else [])
        else:
            out.append(line)
        if i == last_include:
            out.extend(INCLUDES)
        if i == read_end:
            out.append(READ_END_LINE)
    return "\n".join(out) + "\n"


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    sources = sorted(SRC_DIR.glob("*.cpp")) + [SEQ_SRC]
    for src in sources:
        name = "seq_reference.cpp" if src == SEQ_SRC else src.name
        try:
            (OUT_DIR / name).write_text(instrument(src.read_text()))
        except (ValueError, AssertionError, StopIteration) as e:
            print(f"SKIPPED {name}: {e}")
            continue
        print(f"instrumented: {name}")


if __name__ == "__main__":
    main()
