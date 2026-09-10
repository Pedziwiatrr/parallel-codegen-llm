import shutil
from pathlib import Path

from instrument_common import INCLUDES, find_read_loop_end, strip_comments

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC_DIR = HERE / "extracted"
OUT_DIR = HERE / "instrumented"
SEQ_SRC = ROOT / "experiments/bfs/sequential.cpp"

OUTPUT_MARKER = "// OUTPUT"
START_LINE = "    auto bench_t0 = std::chrono::steady_clock::now(); // BENCH"
STOP_LINES = [
    "    auto bench_t1 = std::chrono::steady_clock::now(); // BENCH",
    "    std::fprintf(stderr, \"BENCH_MS %.3f\\n\", std::chrono::duration<double, std::milli>(bench_t1 - bench_t0).count()); // BENCH",
]
END_LINES = [
    "    std::cout.flush(); // BENCH",
    "    std::fprintf(stderr, \"BENCH_PRINT_MS %.3f\\n\", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bench_t1).count()); // BENCH",
]


def instrument(text: str) -> str:
    lines = text.splitlines()
    code = strip_comments(lines)  # anchors other than the marker must not match inside a comment

    last_include = max(i for i, l in enumerate(code) if l.lstrip().startswith("#include"))
    read_end = find_read_loop_end(lines)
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
    assert last_include < read_end < marker < last_return

    out = []
    for i, line in enumerate(lines):
        if i == marker:
            out.extend(STOP_LINES)
        if i == last_return:
            out.extend(END_LINES)
        out.append(line)
        if i == last_include:
            out.extend(INCLUDES)
        if i == read_end:
            out.append(START_LINE)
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
