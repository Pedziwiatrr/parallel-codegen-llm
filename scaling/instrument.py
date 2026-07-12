import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC_DIR = HERE / "extracted"
OUT_DIR = HERE / "instrumented"
SEQ_SRC = ROOT / "experiments/bfs/sequential.cpp"

INCLUDES = [
    "#include <chrono>  // BENCH",
    "#include <cstdio>  // BENCH",
]
START_LINE = "    auto bench_t0 = std::chrono::steady_clock::now(); // BENCH"
STOP_LINES = [
    "    std::cout.flush(); // BENCH",
    "    std::fprintf(stderr, \"BENCH_MS %.3f\\n\", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bench_t0).count()); // BENCH",
]


def find_read_loop_end(lines: list[str]) -> int:
    cin_idx = next(i for i, l in enumerate(lines) if "std::cin >> u >> v" in l)
    for_idx = next(
        i for i in range(cin_idx, -1, -1) if re.search(r"\bfor\s*\(", lines[i])
    )
    depth = 0
    for i in range(for_idx, len(lines)):
        depth += lines[i].count("{") - lines[i].count("}")
        if depth == 0 and i > for_idx:
            return i
    raise ValueError("end of the edge-reading loop not found")


def instrument(text: str) -> str:
    lines = text.splitlines()

    last_include = max(i for i, l in enumerate(lines) if l.startswith("#include"))
    read_end = find_read_loop_end(lines)
    last_return = max(i for i, l in enumerate(lines) if l.strip() == "return 0;")
    assert last_include < read_end < last_return

    out = []
    for i, line in enumerate(lines):
        if i == last_return:
            out.extend(STOP_LINES)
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
        (OUT_DIR / name).write_text(instrument(src.read_text()))
        print(f"instrumented: {name}")


if __name__ == "__main__":
    main()
