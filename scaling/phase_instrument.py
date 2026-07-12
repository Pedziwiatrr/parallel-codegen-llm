import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = HERE / "verify" / "phase_src"

TARGETS = {
    "seq_reference": (ROOT / "experiments/bfs/sequential.cpp", None),
    "sonnet_trial6_winner": (HERE / "extracted/sonnet_trial6_winner.cpp",
                             'for (int v : all_visited) std::cout'),
    "sonnet_trial10_winner": (HERE / "extracted/sonnet_trial10_winner.cpp",
                              'for (int node : all_visited) {'),
    "gemini_trial4_winner": (HERE / "extracted/gemini_trial4_winner.cpp",
                             'for (int node : overall_visited_for_output) {'),
    "gemini_trial6_winner": (HERE / "extracted/gemini_trial6_winner.cpp",
                             'for (int i = 0; i < N; ++i) {'),
}

INCLUDES = [
    "#include <chrono>  // BENCH",
    "#include <cstdio>  // BENCH",
]
T0 = "    auto ph_t0 = std::chrono::steady_clock::now(); // BENCH"
T1 = "    auto ph_t1 = std::chrono::steady_clock::now(); // BENCH"
T2 = "    auto ph_t2 = std::chrono::steady_clock::now(); // BENCH"
FLUSH = "    std::cout.flush(); // BENCH"
T3 = "    auto ph_t3 = std::chrono::steady_clock::now(); // BENCH"
MS = "std::chrono::duration<double, std::milli>"
REPORT_COMMON = [
    f'    std::fprintf(stderr, "PHASE_PARSE_MS %.3f\\n", {MS}(ph_t1 - ph_t0).count()); // BENCH',
    f'    std::fprintf(stderr, "PHASE_TOTAL_MS %.3f\\n", {MS}(ph_t3 - ph_t0).count()); // BENCH',
]
REPORT_SPLIT = [
    f'    std::fprintf(stderr, "PHASE_BFS_MS %.3f\\n", {MS}(ph_t2 - ph_t1).count()); // BENCH',
    f'    std::fprintf(stderr, "PHASE_PRINT_MS %.3f\\n", {MS}(ph_t3 - ph_t2).count()); // BENCH',
]
REPORT_COMBINED = [
    f'    std::fprintf(stderr, "PHASE_BFS_PRINT_MS %.3f\\n", {MS}(ph_t3 - ph_t1).count()); // BENCH',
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


def instrument(text: str, print_anchor: str | None) -> str:
    lines = text.splitlines()
    last_include = max(i for i, l in enumerate(lines) if l.startswith("#include"))
    main_idx = next(i for i, l in enumerate(lines) if l.strip() == "int main() {")
    read_end = find_read_loop_end(lines)
    last_return = max(i for i, l in enumerate(lines) if l.strip() == "return 0;")
    anchor_idx = None
    if print_anchor is not None:
        anchor_idx = max(i for i, l in enumerate(lines) if print_anchor in l)
        assert read_end < anchor_idx < last_return

    out = []
    for i, line in enumerate(lines):
        if i == anchor_idx:
            out.append(T2)
        if i == last_return:
            out.append(FLUSH)
            out.append(T3)
            out.extend(REPORT_COMMON)
            out.extend(REPORT_SPLIT if print_anchor is not None else REPORT_COMBINED)
        out.append(line)
        if i == last_include:
            out.extend(INCLUDES)
        if i == main_idx:
            out.append(T0)
        if i == read_end:
            out.append(T1)
    return "\n".join(out) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (src, anchor) in TARGETS.items():
        (OUT_DIR / f"{name}.cpp").write_text(instrument(src.read_text(), anchor))
        print(f"phase-instrumented: {name}.cpp")


if __name__ == "__main__":
    main()
