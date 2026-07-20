import re

INCLUDES = [
    "#include <chrono>  // BENCH",
    "#include <cstdio>  // BENCH",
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
