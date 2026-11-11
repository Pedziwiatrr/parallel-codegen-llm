import re

INCLUDES = [
    "#include <chrono>  // BENCH",
    "#include <cstdio>  // BENCH",
]


def strip_comments(lines: list[str]) -> list[str]:
    """Blank out comments and string literals, one output line per input line.

    Anchors are searched in this copy so that a comment quoting an anchor (a model once wrote
    // ... literally contains "std::cin >> u >> v") cannot capture the search. Line count is
    preserved, so an index found here also addresses the original list.
    """
    out = []
    in_block = False
    for line in lines:
        kept = []
        i = 0
        while i < len(line):
            if in_block:
                end = line.find("*/", i)
                if end == -1:
                    break
                in_block = False
                i = end + 2
            elif line.startswith("//", i):
                break
            elif line.startswith("/*", i):
                in_block = True
                i += 2
            elif line[i] in "\"'":
                quote = line[i]
                i += 1
                while i < len(line) and line[i] != quote:
                    i += 2 if line[i] == "\\" else 1
                i += 1
            else:
                kept.append(line[i])
                i += 1
        out.append("".join(kept))
    return out


def find_read_loop_end(lines: list[str]) -> int:
    return find_read_loop(lines)[1]


def find_read_loop(lines: list[str]) -> tuple[int, int]:
    """First and last line of the edge-reading for loop."""
    code = strip_comments(lines)
    cin_idx = next(i for i, l in enumerate(code) if "std::cin >> u >> v" in l)
    for_idx = next(
        i for i in range(cin_idx, -1, -1) if re.search(r"\bfor\s*\(", code[i])
    )
    depth = 0
    for i in range(for_idx, len(code)):
        depth += code[i].count("{") - code[i].count("}")
        # braces that open and close on the for line end the loop on that line
        if depth == 0 and (i > for_idx or "{" in code[i]):
            return for_idx, i
    raise ValueError("end of the edge-reading loop not found")
