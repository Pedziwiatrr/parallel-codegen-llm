import random
import sys
from pathlib import Path

DEFAULT_N = 100000
BASE_DIR = Path("experiments/bfs")


def output_dir_for(n: int) -> Path:
    return BASE_DIR / ("inputs" if n == DEFAULT_N else f"inputs_{n}")


def write_graph(path: Path, n: int, edges: list[tuple[int, int]]) -> None:
    with open(path, "w") as f:
        f.write(f"{n} {len(edges)}\n")
        for u, v in edges:
            f.write(f"{u} {v}\n")


def gen_random(n: int, avg_degree: int, seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    edge_set: set[tuple[int, int]] = set()
    for u in range(n):
        for _ in range(avg_degree // 2):
            v = rng.randrange(n)
            if v != u and (u, v) not in edge_set and (v, u) not in edge_set:
                edge_set.add((u, v))
    return list(edge_set)


def gen_tree(n: int) -> list[tuple[int, int]]:
    return [((i - 1) // 2, i) for i in range(1, n)]


def gen_line(n: int) -> list[tuple[int, int]]:
    return [(i, i + 1) for i in range(n - 1)]


def gen_disconnected(n_first: int, n_total: int, avg_degree: int, seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    edge_set: set[tuple[int, int]] = set()
    for lo, hi in ((0, n_first), (n_first, n_total)):
        for u in range(lo, hi):
            for _ in range(avg_degree // 2):
                v = rng.randrange(lo, hi)
                if v != u and (u, v) not in edge_set and (v, u) not in edge_set:
                    edge_set.add((u, v))
    return list(edge_set)


def main(n: int = DEFAULT_N) -> None:
    out_dir = output_dir_for(n)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_graph(out_dir / "random.txt", n, gen_random(n, 16, 42))
    print("random.txt written")

    write_graph(out_dir / "tree.txt", n, gen_tree(n))
    print("tree.txt written")

    write_graph(out_dir / "line.txt", n, gen_line(n))
    print("line.txt written")

    write_graph(out_dir / "disconnected.txt", n, gen_disconnected(int(n * 0.3), n, 16, 42))
    print("disconnected.txt written")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_N)
