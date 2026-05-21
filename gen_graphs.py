import random
from pathlib import Path

OUTPUT_DIR = Path("experiments/bfs/inputs")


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


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    n = 100000

    write_graph(OUTPUT_DIR / "random.txt", n, gen_random(n, 16, 42))
    print("random.txt written")

    write_graph(OUTPUT_DIR / "tree.txt", n, gen_tree(n))
    print("tree.txt written")

    write_graph(OUTPUT_DIR / "line.txt", n, gen_line(n))
    print("line.txt written")


if __name__ == "__main__":
    main()
