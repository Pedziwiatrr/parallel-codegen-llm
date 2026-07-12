import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from gen_graphs import gen_line, gen_random, gen_tree, write_graph

OUT_DIR = HERE / "graphs"
SIZES = [10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
AVG_DEGREE = 16
SEED = 42


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for n in SIZES:
        for topo, edges in [
            ("random", gen_random(n, AVG_DEGREE, SEED)),
            ("tree", gen_tree(n)),
            ("line", gen_line(n)),
        ]:
            path = OUT_DIR / f"{topo}_{n}.txt"
            write_graph(path, n, edges)
            print(f"{path.name}: {len(edges)} edges")


if __name__ == "__main__":
    main()
