import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def strip_bench(text: str) -> str:
    return "\n".join(
        l for l in text.splitlines() if not l.rstrip().endswith("// BENCH")
    ).strip() + "\n"


def main() -> None:
    failed = False
    for inst in sorted((HERE / "instrumented").glob("*.cpp")):
        if inst.name == "seq_reference.cpp":
            orig = ROOT / "experiments/bfs/sequential.cpp"
        else:
            orig = HERE / "extracted" / inst.name
        if strip_bench(inst.read_text()) == orig.read_text().strip() + "\n":
            print(f"OK   {inst.name}")
        else:
            print(f"FAIL {inst.name}: differs from {orig}")
            failed = True
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
