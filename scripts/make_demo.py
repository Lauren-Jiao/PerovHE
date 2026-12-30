"""Build a small, ideal SrTiO3 input in the local run directory."""

import argparse
from pathlib import Path

from ase.io import write
from ase.spacegroup import crystal


def make_demo(output):
    atoms = crystal(
        ["Sr", "Ti", "O"],
        basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
        spacegroup=221,
        cellpar=[4.0, 4.0, 4.0, 90, 90, 90],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        write(stream, atoms, format="vasp", direct=True)
    return output


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "runs/demo/SrTiO3.vasp"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default)
    args = parser.parse_args()
    try:
        print(make_demo(args.output))
    except FileExistsError:
        parser.exit(1, f"{args.output} already exists. Keeping the existing file.\n")
