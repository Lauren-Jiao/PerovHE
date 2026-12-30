"""Write one fixed-site plan for each unordered set of dopants."""

import argparse
from itertools import combinations
from pathlib import Path

import yaml
from ase.data import atomic_numbers

from perovhe import config


def plans(elements, sizes, indices, host):
    if len(set(elements)) != len(elements) or host in elements:
        raise ValueError("Use distinct dopants and exclude the host element")
    if not all(atomic_numbers.get(el) for el in elements):
        raise ValueError("Unknown chemical symbol")
    if not indices or min(indices) < 1 or len(set(indices)) != len(indices):
        raise ValueError("Use distinct, one-based supercell indices")
    if not sizes or len(set(sizes)) != len(sizes) or min(sizes) < 1:
        raise ValueError("Use distinct positive sizes")
    if max(sizes) > min(len(elements), len(indices)):
        raise ValueError("Not enough dopants or sites for the largest requested size")
    for k in sizes:
        for group in combinations(elements, k):
            selected = indices[:k]
            yield {
                "id": f"k{k}_" + "_".join(group),
                "site": "B",
                "index_frame": "supercell",
                "indices": selected,
                "basis": "selected",
                "fractions": dict.fromkeys(group, f"1/{k}"),
                "assign": dict(zip(selected, group, strict=True)),
                "variables": {"K": k},
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--elements", nargs="+", required=True)
    parser.add_argument("--sizes", nargs="+", type=int, required=True)
    parser.add_argument("--indices", nargs="+", type=int, required=True)
    args = parser.parse_args()
    c = config(args.study)
    host = c["structure"]["sublattices"]["B"]
    rows = list(plans(args.elements, args.sizes, args.indices, host))
    study = {k: v for k, v in c.items() if not k.startswith("_")}
    study["doping"] = {"sampling": "explicit", "plans": rows}
    target = c["_root"] / "combinations.yaml"
    with target.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(study, stream, sort_keys=False, allow_unicode=True)
    print(f"{len(rows)} plans written to {target}")


if __name__ == "__main__":
    main()
