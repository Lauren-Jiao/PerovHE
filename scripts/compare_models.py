"""Export a compact one-row-per-configuration table with both model IDs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def compare(folder):
    with (folder / "results.csv").open(encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f))
    groups = defaultdict(dict)
    for r in data:
        if r["status"] != "ok":
            continue
        k = (r["configuration_id"], r["condition_id"], r["scheme"], r["mode"])
        if r["model"] in groups[k]:
            raise ValueError(f"Duplicate result {k}")
        groups[k][r["model"]] = r
    rows = []
    for group in groups.values():
        if not {"mace", "chgnet"} <= group.keys():
            continue
        m, h = group["mace"], group["chgnet"]
        x = float(m["mix_meV_fu"])
        y = float(h["mix_meV_fu"])
        path = folder / "structures" / m["id"] / "site_map.csv"
        with path.open(encoding="utf-8-sig") as f:
            changes = [
                r["parent_index"] + "=" + r["after"]
                for r in csv.DictReader(f)
                if r["before"] != r["after"]
            ]
        rows.append(
            dict(
                id=m["id"],
                elements=m["elements"],
                sites=" ".join(changes),
                mace_meV_fu=x,
                chgnet_meV_fu=y,
                mace_minus_chgnet_meV_fu=x - y,
                opposite_sign=x * y < 0,
                mace_meV_atom=x / 5,
                chgnet_meV_atom=y / 5,
                mode=m["mode"],
                scheme=m["scheme"],
                weights=m["weights"],
                configuration_id=m["configuration_id"],
                composition_id=m["composition_id"],
                mace_calculation_id=m["calculation_id"],
                chgnet_calculation_id=h["calculation_id"],
            )
        )
    if not rows:
        raise ValueError("No paired results")
    with (folder / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(folder, len(rows), "pairs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    compare(ap.parse_args().folder)
