"""Endpoint construction and strain checks, independent of the force field."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import isclose

import numpy as np

from .structures import align, check, load_structure
from .util import atom_id, path


@dataclass
class Reference:
    key: str
    atoms: object
    phase: str
    source: str

    @property
    def rid(self):
        return atom_id(self.atoms)[:20]


def compatible_cell(a, b):
    """Accept exact supercells and rotations by comparing lattice metrics."""
    large, small = (a, b) if len(a) >= len(b) else (b, a)
    if len(large) % len(small):
        return False
    from pymatgen.core import Lattice

    u, v = Lattice(large.cell.array), Lattice(small.cell.array)
    if np.allclose(u.metric_tensor, v.metric_tensor, rtol=1e-6, atol=1e-6):
        return True
    if not isclose(large.get_volume() / small.get_volume(), len(large) / len(small), rel_tol=1e-6):
        return False
    return v.find_mapping(u, ltol=1e-6, atol=1e-4, skip_rotation_matrix=True) is not None


def counts(a):
    return Counter(a.get_chemical_symbols())


def build(c, samples):
    """Return unique reference structures, and weighted links for each sample."""
    spec = c["references"]
    mode = spec["scheme"]
    entries = {e.get("id") or e.get("element"): e for e in spec.get("entries", [])}
    items = {}
    links = {}
    cached = {}
    loaded = {}
    for s in samples:
        manual = mode == "manual"
        if len(s.changed) > 1 and not manual:
            links[s.name] = ({}, "ambiguous_reference")
            continue
        if manual:
            weights = {key: float(Fraction(str(e["weight"]))) for key, e in entries.items()}
            if not isclose(sum(weights.values()), 1, abs_tol=1e-9):
                raise ValueError("Manual weights must sum to one")
        else:
            weights = s.weights
        if (
            manual
            and len(s.changed) <= 1
            and (
                {k for k, w in weights.items() if w} != set(s.weights)
                or any(not isclose(weights[k], v, abs_tol=1e-10) for k, v in s.weights.items())
            )
        ):
            raise ValueError("Manual weights differ from counted occupancy. Use element keys.")
        if not manual:
            for key, e in entries.items():
                if e.get("weight") is not None and not isclose(
                    float(Fraction(str(e["weight"]))), weights.get(key, 0), abs_tol=1e-10
                ):
                    raise ValueError(key + ": supplied weight differs from counted occupancy")
        refs = {}
        for key, w in weights.items():
            if w == 0:
                continue
            e = entries.get(key)
            if mode != "full_substitution" and not e:
                refs[key] = (w, None)
                continue
            cachekey = (atom_id(s.parent), tuple(s.changed), key)
            if cachekey not in cached:
                if mode == "full_substitution":
                    ref = Reference(
                        key,
                        s.endpoint(key),
                        c["source"].get("phase") or "parent lattice",
                        "full_substitution",
                    )
                else:
                    p = path(c, e["path"])
                    if not p.is_file():
                        refs[key] = (w, None)
                        continue
                    if p not in loaded:
                        loaded[p] = load_structure(p)
                    a = loaded[p]
                    if len(a) % 5 or not len(a):
                        raise ValueError("Endpoint must be stoichiometric ABX3")
                    if c["calculation"]["mode"] != "relax_cell" and not compatible_cell(
                        s.parent, a
                    ):
                        raise ValueError(f"{key}: incompatible fixed-cell strain")
                    if not manual or len(s.changed) <= 1:
                        expected = s.endpoint(key)
                        if {el: n * len(a) for el, n in counts(expected).items()} != {
                            el: n * len(expected) for el, n in counts(a).items()
                        }:
                            raise ValueError(f"{key}: wrong full-substitution stoichiometry")
                        if len(a) == len(expected):
                            try:
                                j = align(expected, a)
                            except ValueError:
                                if e.get("require_matching_sites"):
                                    raise
                            else:
                                check(expected, a)
                                a = a[j]
                    ref = Reference(key, a, e["phase"], str(p))
                cached[cachekey] = ref
                items.setdefault(ref.rid, ref)
            refs[key] = (w, cached[cachekey])
        if manual and all(r for _, r in refs.values()):
            for el in set(counts(s.atoms)).union(*(counts(r.atoms) for _, r in refs.values())):
                if not isclose(
                    sum(w * counts(r.atoms)[el] / len(r.atoms) for w, r in refs.values()),
                    counts(s.atoms)[el] / len(s.atoms),
                    abs_tol=1e-9,
                ):
                    raise ValueError("Unbalanced manual reference: " + el)
        links[s.name] = (refs, "missing_reference" if any(not r for _, r in refs.values()) else "")
    return items, links
