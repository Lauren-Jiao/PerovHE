"""Pure, unit-aware energy arithmetic, with explicit composition balance."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import fsum, isclose, isfinite
from numbers import Integral


@dataclass(frozen=True)
class Energy:
    total_eV: float
    n_fu: int
    n_atoms: int
    protocol: str
    counts: Mapping[str, int]

    def __post_init__(self):
        if (
            not all(
                isinstance(v, Integral) for v in [self.n_atoms, self.n_fu, *self.counts.values()]
            )
            or not isfinite(self.total_eV)
            or self.n_fu <= 0
            or self.n_atoms != 5 * self.n_fu
            or not self.protocol
            or sum(self.counts.values()) != self.n_atoms
            or any(v < 0 for v in self.counts.values())
        ):
            raise ValueError("Invalid energy, protocol or ABX3 stoichiometry")

    @property
    def eV_fu(self):
        return self.total_eV / self.n_fu

    @classmethod
    def from_per_atom(cls, eV_atom, n_fu, n_atoms, protocol, counts):
        return cls(eV_atom * n_atoms, n_fu, n_atoms, protocol, counts)


def mixing_energy(doped: Energy, references: Mapping[str, Energy], weights: Mapping[str, float]):
    """Normalize each cell once. Keys identify reference structures, not atoms."""
    if any(not isfinite(w) or w < 0 for w in weights.values()) or not isclose(
        fsum(weights.values()), 1.0, rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError("Weights must be non-negative and sum to one")
    active = {k: w for k, w in weights.items() if w}
    missing = set(active) - references.keys()
    if missing:
        raise ValueError("missing_reference: " + ",".join(sorted(missing)))
    elements = set(doped.counts)
    for k in active:
        r = references[k]
        if r.protocol != doped.protocol:
            raise ValueError(f"Mixed models or incompatible calculation protocols: {k}")
        elements.update(r.counts)
    for el in elements:
        amount = fsum(
            w * references[k].counts.get(el, 0) / references[k].n_fu for k, w in active.items()
        )
        if abs(amount - doped.counts.get(el, 0) / doped.n_fu) > 1e-8:
            raise ValueError(f"Unbalanced reference composition: {el}")
    terms = {k: w * references[k].eV_fu for k, w in active.items()}
    baseline = fsum(terms.values())
    delta = doped.eV_fu - baseline
    return {
        "mix_cell_eV": delta * doped.n_fu,
        "reference_cell_eV": baseline * doped.n_fu,
        "eV_fu": doped.eV_fu,
        "reference_eV_fu": baseline,
        "mix_eV_fu": delta,
        "mix_meV_fu": 1000 * delta,
        "mix_meV_atom": 1000 * delta * doped.n_fu / doped.n_atoms,
        "contributions_eV_fu": terms,
    }
