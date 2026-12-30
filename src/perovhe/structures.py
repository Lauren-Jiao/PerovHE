"""Explicit, periodic ABX3 substitution. All user-facing indices start at one."""

import csv
import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import lcm
from pathlib import Path

import numpy as np
import spglib
from ase.build import make_supercell
from ase.data import atomic_numbers
from ase.io import read, write
from scipy.optimize import linear_sum_assignment

from .util import atom_id, digest, path, safe, save, table

MULT = {"A": 1, "B": 1, "X": 3}


def load_structure(file):
    file = Path(file)
    if file.suffix.lower() == ".cif":
        from pymatgen.io.ase import AseAtomsAdaptor
        from pymatgen.io.cif import CifParser

        crystals = CifParser(str(file)).parse_structures(primitive=False)
        if len(crystals) != 1 or not crystals[0].is_ordered:
            raise ValueError("Select one crystal and explicitly order partial occupancies first")
        a = AseAtomsAdaptor.get_atoms(crystals[0])
    else:
        a = read(file, format="vasp")
    if not a.pbc.all() or not np.isfinite(a.positions).all() or a.get_volume() < 1e-6:
        raise ValueError("Invalid periodic structure")
    return a


def align(parent, other, tol=2e-4):
    """Unique atom correspondence without assuming POSCAR species order."""
    if len(parent) != len(other) or not np.allclose(
        parent.cell.cellpar(), other.cell.cellpar(), atol=tol, rtol=1e-7
    ):
        raise ValueError("Cell size/shape mismatch")
    df = parent.get_scaled_positions()[:, None] - other.get_scaled_positions()[None, :]
    d = np.linalg.norm((df - np.rint(df)) @ parent.cell.array, axis=2)
    if np.any(np.sum(d <= tol, axis=1) != 1):
        raise ValueError("Ambiguous or displaced sites. Supply an unrelaxed structure.")
    i, j = linear_sum_assignment(d)
    if np.max(d[i, j]) > tol:
        raise ValueError("Could not map structures")
    return j


def check(parent, other):
    if not np.array_equal(parent.numbers, other.numbers[align(parent, other)]):
        raise ValueError("Species changed during conversion")


def labels(a, sub):
    if set(sub) != set(MULT) or len(set(sub.values())) != 3 or len(a) % 5:
        raise ValueError("Specify distinct A/B/X host elements for a fully occupied ABX3")
    masks = {k: np.flatnonzero(np.array(a.get_chemical_symbols()) == el) for k, el in sub.items()}
    if any(len(masks[k]) != n * len(a) // 5 for k, n in MULT.items()):
        raise ValueError("Host stoichiometry does not match A:B:X=1:1:3")
    return masks


def symmetry(a):
    dat = spglib.get_symmetry_dataset(
        (a.cell.array, a.get_scaled_positions(), a.numbers), symprec=1e-4
    )
    if dat is None:
        raise ValueError("Invalid symmetry dataset")
    return dat


def sites(a):
    eq = symmetry(a).equivalent_atoms
    return [
        dict(index=i + 1, element=s, fx=x, fy=y, fz=z, equivalent_to=int(eq[i]) + 1)
        for i, (s, (x, y, z)) in enumerate(
            zip(a.get_chemical_symbols(), a.get_scaled_positions(), strict=True)
        )
    ]


def transform(a, spec, multiplier, cap):
    if spec is None or (isinstance(spec, str) and spec == "auto"):
        if multiplier * len(a) > cap:
            raise ValueError(
                f"Need expansion factor {multiplier}, {multiplier * len(a)} atoms > {cap}"
            )
        candidates = [
            (x, y, multiplier // x // y)
            for x in range(1, multiplier + 1)
            if multiplier % x == 0
            for y in range(1, multiplier // x + 1)
            if (multiplier // x) % y == 0
        ]
        spec = min(candidates, key=lambda n: np.ptp(a.cell.lengths() * n))
    mat = np.array(spec, dtype=float)
    if mat.shape == (3,):
        mat = np.diag(mat)
    if mat.shape != (3, 3) or not np.array_equal(mat, np.rint(mat)) or np.linalg.det(mat) < 0.99:
        raise ValueError("Expected a right-handed integer supercell matrix")
    if len(a) * round(np.linalg.det(mat)) > cap:
        raise ValueError("Supercell exceeds max_atoms")
    return a.copy() if np.array_equal(mat, np.eye(3)) else make_supercell(a, mat.astype(int))


def selector(parent, sub, part, original=None):
    frame = part.get("index_frame", "supercell")
    if frame not in {"input", "supercell"}:
        raise ValueError("index_frame must be input or supercell (one-based indices)")
    if frame == "input" and original is not None:
        site, mask = selector(original, sub, part)
        tiled = np.concatenate([mask + j for j in range(0, len(parent), len(original))])
        return site, tiled
    site = part.get("site") or next((k for k, v in sub.items() if v == part.get("host")), None)
    if site not in sub or part.get("host", sub[site]) != sub[site]:
        raise ValueError("Invalid site or host selector")
    mask = labels(parent, sub)[site]
    if part.get("equivalent_to") is not None:
        k = int(part["equivalent_to"]) - 1
        if k not in mask:
            raise ValueError("Equivalent site outside target sublattice")
        equiv = symmetry(parent).equivalent_atoms
        mask = mask[equiv[mask] == equiv[k]]
    if part.get("indices") is not None:
        req = [int(i) - 1 for i in part["indices"]]
        if len(set(req)) != len(req) or not set(req).issubset(mask):
            raise ValueError("Duplicate or ineligible site indices")
        mask = np.array(req, dtype=int)
    if not len(mask):
        raise ValueError("Empty selection")
    return site, mask


def fractions(part):
    if not part.get("fractions") or "basis" not in part:
        raise ValueError("Provide fractions and basis for every generated substitution")
    f = {k: Fraction(str(v)) for k, v in part["fractions"].items()}
    if (
        any(v < 0 or k not in atomic_numbers or k == "X" for k, v in f.items())
        or sum(f.values()) > 1
    ):
        raise ValueError("Invalid substitution fractions")
    if part.get("basis", "sublattice") not in {"sublattice", "selected"}:
        raise ValueError("basis must be selected or sublattice")
    return f


def equivalent_permutations(a, pools):
    from scipy.spatial import cKDTree

    xyz = a.get_scaled_positions() % 1
    tree = cKDTree(xyz, boxsize=1.0)
    sym = symmetry(a)
    for rot, t in zip(sym.rotations, sym.translations, strict=True):
        dist, perm = tree.query((xyz @ rot.T + t) % 1)
        if dist.max() < 1e-5 and all(set(perm[p]) == set(p) for p in pools):
            yield perm


@dataclass
class Sample:
    name: str
    parent: object
    atoms: object
    spec: dict
    sub: dict

    def __post_init__(self):
        self.occ = {}
        symbols = np.array(self.atoms.get_chemical_symbols())
        for k, m in labels(self.parent, self.sub).items():
            self.occ[k] = {str(el): int(sum(symbols[m] == el)) for el in sorted(set(symbols[m]))}
        self.composition_id = digest(
            {
                k: {el: str(Fraction(n, sum(d.values()))) for el, n in d.items()}
                for k, d in self.occ.items()
            }
        )[:16]
        self.configuration_id = atom_id(self.atoms)[:20]
        self.changed = [k for k, d in self.occ.items() if set(d) != {self.sub[k]}]
        self.weights = {}
        if len(self.changed) <= 1:
            site = self.changed[0] if self.changed else "B"
            self.weights = {
                el: n / sum(self.occ[site].values()) for el, n in self.occ[site].items()
            }

    def endpoint(self, el):
        a = self.parent.copy()
        k = self.changed[0] if self.changed else "B"
        a.numbers[labels(a, self.sub)[k]] = atomic_numbers[el]
        return a

    def describe(self):
        return {
            "id": self.name,
            "index_base": 1,
            "index_frame": "supercell",
            "actual_fractions": {
                k: {el: str(Fraction(n, sum(d.values()))) for el, n in d.items()}
                for k, d in self.occ.items()
            },
            "composition_id": self.composition_id,
            "configuration_id": self.configuration_id,
            "n_atoms": len(self.atoms),
            "n_fu": len(self.atoms) // 5,
            "sublattices": self.occ,
            "weights": self.weights,
            "source": self.spec,
        }


def plans(c):
    d = c["doping"]
    if d.get("plans_file"):
        if d.get("plans"):
            raise ValueError("Choose plans or plans_file")
        p = path(c, d["plans_file"])
        if p.suffix.lower() == ".csv":
            with p.open(encoding="utf-8-sig") as f:
                rows = []
                for rec in csv.DictReader(f):
                    row = {k: v for k, v in rec.items() if v != ""}
                    for k in (
                        "assign",
                        "fractions",
                        "indices",
                        "substitutions",
                        "mapping",
                        "variables",
                    ):
                        if k in row:
                            row[k] = json.loads(row[k])
                    rows.append(row)
                return rows
        import yaml

        from .util import UniqueLoader

        return yaml.load(p.read_text(encoding="utf8"), Loader=UniqueLoader)
    return d.get("plans") or []


SAMPLERS = {}


def register_sampler(name, make):
    SAMPLERS[name] = make


def charge(s, st):
    states = st.get("oxidation_states") or {}
    missing = set(s.atoms.get_chemical_symbols()) - states.keys()
    value = None if missing else sum(states[x] for x in s.atoms.get_chemical_symbols())
    s.spec.update(
        formal_charge=value,
        charge_check="unknown" if missing else ("neutral" if abs(value) < 1e-8 else "unbalanced"),
    )
    if st.get("require_neutral") and s.spec["charge_check"] != "neutral":
        raise ValueError("Formal charge unknown or unbalanced: " + s.name)
    return s


def generate_samples(c, a):
    seen = set()
    for sample in _generate(c, a):
        if sample.name in seen:
            raise ValueError("Configuration label collision: " + sample.name)
        seen.add(sample.name)
        yield charge(sample, c["structure"])


def _generate(c, a):
    d, st = c["doping"], c["structure"]
    sub = st["sublattices"]
    labels(a, sub)
    rows = plans(c)
    if not rows:
        raise ValueError("Missing doping.plans or plans_file")
    used = set()
    for row in rows:
        if not isinstance(row, dict) or not row.get("id"):
            raise ValueError("Missing plan id")
        if not isinstance(row.get("variables", {}), dict):
            raise TypeError("variables must be a mapping")
        name = safe(row["id"])
        if name in used:
            raise ValueError("Duplicate plan ID")
        used.add(name)
        cap = st.get("max_atoms") or 2000
        matrix = st.get("supercell", "auto")
        if row.get("path"):
            p = transform(a, matrix, 1, cap)
            imported = load_structure(path(c, row["path"]))
            j = align(p, imported)
            b = p.copy()
            b.numbers[:] = imported.numbers[j]
            rec = {str(i + 1): b[i].symbol for i in range(len(p)) if p[i].symbol != b[i].symbol}
            assignment = row.get("mapping")
            if isinstance(assignment, str):
                assignment = json.loads(assignment)
            if assignment and {str(k): v for k, v in assignment.items()} != rec:
                raise ValueError(f"{name}: site assignments differ from manifest")
            if row.get("site") or row.get("host"):
                kind, eligible = selector(p, sub, row, a)
                if any(int(k) - 1 not in eligible for k in rec):
                    raise ValueError("Imported substitution outside selector")
                given = fractions(row)
                den = len(eligible) if row.get("basis") == "selected" else len(labels(p, sub)[kind])
                if (
                    any(Counter(rec.values())[v] != den * q for v, q in given.items())
                    or set(rec.values()) - given.keys()
                ):
                    raise ValueError("Imported counts differ from target")
            if row.get("elements") and sorted(rec.values()) != sorted(row["elements"].split()):
                raise ValueError("Composition differs from manifest: " + name)
            yield Sample(
                name,
                p,
                b,
                dict(row, actual_mapping=rec, basis="sublattice", requested=1, generated=1),
                sub,
            )
            continue
        parts = row.get("substitutions", [row])
        if not parts:
            raise ValueError("Empty substitutions")
        factor = 1
        for part in parts:
            f = fractions(part)
            site = part.get("site") or next(
                (k for k, v in sub.items() if v == part.get("host")), None
            )
            if site not in sub:
                raise ValueError("Specify site, host or substitutions")
            n = len(labels(a, sub)[site])
            if part.get("basis") == "selected" and (
                part.get("indices") or part.get("equivalent_to")
            ):
                if part.get("index_frame") == "input":
                    n = len(selector(a, sub, part)[1])
                elif matrix == "auto":
                    n = len(selector(a, sub, part)[1])
                    if any((x * n).denominator != 1 for x in f.values()):
                        raise ValueError(
                            "Restricted supercell indices do not repeat. Use index_frame: input or set an explicit supercell."
                        )
            for x in f.values():
                factor = lcm(factor, (x * n).denominator)
        approx = bool(st.get("allow_approximation"))
        if matrix == "auto" and len(a) * factor > cap:
            m = cap // len(a)
            if not m:
                raise ValueError("max_atoms is below parent size")
            if not approx:
                near = []
                for piece in parts:
                    kind, ids = (
                        selector(a, sub, piece)
                        if piece.get("index_frame") == "input"
                        else selector(
                            a,
                            sub,
                            {
                                k: v
                                for k, v in piece.items()
                                if k not in {"indices", "equivalent_to"}
                            },
                        )
                    )
                    size = m * (
                        len(ids) if piece.get("basis") == "selected" else len(labels(a, sub)[kind])
                    )
                    for el, x in fractions(piece).items():
                        lower = int(x * size)
                        near.append(f"{el}: {lower}/{size} or {min(size, lower + 1)}/{size}")
                raise ValueError(
                    f"Need factor {factor} ({len(a) * factor} atoms). Nearby at factor {m}: "
                    + ", ".join(near)
                )
            factor = m
        p = transform(a, matrix, factor, cap)
        sets = []
        occupied = set()
        fixed = {}
        pools = []
        targets = []
        for part in parts:
            site, pool = selector(p, sub, part, a)
            if occupied.intersection(pool):
                raise ValueError("Overlapping substitution pools")
            occupied.update(pool)
            pools.append(pool)
            n = len(pool) if part.get("basis") == "selected" else len(labels(p, sub)[site])
            f = fractions(part)
            if sub[site] in f:
                raise ValueError("Leave host fraction implicit")
            counts = {}
            for el, x in f.items():
                raw = x * n
                if raw.denominator != 1 and not approx:
                    lo = int(raw)
                    raise ValueError(
                        f"{el}: need factor {raw.denominator}; nearby {lo}/{n}, {lo + 1}/{n}"
                    )
                counts[el] = round(raw)
            if approx and sum(counts.values()) > len(pool) and sum(f.values()) * n <= len(pool):
                while sum(counts.values()) > len(pool):
                    counts[max(f, key=lambda el: counts[el] - f[el] * n)] -= 1
            if sum(counts.values()) > len(pool):
                raise ValueError("Not enough eligible sites")
            targets.append(
                dict(
                    site=site,
                    basis=part["basis"],
                    denominator=n,
                    eligible=len(pool),
                    requested={k: str(x) for k, x in f.items()},
                    counts=counts,
                    approximated=any(counts[k] != n * x for k, x in f.items()),
                )
            )
            assignment = {int(k) - 1: v for k, v in (part.get("assign") or {}).items()}
            if len(assignment) != len(part.get("assign") or {}):
                raise ValueError("Duplicate assignment")
            if assignment:
                if part.get("index_frame") == "input":
                    if any(k < 0 or k >= len(a) for k in assignment):
                        raise ValueError("Invalid input site")
                    assignment = {
                        k + j: v for k, v in assignment.items() for j in range(0, len(p), len(a))
                    }
                if (
                    not set(assignment).issubset(pool)
                    or sub[site] in assignment.values()
                    or not set(assignment.values()).issubset(set(atomic_numbers) - {"X"})
                    or (f and Counter(assignment.values()) != Counter(counts))
                ):
                    raise ValueError("Invalid explicit assignments or count mismatch")
                fixed.update(assignment)
            elif f:
                sets.append((pool, counts))
            else:
                raise ValueError("Provide assign or fractions")
        mode = row.get("sampling") or d.get("sampling") or "random"
        if mode not in {"random", "explicit", *SAMPLERS} or (mode == "explicit" and sets):
            raise ValueError("Explicit mode requires assign. SQS is not installed.")
        num = int(row.get("n_configurations") or d.get("n_configurations") or 1)
        if (
            row.get("n_configurations", d.get("n_configurations")) == 0
            or (not sets and num != 1)
            or num < 1
        ):
            raise ValueError("Invalid number of configurations")
        if sets and d.get("symmetry_dedup", True) and num > 1:
            for symbol in set(fixed.values()):
                pools.append(np.asarray([i for i, el in fixed.items() if el == symbol]))
        seed = row.get("seed", d.get("seed"))
        if seed is None:
            seed = 0
        rng = np.random.default_rng(int(seed))
        perms = (
            list(equivalent_permutations(p, pools))
            if num > 1 and d.get("symmetry_dedup", True)
            else []
        )
        unique = set()
        made = []
        for trial in range(max(100, num * 50)):
            b = p.copy()
            for i, el in fixed.items():
                b[i].symbol = el
            for pool, cts in sets:
                indices = np.asarray(
                    SAMPLERS[mode](p.copy(), pool.copy(), cts.copy(), rng)
                    if mode in SAMPLERS
                    else rng.permutation(pool)
                )
                if sorted(indices) != sorted(pool):
                    raise ValueError("Sampler must permute eligible indices")
                start = 0
                for el, count in sorted(cts.items()):
                    b.numbers[indices[start : start + count]] = atomic_numbers[el]
                    start += count
            key = min((b.numbers[perm].tobytes() for perm in perms), default=b.numbers.tobytes())
            if key in unique:
                continue
            unique.add(key)
            sid = name if num == 1 else f"{name}-{len(unique):04d}"
            spec = dict(
                row,
                targets=targets,
                seed=int(seed),
                trial=trial + 1,
                symmetry_dedup=bool(perms),
                requested=num,
            )
            made.append(Sample(sid, p, b, spec, sub))
            if len(unique) == num:
                break
        for item in made:
            item.spec["generated"] = len(made)
            yield item
        if len(unique) < num:
            import warnings

            warnings.warn(
                f"{name}: {len(unique)}/{num} distinct samples after {trial + 1} trials",
                stacklevel=2,
            )


def export(a, folder, relaxed=False):
    folder.mkdir(parents=True, exist_ok=True)
    cif = folder / ("relaxed.cif" if relaxed else "initial.cif")
    vasp = folder / ("CONTCAR" if relaxed else "POSCAR")
    write(cif, a, format="cif", wrap=True)
    write(vasp, a, format="vasp", direct=True, sort=True, vasp5=True)
    check(a, read(cif, format="cif"))
    check(a, read(vasp, format="vasp"))


def export_sample(s, folder):
    export(s.atoms, folder)
    mapping = align(s.atoms, read(folder / "POSCAR", format="vasp"))
    table(
        folder / "site_map.csv",
        [
            dict(
                parent_index=i + 1,
                poscar_index=int(mapping[i]) + 1,
                before=s.parent[i].symbol,
                after=s.atoms[i].symbol,
                fx=x,
                fy=y,
                fz=z,
            )
            for i, (x, y, z) in enumerate(s.parent.get_scaled_positions())
        ],
    )
    write(folder / "ordered.traj", s.atoms)
    save(folder / "composition.json", s.describe())
