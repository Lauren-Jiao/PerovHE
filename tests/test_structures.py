import pytest
from ase.io import write
from test_thermo import parent

from perovhe.sources import Optimade, search, select, source
from perovhe.structures import (
    check,
    export_sample,
    generate_samples,
    load_structure,
    sites,
)


def test_candidates(tmp_path):
    p = parent()
    write(tmp_path / "POSCAR", p, format="vasp")
    write(tmp_path / "a.cif", p.repeat((2, 1, 1)), format="cif")
    c = dict(
        _root=tmp_path,
        source=dict(
            provider="local", local_path=".", query={"formula": "SrTiO3", "space_group": 221}
        ),
    )
    assert len(search(c)) == 2
    with pytest.raises(ValueError, match="record_id"):
        select(c)
    c["source"]["record_id"] = "POSCAR"
    check(p, select(c)[0])
    c["source"]["offline"] = True
    check(p, source(c).fetch("POSCAR"))
    with pytest.raises(FileNotFoundError):
        source(c).search({"id": "missing"})


def test_online_cache(tmp_path, monkeypatch):
    p = parent()
    obj = dict(
        id="11",
        attributes=dict(
            lattice_vectors=p.cell.tolist(),
            species_at_sites=p.get_chemical_symbols(),
            cartesian_site_positions=p.positions.tolist(),
        ),
    )
    seen = []

    def fake(s, url, args):
        seen.append(args)
        return dict(data=[obj] if args else [], links={"next": "?page=2" if args else None})

    monkeypatch.setattr(Optimade, "get", fake)
    c = dict(_root=tmp_path, source=dict(provider="optimade", query={"formula": "SrTiO3"}))
    assert len(search(c)) == 1 and len(seen) == 2
    c["source"]["offline"] = True
    check(p, select(c)[0])
    assert len(seen) == 2


def test_sampling(tmp_path):
    c = dict(
        structure=dict(sublattices=dict(A="Sr", B="Ti", X="O"), max_atoms=80),
        doping=dict(
            plans=[dict(id="test", site="B", basis="sublattice", fractions={"Mn": "1/8"})], seed=41
        ),
    )
    p = parent()
    s = next(generate_samples(c, p))
    assert len(s.atoms) == 40 and s.weights["Mn"] == 0.125
    assert s.configuration_id == next(generate_samples(c, p)).configuration_id
    export_sample(s, tmp_path)
    for f in ["initial.cif", "POSCAR"]:
        check(s.atoms, load_structure(tmp_path / f))
    c["structure"]["max_atoms"] = 30
    with pytest.raises(ValueError, match="Nearby"):
        list(generate_samples(c, p))
    c["structure"]["allow_approximation"] = True
    assert next(generate_samples(c, p)).spec["targets"][0]["approximated"]
    c["structure"].update(max_atoms=80, allow_approximation=False)
    c["doping"]["plans"][0].update(indices=[2], basis="selected", index_frame="input")
    assert next(generate_samples(c, p)).weights["Mn"] == 0.125
    assert len(sites(p)) == 5


def test_restricted():
    p = parent().repeat((2, 2, 4))
    c = dict(
        structure=dict(sublattices=dict(A="Sr", B="Ti", X="O")),
        doping=dict(
            plans=[
                dict(
                    id="one",
                    host="Ti",
                    basis="selected",
                    indices=[2],
                    fractions={"Mn": 1},
                    assign={2: "Mn"},
                )
            ]
        ),
    )
    s = next(generate_samples(c, p))
    assert s.weights == {"Ti": 15 / 16, "Mn": 1 / 16}
    assert s.endpoint("Mn").get_chemical_symbols().count("Mn") == 16
    c["doping"]["plans"][0]["indices"] = [2, 2]
    with pytest.raises(ValueError):
        list(generate_samples(c, p))
