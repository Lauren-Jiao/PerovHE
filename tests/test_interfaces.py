"""Offline interface contracts and regression guards."""

import pytest
from pymatgen.io.ase import AseAtomsAdaptor
from test_thermo import parent

from perovhe import generate_samples
from perovhe.cli import main
from perovhe.potentials import verify
from perovhe.sources import MP, Optimade, search, select


def test_template_and_dry_run(tmp_path, capsys):
    p = tmp_path / "empty.yaml"
    assert main(["init", "--output", str(p)]) == 0
    assert main(["plan", "-c", str(p), "--dry-run"]) == 2
    s = capsys.readouterr()
    assert "source.provider" in s.out and "doping.plans" in s.out
    assert main(["init", "--output", str(p)]) == 2


def test_mp_rest_and_offline(tmp_path, monkeypatch):
    c = dict(
        _root=tmp_path,
        source=dict(
            provider="materials_project",
            query={"elements": ["Sr", "O"], "formula": "SrTiO3", "space_group": 221},
        ),
    )
    called = []

    def fake(self, url, params):
        called.append(params)
        return {
            "data": [
                {
                    "material_id": "mp-test",
                    "theoretical": True,
                    "structure": AseAtomsAdaptor.get_structure(parent()).as_dict(),
                }
            ]
        }

    monkeypatch.setattr(MP, "get", fake)
    assert search(c)[0]["record_id"] == "mp-test"
    assert called[0]["spacegroup_number"] == 221
    c["source"].update(record_id="mp-test", offline=True)
    assert len(select(c)[0]) == 5 and len(called) == 1


def test_credentials_and_disorder(tmp_path, monkeypatch):
    c = dict(_root=tmp_path, source=dict(provider="materials_project"))
    monkeypatch.delenv("MP_API_KEY", raising=False)
    with pytest.raises(ValueError, match="MP_API_KEY"):
        search(c)
    c["source"]["provider"] = "optimade"
    with pytest.raises(ValueError, match="partial"):
        Optimade(c).convert(
            {
                "id": "m1",
                "attributes": {
                    "species": [
                        {
                            "name": "Ti0.5Mn0.5",
                            "chemical_symbols": ["Ti", "Mn"],
                            "concentration": [0.5, 0.5],
                        }
                    ]
                },
            }
        )
    p = tmp_path / "bad.model"
    p.write_bytes(b"unverified")
    with pytest.raises(ValueError, match="checksum"):
        verify(c, dict(backend="mace", checkpoint="medium-mpa-0", weights_path=str(p)))


def test_symmetry_charge_and_sampling():
    p = parent().repeat((2, 2, 2))
    c = dict(
        structure=dict(
            sublattices=dict(A="Sr", B="Ti", X="O"),
            oxidation_states=dict(Sr=2, Ti=4, Mn=4, O=-2),
            require_neutral=True,
        ),
        doping=dict(
            plans=[
                dict(
                    id="one",
                    site="B",
                    fractions=dict(Mn="1/8"),
                    basis="sublattice",
                    equivalent_to=2,
                )
            ],
            n_configurations=3,
            seed=31,
        ),
    )
    with pytest.warns(UserWarning, match="distinct samples"):
        s = list(generate_samples(c, p))
    assert len(s) == 1 and s[0].spec["charge_check"] == "neutral"
    c["doping"].update(symmetry_dedup=False, sampling="random")
    assert len(list(generate_samples(c, p))) == 3
    c["structure"]["oxidation_states"]["Mn"] = 3
    with pytest.raises(ValueError, match="charge"):
        list(generate_samples(c, p))


def test_x_and_a_sites():
    p = parent().repeat((2, 1, 1))
    for k, el, ratio in [("A", "K", "1/2"), ("X", "Br", "1/6")]:
        c = dict(
            structure=dict(sublattices=dict(A="Sr", B="Ti", X="O")),
            doping=dict(
                plans=[dict(id="mixed", site=k, basis="sublattice", fractions={el: ratio})]
            ),
        )
        s = next(generate_samples(c, p))
        assert s.occ[k][el] == 1
        assert s.endpoint(el).get_chemical_symbols().count(el) == int(ratio[-1])


def test_supercell_and_invalid(tmp_path):
    c = dict(
        structure=dict(
            sublattices=dict(A="Sr", B="Ti", X="O"), supercell=[[1, 1, 0], [-1, 1, 0], [0, 0, 1]]
        ),
        doping=dict(plans=[dict(id="mixed", site="B", basis="sublattice", fractions={"Mn": 0.5})]),
    )
    s = next(generate_samples(c, parent()))
    assert len(s.atoms) == 10 and s.occ["B"] == {"Mn": 1, "Ti": 1}
    c["doping"]["plans"][0]["fractions"] = {"Mn": 0.3}
    with pytest.raises(ValueError, match="nearby"):
        list(generate_samples(c, parent()))
    c["doping"]["plans_file"] = "ambiguous.csv"
    with pytest.raises(ValueError, match="Choose"):
        list(generate_samples(c, parent()))
