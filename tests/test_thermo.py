import pytest
from ase import Atoms

from perovhe import Energy, mixing_energy
from perovhe.settings import init, validate
from perovhe.structures import Sample
from perovhe.util import config


def parent():
    return Atoms(
        "SrTiO3",
        scaled_positions=[[0.5, 0.5, 0.5], [0, 0, 0], [0, 0, 0.5], [0, 0.5, 0], [0.5, 0, 0]],
        cell=[4.0] * 3,
        pbc=True,
    )


def energy(val, ti, mn, tag="same"):
    n = ti + mn
    return Energy(val, n, 5 * n, tag, dict(Sr=n, Ti=ti, Mn=mn, O=3 * n))


def test_template(tmp_path):
    p = init(tmp_path / "a.yaml")
    c = config(p)
    assert validate(c, "search") == ["source.provider"]
    assert len(validate(c)) == 4
    with pytest.raises(FileExistsError):
        init(p)
    for line in ["api_key: bad", "schema_version: 1"]:
        p.write_text("schema_version: 1\n" + line)
        with pytest.raises(ValueError):
            config(p)


@pytest.mark.parametrize("units", [1, 16])
@pytest.mark.parametrize("scale", [1, 2])
def test_mixing(units, scale):
    p = parent().repeat((2, 2, 4))
    b = p.copy()
    b[1].symbol = "Mn"
    s = Sample("test", p, b, {}, dict(A="Sr", B="Ti", X="O"))
    assert s.occ["B"] == {"Ti": 15, "Mn": 1} and s.weights == {"Ti": 15 / 16, "Mn": 1 / 16}
    end = s.endpoint("Mn").get_chemical_symbols()
    assert end.count("Mn") == 16 and "Ti" not in end
    pure = energy(-10 * units, units, 0)
    val = mixing_energy(
        energy(-162.4 * scale, 15 * scale, scale),
        {"Mn": energy(-12 * units, 0, units), "Ti": pure},
        s.weights,
    )
    assert val["reference_cell_eV"] == pytest.approx(-162 * scale)
    assert val["mix_cell_eV"] == pytest.approx(-0.4 * scale)
    assert val["mix_meV_fu"] == pytest.approx(-25)
    assert val["mix_meV_atom"] == pytest.approx(-5)
    assert mixing_energy(pure, {"Ti": pure}, {"Ti": 1})["mix_eV_fu"] == 0


def test_errors():
    e = energy(-10, 1, 0)
    for w in [1.1, -1, float("nan")]:
        with pytest.raises(ValueError):
            mixing_energy(e, {"Ti": e}, {"Ti": w})
    with pytest.raises(ValueError, match="missing_reference"):
        mixing_energy(e, {}, {"Ti": 1})
    with pytest.raises(ValueError, match="Mixed"):
        mixing_energy(e, {"Ti": energy(-10, 1, 0, "other")}, {"Ti": 1})
    with pytest.raises(ValueError, match="Unbalanced"):
        mixing_energy(e, {"Mn": energy(-10, 0, 1)}, {"Mn": 1})
    with pytest.raises(ValueError):
        Energy(-1, 1, 4, "p", {"Sr": 1, "O": 3})
