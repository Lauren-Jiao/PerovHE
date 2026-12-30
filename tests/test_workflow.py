import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write
from test_thermo import parent

from perovhe.potentials import FACTORIES, Potential
from perovhe.workflow import plan, run


class Demo(Calculator):
    implemented_properties = ("energy", "forces", "stress")

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        n = len(atoms)
        d = Counter(atoms.get_chemical_symbols())
        v = -10 * n / 5 - 2 * d["Mn"] - 0.4 * (d["Mn"] == 1)
        if "Zn" in d:
            raise RuntimeError("test failure")
        self.results = dict(energy=float(v), forces=np.ones((n, 3)) * 0.1, stress=np.zeros(6))


@pytest.fixture
def study(tmp_path, monkeypatch):
    p = parent().repeat((2, 2, 4))
    write(tmp_path / "POSCAR", p, format="vasp")
    c = dict(
        _root=tmp_path,
        schema_version=1,
        source=dict(provider="local", local_path="POSCAR"),
        structure=dict(sublattices=dict(A="Sr", B="Ti", X="O")),
        doping=dict(
            plans=[dict(id="mn", site="B", basis="selected", fractions=dict(Mn=1), indices=[2])]
        ),
        models=[dict(backend="demo", checkpoint="fixture")],
        calculation=dict(mode="single_point"),
        references=dict(scheme="full_substitution"),
    )

    def factory(c, m):
        return Potential(
            Demo(),
            dict(
                backend="demo",
                precision="float64",
                device="cpu",
                checkpoint="fixture",
                sha256="demo",
            ),
        )

    monkeypatch.setitem(FACTORIES, "demo", factory)
    return c


def test_resume_and_failures(study):
    study["doping"]["plans"].extend(
        [
            dict(id="mn2", site="B", basis="sublattice", fractions={"Mn": "2/16"}),
            dict(id="fail", site="B", basis="sublattice", fractions={"Zn": "1/16"}),
        ]
    )
    p = plan(study)
    assert p["references"] == 3 and p["jobs"]["demo"] == 6
    folder = run(study, resume=True)
    df = pd.read_csv(folder / "results.csv")
    assert df.status.tolist() == ["ok", "ok", "failed"]
    assert df.mix_meV_fu[0] == pytest.approx(-25)
    assert len(pd.read_csv(folder / "summary.csv")) == 2
    assert len(pd.read_csv(folder / "failures.csv")) == 2
    study["plot"] = dict(kind="scatter")
    assert run(study, resume=True) == folder
    assert json.loads((folder / "run.json").read_text())["models"][0]["cache_hits"] == 4


@pytest.mark.parametrize("mode", ["relax_atoms", "relax_cell"])
def test_unconverged(study, mode):
    study["calculation"].update(
        mode=mode, optimizer="FIRE", max_steps=1, fmax_eV_A=0.001, stress_tol_GPa=0.01
    )
    folder = run(study)
    df = pd.read_csv(folder / "results.csv")
    assert df.status.tolist() == ["unconverged"] and pd.isna(df.mix_meV_fu[0])
    assert pd.read_csv(folder / "summary.csv").empty
    assert len(list((folder / "calculations").glob("*/CONTCAR"))) == 3


def test_missing_and_wrong(study):
    study["references"] = dict(
        scheme="provided", entries=[dict(element="Ti", path="POSCAR", phase="synthetic")]
    )
    df = pd.read_csv(run(study) / "results.csv")
    assert df.status[0] == "missing_reference" and pd.isna(df.mix_meV_fu[0])
    entry = study["references"]["entries"][0]
    entry["weight"] = "1/2"
    with pytest.raises(ValueError, match="weight"):
        plan(study)
    entry.pop("weight")
    a = parent().repeat((2, 2, 4))
    a.set_cell(a.cell * 1.1, scale_atoms=True)
    write(study["_root"] / "other.vasp", a, format="vasp")
    entry["path"] = "other.vasp"
    with pytest.raises(ValueError, match="strain"):
        plan(study)


def test_multi_sublattice(study):
    study["doping"]["plans"] = [
        dict(
            id="multi",
            substitutions=[
                dict(site="A", fractions=dict(K=1), basis="sublattice"),
                dict(site="B", fractions=dict(Mn=1), basis="sublattice"),
            ],
        )
    ]
    folder = run(study)
    df = pd.read_csv(folder / "results.csv")
    assert df.status[0] == "ambiguous_reference" and np.isfinite(df.total_eV[0])
    a = parent()
    a[0].symbol = "K"
    a[1].symbol = "Mn"
    write(study["_root"] / "KMnO3.vasp", a, format="vasp")
    study["references"] = dict(
        scheme="manual", entries=[dict(id="combined", path="KMnO3.vasp", phase="same", weight=1)]
    )
    df = pd.read_csv(run(study) / "results.csv")
    assert df.status[0] == "ok"
