import os
import subprocess
import sys

import numpy as np
import pytest

from perovhe.potentials import get_potential
from perovhe.sources import select
from perovhe.structures import generate_samples
from perovhe.util import config

pytestmark = [
    pytest.mark.real,
    pytest.mark.skipif(
        os.getenv("PEROVHE_REAL") != "1",
        reason="Set PEROVHE_REAL=1 with the pretrained model weights",
    ),
]


@pytest.mark.parametrize("backend", ["mace", "chgnet"])
def test_real(backend, tmp_path):
    c = config("examples/study.yaml")
    example = tmp_path / "SrTiO3.vasp"
    subprocess.run([sys.executable, "scripts/make_demo.py", "--output", example], check=True)
    c["source"]["local_path"] = str(example)
    c["output_dir"] = str(tmp_path / "runs")
    c["calculation"]["device"] = os.getenv("PEROVHE_DEVICE", "auto")
    model = next(m for m in c["models"] if m["backend"] == backend)
    pot = get_potential(c, model)
    initial, _ = select(c)
    samples = list(generate_samples(c, initial))
    a = samples[0].parent
    result, _ = pot.evaluate(a)
    assert result["status"] == "ok" and result["total_eV"] == pytest.approx(result["eV_atom"] * 80)
    assert np.shape(result["forces_eV_A"]) == (80, 3)
    assert np.shape(result["stress_GPa"]) == (6,)
    if backend == "chgnet":
        from pymatgen.io.ase import AseAtomsAdaptor

        value = pot.calculator.model.predict_structure(AseAtomsAdaptor.get_structure(a))["e"]
        assert float(value) == pytest.approx(result["eV_atom"], abs=2e-5)
    print(backend, pot.info["device"], result["total_eV"], result["eV_atom"], result["fmax_eV_A"])
    for mode in ("relax_atoms", "relax_cell"):
        b = samples[1].atoms.copy()
        b.positions[0, 0] += 0.03
        val, final = pot.relax(
            b, dict(mode=mode, max_steps=1, optimizer="FIRE", fmax_eV_A=1e-6, stress_tol_GPa=1e-6)
        )
        assert val["steps"] == 1 and val["status"] == "unconverged"
        assert len(final) == 80 and np.isfinite(val["total_eV"])
        print(mode, val["total_eV"], val["status"])
