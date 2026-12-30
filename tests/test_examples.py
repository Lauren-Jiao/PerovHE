import subprocess
import sys
from pathlib import Path
from shutil import copyfile

import pytest

from perovhe import config, generate_samples, plan, select


def script(name, *args):
    return subprocess.run(
        [sys.executable, f"scripts/{name}.py", *args],
        capture_output=True,
        text=True,
    )


@pytest.fixture
def demo(tmp_path):
    directory = tmp_path / "examples"
    directory.mkdir()
    target = directory / "study.yaml"
    copyfile("examples/study.yaml", target)
    source = tmp_path / "runs/demo/SrTiO3.vasp"
    proc = script("make_demo", "--output", source)
    assert proc.returncode == 0, proc.stderr
    assert script("make_demo", "--output", source).returncode != 0
    return target


def test_study(demo):
    result = plan(config(demo))
    assert result["valid"] and result["configurations"] == 2
    assert result["atoms"] == [80] and result["references"] == 5
    assert result["jobs"] == {"mace": 7, "chgnet": 7}


def test_enumeration(demo):
    args = (
        demo, "--elements", "Mn", "Sn", "Hf", "Zr",
        "--sizes", "2", "3", "4", "--indices", "2", "27", "52", "77",
    )
    p = script("enumerate_dopants", *args)
    assert p.returncode == 0, p.stderr
    c = config(demo.parent / "combinations.yaml")
    a, _ = select(c)
    samples = list(generate_samples(c, a))
    assert len(samples) == len({s.composition_id for s in samples}) == 11
    for s in samples:
        k = s.spec["variables"]["K"]
        assert len(s.atoms) == 80
        assert s.weights["Ti"] == (16 - k) / 16
        assert all(w == 1 / 16 for el, w in s.weights.items() if el != "Ti")
    assert script("enumerate_dopants", *args).returncode != 0
    assert Path(demo).is_file()
