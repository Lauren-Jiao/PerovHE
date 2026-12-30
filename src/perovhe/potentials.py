"""Lazy, pinned ASE adapters. Forces in eV/Å, tensile stress in GPa."""

import os
import platform
import sys
from contextlib import contextmanager
from hashlib import file_digest
from importlib import metadata, util
from pathlib import Path
from time import perf_counter

import numpy as np
from ase import units
from ase.calculators.calculator import PropertyNotImplementedError
from ase.data import chemical_symbols
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS, FIRE, LBFGS

from .util import path

MACE_FILE = "mace-mpa-0-medium.model"
CHG_FILE = "chgnet_0.3.0_e29f68s314m37.pth.tar"
DEFAULTS = {"mace": "medium-mpa-0", "chgnet": "0.3.0"}
CHECKSUM = {
    "mace": "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638",
    "chgnet": "d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1",
}
STRESS = "GPa, tensile positive, xx yy zz yz xz xy"
FACTORIES = {}


def register(name, factory):
    FACTORIES[name] = factory


def version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def sha(file):
    with Path(file).open("rb") as fh:
        return file_digest(fh, "sha256").hexdigest()


def weight_path(c, m):
    key = m["backend"]
    if key not in DEFAULTS or m["checkpoint"] != DEFAULTS[key]:
        raise ValueError("Unsupported backend/checkpoint: " + str((key, m.get("checkpoint"))))
    if m.get("weights_path"):
        return path(c, m["weights_path"])
    if key == "mace":
        if "PEROVHE_MODEL_DIR" not in os.environ and (Path.cwd() / "models" / MACE_FILE).is_file():
            return Path.cwd() / "models" / MACE_FILE
        return Path(os.environ.get("PEROVHE_MODEL_DIR", Path.home() / ".cache/perovhe")) / MACE_FILE
    mod = util.find_spec("chgnet")
    if not mod:
        raise ImportError("Install perovhe[chgnet]")
    return Path(mod.origin).parent / "pretrained" / "0.3.0" / CHG_FILE


def verify(c, m, download=False):
    key = m["backend"]
    p = weight_path(c, m)
    if not p.exists() and download:
        import shutil
        import tempfile

        import requests

        p.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=p.parent) as tmp:
            temp = Path(tmp) / p.name
            if key == "mace":
                url = "https://github.com/ACEsuit/mace-mp/releases/download/mace_mpa_0/" + MACE_FILE
                with requests.get(url, stream=True, timeout=90) as r:
                    r.raise_for_status()
                    with temp.open("wb") as w:
                        for b in r.iter_content(1024**2):
                            w.write(b)
            else:
                shutil.copyfile(weight_path(c, dict(backend=key, checkpoint=DEFAULTS[key])), temp)
            if sha(temp) != CHECKSUM[key]:
                raise ValueError("Downloaded checkpoint checksum mismatch")
            os.replace(temp, p)
    if not p.exists():
        raise FileNotFoundError(f"Missing weights: {p}. Run perovhe weights or use weights_path")
    h = sha(p)
    if h != CHECKSUM[key] or (m.get("sha256") and m["sha256"] != h):
        raise ValueError(f"{key} checksum mismatch")
    return dict(backend=key, checkpoint=m["checkpoint"], sha256=h, weights_path=str(p.resolve()))


def weights(c):
    return [verify(c, m, download=True) for m in c["models"]]


def doctor(c=None):
    c = c or {}
    packages = {
        k: version(k)
        for k in (
            "perovhe",
            "ase",
            "pymatgen",
            "pymatgen-core",
            "spglib",
            "numpy",
            "scipy",
            "pandas",
            "requests",
            "matplotlib",
            "PyYAML",
            "torch",
            "mace-torch",
            "chgnet",
            "e3nn",
        )
    }
    info = dict(
        python=sys.version.split()[0],
        system=platform.platform(),
        packages=packages,
        models={},
        devices=["cpu"],
    )
    try:
        import torch

        info["cuda"] = torch.version.cuda
        for i in range(torch.cuda.device_count()):
            info["devices"].append(
                dict(
                    device=f"cuda:{i}",
                    name=torch.cuda.get_device_name(i),
                    free_MiB=int(torch.cuda.mem_get_info(i)[0] / 2**20),
                )
            )
    except Exception as exc:
        info["torch_error"] = str(exc)
    for m in c.get("models", [dict(backend=k, checkpoint=v) for k, v in DEFAULTS.items()]):
        try:
            value = verify(c, m)
        except Exception as exc:
            value = {"error": str(exc)}
        info["models"][m["backend"]] = value
    return info


@contextmanager
def trusted_mace_load():
    # e3nn 0.4.4 and MACE 0.3.17 use legacy torch.load for packaged
    # constants and full modules. Enable only after verifying the pinned SHA.
    k = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    old = os.environ.get(k)
    os.environ[k] = "1"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = old


def choose_device(opt):
    import torch

    dev = opt.get("device", "auto")
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev != "cpu":
        if not dev.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("Unavailable device: " + dev)
        if dev == "cuda":
            dev = f"cuda:{torch.cuda.current_device()}"
        free = torch.cuda.mem_get_info(torch.device(dev))[0] / 2**20
        if free < opt.get("min_free_MiB", 512):
            raise RuntimeError(f"GPU has only {free:.0f} MiB free")
    return dev


def get_potential(c, m):
    t = perf_counter()
    key = m["backend"]
    if key in FACTORIES:
        return FACTORIES[key](c, m)
    opt = c["calculation"]
    info = verify(c, m)
    device = choose_device(opt)
    dtype = m.get("precision", opt.get("precision", "float32"))
    if dtype not in {"float32", "float64"}:
        raise ValueError("Unknown precision")
    if key == "mace":
        import torch

        previous = torch.get_default_dtype()
        try:
            with trusted_mace_load():
                from mace.calculators import mace_mp

                calc = mace_mp(
                    model=info["weights_path"], device=device, default_dtype=dtype, dispersion=False
                )
        finally:
            torch.set_default_dtype(previous)
        elems = {chemical_symbols[int(z)] for z in calc.models[0].atomic_numbers.tolist()}
    elif key == "chgnet":
        if dtype != "float32":
            raise ValueError("CHGNet 0.3.0 requires float32. Set models[].precision accordingly.")
        from chgnet.model.dynamics import CHGNetCalculator
        from chgnet.model.model import CHGNet

        if m.get("weights_path"):
            model = CHGNet.from_file(info["weights_path"], mlp_out_bias=False, version="0.3.0").to(
                device
            )
        else:
            model = CHGNet.load(model_name="0.3.0", use_device=device, verbose=False)
        calc = CHGNetCalculator(model=model, use_device=device, on_isolated_atoms="error")
        elems = set(chemical_symbols[1:95])
    info.update(
        device=device,
        precision=dtype,
        properties=list(calc.implemented_properties),
        elements=sorted(elems),
        load_s=perf_counter() - t,
    )
    return Potential(calc, info)


class Potential:
    def __init__(self, calculator, info):
        self.calculator = calculator
        self.info = info

    def evaluate(self, structure):
        return self._compute(structure, dict(mode="single_point"))

    def relax(self, structure, settings):
        if settings["mode"] not in ("relax_cell", "relax_atoms"):
            raise ValueError("Invalid relaxation mode")
        return self._compute(structure, settings)

    def _compute(self, structure, opt):
        from ase import Atoms

        if not isinstance(structure, Atoms):
            from pymatgen.io.ase import AseAtomsAdaptor

            structure = AseAtomsAdaptor.get_atoms(structure)
        if not structure.pbc.all():
            raise ValueError("Periodic structure required")
        unsupported = set(structure.get_chemical_symbols()) - set(
            self.info.get("elements", chemical_symbols)
        )
        if unsupported:
            raise ValueError("Unsupported elements: " + ",".join(sorted(unsupported)))
        a = structure.copy()
        a.calc = self.calculator
        mode = opt["mode"]
        start = perf_counter()
        n = 0
        stress = None

        def measure():
            force = a.get_forces()
            fmax = float(np.linalg.norm(force, axis=1).max())
            try:
                stress = a.get_stress(voigt=True) / units.GPa
            except (PropertyNotImplementedError, NotImplementedError):
                stress = None
            if not np.isfinite(force).all() or (
                stress is not None and not np.isfinite(stress).all()
            ):
                raise ValueError("Non-finite forces or stress")
            return force, fmax, stress

        converged = mode == "single_point"
        if converged:
            forces, fmax, stress = measure()
        else:
            cell = mode == "relax_cell"
            target = FrechetCellFilter(a) if cell else a
            dyn = {"FIRE": FIRE, "BFGS": BFGS, "LBFGS": LBFGS}[opt.get("optimizer", "FIRE")](
                target, logfile=None
            )
            for _ in dyn.irun(fmax=0.0, steps=opt["max_steps"]):
                n = dyn.nsteps
                forces, fmax, stress = measure()
                if cell and stress is None:
                    raise ValueError("No stress for variable cell relaxation")
                if fmax <= opt["fmax_eV_A"] and (
                    not cell or np.abs(stress).max() <= opt["stress_tol_GPa"]
                ):
                    converged = True
                    break
        e = float(a.get_potential_energy())
        vol = float(a.get_volume())
        if not np.isfinite([e, vol]).all() or vol <= 0:
            raise ValueError("Non-finite energy or volume")
        rel = a.get_scaled_positions() - structure.get_scaled_positions()
        disp = float(np.linalg.norm((rel - np.rint(rel)) @ a.cell.array, axis=1).max())
        ratio = vol / structure.get_volume()
        suspect = not 0.5 < ratio < 2 or disp > opt.get("max_displacement_A", 2.5)
        status = "reconstructed" if suspect else ("ok" if converged else "unconverged")
        duration = perf_counter() - start
        result = dict(
            status=status,
            converged=converged,
            steps=n,
            total_eV=e,
            eV_atom=e / len(a),
            forces_eV_A=forces.tolist(),
            fmax_eV_A=fmax,
            stress_GPa=None if stress is None else stress.tolist(),
            stress_convention=STRESS,
            stress_missing_reason="calculator does not provide stress" if stress is None else None,
            volume_A3=vol,
            volume_ratio=ratio,
            max_displacement_A=disp,
            elapsed_s=duration,
            inference_s=duration if mode == "single_point" else None,
            relaxation_s=duration if mode != "single_point" else None,
        )
        if a.calc.results.get("magmoms") is not None:
            result["magmoms_muB"] = np.asarray(a.calc.results["magmoms"]).tolist()
        a.calc = None
        return result, a
