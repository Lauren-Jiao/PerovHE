"""Staged validation. No potential imports or download during planning."""

import re
from fractions import Fraction
from importlib.resources import files
from pathlib import Path

from .util import safe


def init(output="study.yaml"):
    p = Path(output)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf8") as f:
        f.write(files("perovhe").joinpath("template.yaml").read_text(encoding="utf8"))
    return p


def validate(c, stage="run"):
    errors = []

    def need(ok, field):
        if not ok:
            errors.append(field)

    if stage == "plot":
        plot = c.get("plot") or {}
        need(plot.get("kind"), "plot.kind")
        if plot.get("kind") not in {"agreement", "box", "errorbar", "pairs"}:
            need(plot.get("x"), "plot.x")
            need(plot.get("y"), "plot.y")
        return errors
    src = c.get("source") or {}
    need(src.get("provider"), "source.provider")
    if src.get("provider") == "local":
        need(src.get("local_path"), "source.local_path")
    if src.get("api_key_env"):
        need(re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", src["api_key_env"]), "source.api_key_env")
    if stage == "search":
        return errors
    st = c.get("structure") or {}
    need(set(st.get("sublattices") or {}) == {"A", "B", "X"}, "structure.sublattices (A,B,X)")
    if st.get("max_atoms") is not None:
        need(isinstance(st["max_atoms"], int) and st["max_atoms"] > 0, "structure.max_atoms")
    d = c.get("doping") or {}
    need(d.get("plans") or d.get("plans_file"), "doping.plans or doping.plans_file")
    need(not (d.get("plans") and d.get("plans_file")), "choose only one of plans, plans_file")
    if stage == "generate":
        return errors
    refs = c.get("references") or {}
    need(refs.get("scheme") in {"full_substitution", "provided", "manual"}, "references.scheme")
    entries = refs.get("entries") or []
    if refs.get("scheme") == "full_substitution":
        need(not entries, "full_substitution cannot include supplied endpoints")
    seen = set()
    for entry in entries:
        key = entry.get("id") or entry.get("element")
        need(
            key and key not in seen and entry.get("path") and entry.get("phase"),
            "references.entries (unique id/element, path, phase)",
        )
        if key:
            safe(key)
        seen.add(key)
        if entry.get("weight") is not None:
            need(0 <= Fraction(str(entry["weight"])) <= 1, "reference weight")
    if refs.get("scheme") == "manual":
        need(entries and all("weight" in e for e in entries), "manual weights")
    need(c.get("models"), "models")
    seen = set()
    for m in c.get("models") or []:
        backend = m.get("backend")
        need(
            backend and backend not in seen and m.get("checkpoint"),
            "unique models.backend + checkpoint",
        )
        from .potentials import FACTORIES

        need(backend in {"mace", "chgnet", *FACTORIES}, "supported models.backend")
        if backend in {"mace", "chgnet"}:
            from .potentials import DEFAULTS

            need(m.get("checkpoint") == DEFAULTS[backend], f"{backend}.checkpoint")
            precision = m.get("precision", (c.get("calculation") or {}).get("precision", "float32"))
            need(
                precision in ({"float32", "float64"} if backend == "mace" else {"float32"}),
                f"{backend}.precision",
            )
        seen.add(backend)
    opt = c.get("calculation") or {}
    mode = opt.get("mode")
    need(mode in {"single_point", "relax_atoms", "relax_cell"}, "calculation.mode")
    if mode in {"relax_atoms", "relax_cell"}:
        need((opt.get("fmax_eV_A") or 0) > 0, "calculation.fmax_eV_A")
        need(
            isinstance(opt.get("max_steps"), int) and opt["max_steps"] >= 0, "calculation.max_steps"
        )
        need(opt.get("optimizer", "FIRE") in {"FIRE", "BFGS", "LBFGS"}, "calculation.optimizer")
    if mode == "relax_cell":
        need((opt.get("stress_tol_GPa") or 0) > 0, "calculation.stress_tol_GPa")
    for k in ("batch_size", "workers"):
        need(type(opt.get(k, 1)) is int and opt.get(k, 1) > 0, "calculation." + k)
    need(opt.get("precision", "float32") in {"float32", "float64"}, "calculation.precision")
    need(
        re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", str(opt.get("device", "auto"))),
        "calculation.device",
    )
    need(not opt.get("corrections"), "Energy corrections not implemented")
    return errors


def require(c, stage):
    errors = validate(c, stage)
    if errors:
        raise ValueError("Missing or invalid fields: " + ", ".join(errors))
