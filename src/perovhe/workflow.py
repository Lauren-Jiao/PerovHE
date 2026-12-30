"""End-to-end jobs. Geometry, raw calculations and thermodynamics have separate keys."""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import pandas as pd
import yaml
from ase.io import read

from .compute import evaluate_jobs, settings
from .potentials import doctor
from .references import build, counts
from .settings import require, validate
from .sources import select
from .structures import export, export_sample, generate_samples, sites
from .thermo import Energy, mixing_energy
from .util import atom_id, digest, path, public, save, table


def out(c):
    return path(c, c.get("output_dir", "runs"))


def prepare(c, stage):
    errors = validate(c, stage)
    if (
        errors
        and any(k.startswith("structure.sublattices") for k in errors)
        and not validate(c, "search")
    ):
        a, _ = select(c)
        target = out(c) / "sites.csv"
        table(target, sites(a))
        raise ValueError(f"Specify A/B/X explicitly. See {target}")
    require(c, stage)
    start = perf_counter()
    a, meta = select(c)
    try:
        samples = list(generate_samples(c, a))
    except (KeyError, ValueError, TypeError) as exc:
        target = out(c) / "sites.csv"
        table(target, sites(a))
        raise ValueError(f"{exc}. Inspect one-based input indices in {target}") from exc
    if not samples:
        raise ValueError("Empty sample set")
    key = digest(
        [
            meta["structure_hash"],
            c["structure"],
            [(s.name, s.configuration_id, s.spec) for s in samples],
        ]
    )[:16]
    folder = out(c) / "generated" / key
    return samples, meta, folder, perf_counter() - start


def geometry(samples, meta, folder, notify=None):
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "source.json", meta)
    table(folder / "sites.csv", sites(samples[0].parent))
    saved = 0
    for i, s in enumerate(samples, 1):
        f = folder / s.name
        if not all(
            (f / n).is_file()
            for n in ["initial.cif", "POSCAR", "composition.json", "site_map.csv", "ordered.traj"]
        ):
            export_sample(s, f)
        else:
            a = read(f / "ordered.traj")
            if atom_id(a) != atom_id(s.atoms):
                raise ValueError("Generated structure changed: " + str(f))
            s.atoms = a
            saved += 1
        if notify and i % 50 == 0:
            notify(dict(structures=i, total=len(samples)))
    table(
        folder / "manifest.csv",
        [
            dict(
                id=s.name,
                composition_id=s.composition_id,
                configuration_id=s.configuration_id,
                path=str(folder / s.name),
                n_atoms=len(s.atoms),
                charge_check=s.spec.get("charge_check"),
                weights=json.dumps(s.weights),
            )
            for s in samples
        ],
    )
    return saved


def generate(c, notify=None):
    samples, meta, folder, _ = prepare(c, "generate")
    geometry(samples, meta, folder, notify)
    return folder


def plan(c):
    errors = validate(c, "plan")
    if errors:
        return dict(valid=False, missing=errors)
    samples, meta, folder, _ = prepare(c, "plan")
    items, links = build(c, samples)
    unique = {s.configuration_id for s in samples} | items.keys()
    missing = {s.name: reason for s in samples if (reason := links[s.name][1])}
    return dict(
        valid=not missing,
        missing=missing,
        source=meta["record_id"],
        generated_dir=str(folder),
        configurations=len(samples),
        compositions=len({s.composition_id for s in samples}),
        atoms=sorted({len(s.atoms) for s in samples}),
        references=len(items),
        jobs={m["backend"]: len(unique) for m in c["models"]},
    )


def energy(a, record):
    return Energy(record["total_eV"], len(a) // 5, len(a), record["protocol"], dict(counts(a)))


def basic(r):
    return {
        k: r.get(k)
        for k in (
            "calculation_id",
            "protocol",
            "status",
            "total_eV",
            "eV_atom",
            "fmax_eV_A",
            "volume_A3",
            "converged",
            "steps",
            "elapsed_s",
            "cached",
            "cache_path",
            "reason",
        )
    }


def summarize(c, samples, links, model, records, info, folder):
    mode = c["calculation"]["mode"]
    scheme = c["references"]["scheme"]
    condition_id = digest([settings(c["calculation"]), scheme, info.get("precision")])[:20]
    rows = []
    refs = []
    failed = []
    for s in samples:
        r = records[s.configuration_id]
        common = dict(
            id=s.name,
            configuration_id=s.configuration_id,
            composition_id=s.composition_id,
            model=model["backend"],
            checkpoint=model["checkpoint"],
            mode=mode,
            scheme=scheme,
            condition_id=condition_id,
        )
        row = dict(
            **common,
            **basic(r),
            formula=s.atoms.get_chemical_formula(),
            n_atoms=len(s.atoms),
            n_fu=len(s.atoms) // 5,
            charge_check=s.spec.get("charge_check"),
            structure_path=str(folder / "structures" / s.name),
            elements=" ".join(sorted(set(s.atoms.get_chemical_symbols()) - set(s.sub.values()))),
            weights=json.dumps(s.weights),
            mix_eV_fu=None,
            mix_meV_fu=None,
            mix_meV_atom=None,
        )
        if r.get("total_eV") is not None:
            row["eV_fu"] = r["total_eV"] / row["n_fu"]
        for k, d in s.occ.items():
            for el, v in d.items():
                row[f"n_{k}_{el}"] = v
                row[f"x_{k}_{el}"] = v / sum(d.values())
        for k, v in s.spec.get("variables", {}).items():
            if k in row:
                raise ValueError("Reserved column " + k)
            row[k] = v
        wrefs, reason = links[s.name]
        weights = {}
        energies = {}
        contributors = []
        for el, (w, ref) in wrefs.items():
            weights[el] = w
            rr = records[ref.rid] if ref else {"status": "missing_reference"}
            term = dict(
                **common,
                **basic(rr),
                ref=el,
                weight=w,
                doped_calculation_id=r.get("calculation_id"),
                reference_id=ref.rid if ref else None,
                source=ref.source if ref else None,
                phase=ref.phase if ref else None,
                n_fu=len(ref.atoms) // 5 if ref else None,
                structure_path=str(folder / "endmembers" / ref.rid) if ref else None,
            )
            if rr["status"] == "ok":
                energies[el] = energy(ref.atoms, rr)
                term.update(eV_fu=energies[el].eV_fu, contribution_eV_fu=w * energies[el].eV_fu)
            elif not reason:
                reason = "missing_reference"
            contributors.append(term)
        refs.extend(contributors)
        row["weights"] = json.dumps(weights)
        row["condition_id"] = digest(
            [
                condition_id,
                [(k, w, ref.rid if ref else None) for k, (w, ref) in sorted(wrefs.items())],
            ]
        )[:20]
        for term in contributors:
            term["condition_id"] = row["condition_id"]
        if r["status"] == "ok":
            if reason:
                row.update(status=reason, reason=reason)
            else:
                try:
                    val = mixing_energy(energy(s.atoms, r), energies, weights)
                    val.pop("contributions_eV_fu")
                    row.update(val)
                except ValueError as err:
                    row.update(status="invalid_reference", reason=str(err))
        if row["status"] != "ok":
            failed.append(
                dict(**common, status=row["status"], reason=row.get("reason") or row["status"])
            )
        rows.append(row)
    return rows, refs, failed


def output_tables(folder, rows, refs, failed):
    # Missing occupancies are actual zeros. Missing energies always remain empty.
    cols = {
        k for r in rows for k in r if k.startswith(("n_A_", "n_B_", "n_X_", "x_A_", "x_B_", "x_X_"))
    }
    for r in rows:
        for k in sorted(cols):
            r.setdefault(k, 0)
    table(folder / "results.csv", rows)
    table(folder / "references.csv", refs, ("id", "ref", "weight", "status"))
    table(folder / "failures.csv", failed, ("id", "model", "status", "reason"))
    df = pd.DataFrame(rows)
    good = df.loc[df.status == "ok"].drop_duplicates(["model", "configuration_id"])
    fields = ["model", "mode", "scheme", "composition_id", "formula"]
    groups = (
        good.groupby(fields)["mix_meV_fu"].agg(["count", "mean", "std", "min", "max"]).reset_index()
    )
    groups.rename(columns={k: k + "_meV_fu" for k in ["mean", "std", "min", "max"]}).to_csv(
        folder / "summary.csv", index=False, encoding="utf-8-sig"
    )


def run(c, resume=False, notify=None):
    start = perf_counter()
    samples, meta, gen, _ = prepare(c, "run")
    items, links = build(c, samples)
    reused = geometry(samples, meta, gen, notify)
    definition = {k: v for k, v in public(c).items() if k not in {"plot", "output_dir"}}
    token = digest([definition, gen.name, sorted(items)])[:16]
    folder = out(c) / ("run-" + token)
    (folder / "figures").mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(
        yaml.safe_dump(
            dict(public(c), base_dir=str(c["_root"])), allow_unicode=True, sort_keys=False
        ),
        encoding="utf8",
    )
    save(folder / "source.json", meta)
    shutil.copytree(gen, folder / "structures", dirs_exist_ok=True)
    jobs = {}
    for rid, ref in items.items():
        rf = folder / "endmembers" / rid
        if not (rf / "POSCAR").is_file():
            export(ref.atoms, rf)
        save(
            rf / "reference.json",
            dict(
                phase=ref.phase,
                source=ref.source,
                element=ref.key,
                structure_hash=atom_id(ref.atoms),
            ),
        )
        jobs[rid] = ref.atoms
    jobs.update({s.configuration_id: s.atoms for s in samples})
    elapsed = perf_counter() - start
    env = doctor(c)
    save(folder / "environment.json", env)
    history = dict(
        run_id=folder.name,
        utc=datetime.now(UTC).isoformat(),
        source_config=str(c["_root"]),
        generation_s=elapsed,
        generated_reused=reused,
        models=[],
        reference_scope="Only the specified endmember mixture, not global stability.",
    )
    rows = []
    refs = []
    failures = []
    for m in c["models"]:
        try:
            records, info = evaluate_jobs(c, m, env, jobs, out(c) / "cache", resume, notify)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            info = {"backend": m["backend"], "error": message}
            records = {key: dict(status="failed", reason=message) for key in jobs}
        history["models"].append(info)
        for key, r in records.items():
            if r.get("cache_path") and r["status"] != "failed":
                src = Path(r["cache_path"])
                dst = folder / "calculations" / r["calculation_id"]
                dst.mkdir(exist_ok=True, parents=True)
                for f in ["calculation.json", "relaxed.cif", "CONTCAR"]:
                    if (src / f).exists():
                        shutil.copyfile(src / f, dst / f)
            if key in items and r["status"] != "ok":
                failures.append(
                    dict(
                        id=key,
                        model=m["backend"],
                        status=r["status"],
                        reason=r.get("reason") or r["status"],
                    )
                )
        a, b, d = summarize(c, samples, links, m, records, info, folder)
        rows.extend(a)
        refs.extend(b)
        failures.extend(d)
        output_tables(folder, rows, refs, failures)
        history.update(
            total_s=perf_counter() - start,
            failures=len(failures),
            successful_results=sum(r["status"] == "ok" for r in rows),
        )
        save(folder / "run.json", history)
    return folder
