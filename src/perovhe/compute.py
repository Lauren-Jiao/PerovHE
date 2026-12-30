"""A calculation cache shared by campaigns, with one calculator per worker."""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

from .potentials import get_potential
from .structures import export
from .util import atom_id, digest, save


def settings(opt):
    keys = ["mode"]
    if opt["mode"] != "single_point":
        keys += ["optimizer", "fmax_eV_A", "max_steps", "max_displacement_A"]
    if opt["mode"] == "relax_cell":
        keys.append("stress_tol_GPa")
    return {k: opt.get(k) for k in keys}


def protocol(opt, info, env):
    versions = {
        k: v
        for k, v in env["packages"].items()
        if k
        in {
            "torch",
            "ase",
            "numpy",
            "spglib",
            "pymatgen-core",
            "mace-torch" if info["backend"] == "mace" else "chgnet",
        }
    }
    return digest(
        dict(
            model={
                k: info.get(k) for k in ("backend", "precision", "checkpoint", "sha256", "device")
            },
            settings=settings(opt),
            versions=versions,
            cuda=env.get("cuda"),
            format=1,
        )
    )


def task(pot, atoms, opt, tag, cache, resume):
    aid = atom_id(atoms)
    cid = digest([aid, tag])[:32]
    folder = Path(cache) / cid
    target = folder / "calculation.json"
    base = dict(
        calculation_id=cid, protocol=tag, structure_hash=aid, cache_path=str(folder), cached=False
    )
    try:
        if resume and target.is_file():
            try:
                saved = json.loads(target.read_text())
                if (
                    all(
                        saved.get(k) == base[k]
                        for k in ("calculation_id", "protocol", "structure_hash")
                    )
                    and saved.get("status") in {"ok", "unconverged", "reconstructed"}
                    and (
                        opt["mode"] == "single_point"
                        or all((folder / f).exists() for f in ("CONTCAR", "relaxed.cif"))
                    )
                ):
                    return dict(saved, cached=True)
            except (ValueError, OSError):
                pass
        if opt["mode"] == "single_point":
            record, final = pot.evaluate(atoms)
        else:
            record, final = pot.relax(atoms, opt)
            export(final, folder, relaxed=True)
        result = {**base, **record}
        save(target, result)
        return result
    except Exception as exc:
        return dict(base, status="failed", reason=f"{type(exc).__name__}: {exc}")


_WORKER = None


def start_worker(c, m):
    global _WORKER
    _WORKER = get_potential(c, m)


def chunk(args, pot=None):
    batch, opt, tag, cache, resume = args
    return [(key, task(pot or _WORKER, a, opt, tag, cache, resume)) for key, a in batch]


def evaluate_jobs(c, m, env, jobs, cache, resume, notify=None):
    opt = c["calculation"]
    pot = get_potential(c, m)
    info = pot.info.copy()
    tag = protocol(opt, info, env)
    info.update(protocol=tag, settings=settings(opt))
    if notify:
        notify(
            {
                k: info.get(k)
                for k in ("backend", "checkpoint", "device", "precision", "sha256", "properties")
            }
        )
    batches = []
    items = list(jobs.items())
    size = opt.get("batch_size", 1)
    for i in range(0, len(jobs), size):
        batches.append((items[i : i + size], opt, tag, cache, resume))
    workers = min(opt.get("workers", 1), len(batches))
    start = perf_counter()
    records = {}

    def collect(iterator):
        for result in iterator:
            records.update(result)
            if notify and (len(records) == len(jobs) or len(records) % (size * 5) == 0):
                notify({"model": m["backend"], "finished": len(records), "jobs": len(jobs)})

    if workers > 1:
        del pot
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=start_worker,
            initargs=(c, m),
        ) as executor:
            collect(executor.map(chunk, batches))
    else:
        collect(chunk(b, pot) for b in batches)
    wall = perf_counter() - start
    fresh = [r for r in records.values() if not r.get("cached") and r.get("elapsed_s") is not None]
    info.update(
        jobs=len(records),
        cache_hits=sum(r["cached"] for r in records.values()),
        workers=workers,
        batch_size=size,
        wall_s=wall,
        computed=len(fresh),
        structures_per_s=len(fresh) / wall if fresh else None,
        inference_s=sum(r.get("inference_s") or 0 for r in fresh),
        relaxation_s=sum(r.get("relaxation_s") or 0 for r in fresh),
    )
    return records, info
