"""Candidate discovery with raw record snapshots, no implicit phase choice."""

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, urljoin, urlparse

import requests
from ase import Atoms
from ase.io import read, write
from pymatgen.core import Composition, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .settings import require
from .structures import load_structure, symmetry
from .util import atom_id, digest, path, save, table

REGISTRY = {}


def register(name, cls):
    REGISTRY[name] = cls


def source(c):
    require(c, "search")
    key = c["source"]["provider"]
    if key not in REGISTRY:
        raise ValueError(f"Unknown provider: {key}")
    return REGISTRY[key](c)


def search(c):
    return source(c).search(c["source"].get("query") or {})


def select(c):
    s = source(c)
    src = c["source"]
    key = src.get("record_id")
    if (
        key is not None
        and src["provider"] != "local"
        and not src.get("query")
        and not src.get("refresh")
    ):
        return s.fetch(str(key)), s.get_metadata(str(key))
    q = dict(src.get("query") or {})
    if key is not None and src["provider"] != "local" and not src.get("offline"):
        q["id"] = str(key)
    rows = s.search(q)
    if key is not None:
        rows = [r for r in rows if str(key) == r["record_id"]]
    if not rows:
        raise ValueError("No matching record. Check query / record_id")
    if len(rows) > 1:
        raise ValueError(
            f"{len(rows)} candidates. Set source.record_id from {s.folder}/candidates.csv"
        )
    key = rows[0]["record_id"]
    return s.fetch(key), s.get_metadata(key)


def same_formula(f, g):
    return Composition(f).fractional_composition.almost_equals(
        Composition(g).fractional_composition
    )


def matches(row, q):
    sg = q.get("space_group")
    return (
        (not q.get("id") or str(q["id"]) == row["record_id"])
        and (not q.get("formula") or same_formula(row["formula"], q["formula"]))
        and set(q.get("elements", [])) <= set(row["elements"].split())
        and (not sg or str(sg) in (str(row["sg_number"]), row["space_group"]))
    )


class Source:
    endpoint = ""

    def __init__(self, c):
        self.c = c
        self.s = c["source"]
        self.name = self.s["provider"]
        self.endpoint = (self.s.get("endpoint") or self.endpoint).rstrip("/")
        self.local = path(c, self.s["local_path"]) if self.name == "local" else None
        self.folder = (
            path(c, c.get("output_dir", "runs"))
            / "sources"
            / self.name
            / digest([self.endpoint, self.local])[:16]
        )
        self.folder.mkdir(parents=True, exist_ok=True)
        self.offline = self.s.get("offline", False)

    def rec(self, key):
        return self.folder / digest(str(key))[:24]

    def store(self, key, a, raw, url, origin, phase, conversion):
        d = self.rec(key)
        d.mkdir(parents=True, exist_ok=True)
        if isinstance(raw, Path):
            snapshot = d / ("raw" + raw.suffix)
            shutil.copyfile(raw, snapshot)
        else:
            snapshot = d / "raw.json"
            save(snapshot, raw)
        if not a.pbc.all():
            raise ValueError("Only periodic 3D structures are accepted")
        write(d / "normalized.traj", a)
        write(d / "normalized.cif", a, format="cif")
        sp = symmetry(a)
        formula = Composition(a.get_chemical_formula()).reduced_formula
        row = dict(
            provider=self.name,
            record_id=str(key),
            formula=formula,
            elements=" ".join(sorted(set(a.get_chemical_symbols()))),
            space_group=sp.international,
            sg_number=int(sp.number),
            **dict(
                zip(
                    ("a", "b", "c", "alpha", "beta", "gamma"),
                    map(float, a.cell.cellpar()),
                    strict=True,
                )
            ),
            n_atoms=len(a),
            origin=origin,
            phase=phase or "",
            url=url,
            retrieved_utc=datetime.now(UTC).isoformat(),
            structure_hash=atom_id(a),
            raw=str(snapshot),
            conversion=conversion,
        )
        save(d / "metadata.json", row)
        return row

    def search(self, query=None):
        q = dict(query or {})
        unexpected = q.keys() - {
            "id",
            "formula",
            "elements",
            "space_group",
            "page_size",
            "max_pages",
        }
        if unexpected:
            raise ValueError("Unknown search filters: " + ", ".join(sorted(unexpected)))
        cached = self.folder / (digest(q) + ".json")
        if self.offline or (
            cached.exists() and not self.s.get("refresh", False) and self.name != "local"
        ):
            if not cached.exists():
                raise FileNotFoundError("Offline query is not cached")
            rows = json.loads(cached.read_text())
        else:
            rows = [r for r in self.records(q) if matches(r, q)]
            save(cached, rows)
        table(self.folder / "candidates.csv", rows, ("provider", "record_id", "formula"))
        return rows

    def get_metadata(self, record_id):
        target = self.rec(record_id) / "metadata.json"
        if not target.exists():
            if self.offline:
                raise FileNotFoundError(f"Offline record not cached: {record_id}")
            if not self.search({"id": str(record_id)}):
                raise ValueError(f"No record {record_id}")
        return json.loads(target.read_text())

    def fetch(self, record_id):
        meta = self.get_metadata(record_id)
        a = read(self.rec(record_id) / "normalized.traj")
        if atom_id(a) != meta["structure_hash"]:
            raise ValueError("Corrupt cached record")
        return a


class Local(Source):
    def records(self, q):
        p = self.local
        if not p.exists():
            raise FileNotFoundError(p)
        paths = (
            [p]
            if p.is_file()
            else sorted(
                f
                for f in p.rglob("*")
                if f.is_file()
                and (
                    f.name.upper() in ("POSCAR", "CONTCAR")
                    or f.suffix.lower() in {".cif", ".vasp", ".poscar", ".contcar"}
                )
                and not f.is_relative_to(path(self.c, self.c.get("output_dir", "runs")))
            )
        )
        for f in paths:
            key = f.name if p.is_file() else f.relative_to(p).as_posix()
            if q.get("id") and str(q["id"]) != key:
                continue
            yield self.store(
                key,
                load_structure(f),
                f,
                f.as_uri(),
                "user",
                self.s.get("phase"),
                "input → ordered periodic ASE, original cell",
            )


class Online(Source):
    def get(self, url, params):
        if self.offline:
            raise RuntimeError("Offline mode")
        if urlparse(url).netloc != urlparse(self.endpoint).netloc or not url.startswith("https://"):
            raise ValueError("Require same-origin HTTPS")
        env = self.s.get("api_key_env") or (
            "MP_API_KEY" if self.name == "materials_project" else None
        )
        key = os.environ.get(env) if env else None
        if env and not key:
            raise ValueError(f"Missing environment variable {env}")
        with requests.Session() as ses:
            ses.mount(
                "https://",
                HTTPAdapter(
                    max_retries=Retry(
                        total=2,
                        backoff_factor=0.4,
                        status_forcelist=[429, 502, 503, 504],
                        respect_retry_after_header=False,
                    )
                ),
            )
            try:
                r = ses.get(
                    url,
                    params=params,
                    headers={"X-API-KEY": key} if key else {},
                    timeout=self.s.get("timeout", 20),
                    allow_redirects=False,
                )
                r.raise_for_status()
                return r.json()
            except (requests.RequestException, ValueError) as exc:
                raise RuntimeError(
                    f"{self.name} unavailable ({type(exc).__name__}). Retry or use cached query with offline: true"
                ) from None

    def records(self, q):
        size = int(q.get("page_size", 50))
        pages = int(q.get("max_pages", 10))
        if not 1 <= size <= 1000 or pages < 1:
            raise ValueError("Invalid page limits")
        url = None
        for i in range(pages):
            raw, more = self.page(q, size, i, url)
            for entry in raw:
                yield self.convert(entry)
            if not more:
                return
            url = more
        import warnings

        warnings.warn(
            "Query truncated at max_pages. Narrow the search or increase max_pages.", stacklevel=2
        )


class MP(Online):
    endpoint = "https://api.materialsproject.org"

    def page(self, q, n, i, url):
        data = {
            "_limit": n,
            "_skip": i * n,
            "_fields": "material_id,structure,theoretical,symmetry,formula_pretty",
        }
        if q.get("id"):
            data["material_ids"] = q["id"]
        if q.get("formula"):
            data["formula"] = q["formula"]
        if q.get("elements"):
            data["elements"] = ",".join(q["elements"])
        if str(q.get("space_group", "")).isdigit():
            data["spacegroup_number"] = q["space_group"]
        res = self.get(self.endpoint + "/materials/summary/", data)
        entries = res["data"]
        return entries, len(entries) == n and res.get("meta", {}).get("total_doc", (i + 2) * n) > (
            i + 1
        ) * n

    def convert(self, r):
        st = Structure.from_dict(r["structure"])
        if not st.is_ordered:
            raise ValueError("Order partial occupancies before prediction")
        key = r["material_id"]
        return self.store(
            key,
            AseAtomsAdaptor.get_atoms(st),
            r,
            "https://next-gen.materialsproject.org/materials/" + key,
            "calculated" if r.get("theoretical", True) else "calculated, experimental match",
            (r.get("symmetry") or {}).get("symbol"),
            "MP structure → ordered ASE, original cell",
        )


class Optimade(Online):
    endpoint = "https://www.crystallography.net/cod/optimade/v1"

    def page(self, q, n, i, url):
        parts = []
        if q.get("id"):
            parts.append("id=" + json.dumps(str(q["id"])))
        if q.get("elements"):
            parts.append("elements HAS ALL " + ",".join(json.dumps(el) for el in q["elements"]))
        if q.get("formula"):
            elm = Composition(q["formula"]).reduced_composition.get_el_amt_dict()
            reduced = "".join(k + (str(int(v)) if v != 1 else "") for k, v in sorted(elm.items()))
            parts.append("chemical_formula_reduced=" + json.dumps(reduced))
        args = {"page_limit": n}
        if parts:
            args["filter"] = " AND ".join(parts)
        root = self.endpoint + "/structures"
        doc = self.get(urljoin(root, url) if url else root, None if url else args)
        nxt = (doc.get("links") or {}).get("next")
        if isinstance(nxt, dict):
            nxt = nxt.get("href")
        return doc["data"], nxt

    def convert(self, r):
        key = r["id"]
        u = r["attributes"]
        types = {}
        for sp in u.get("species") or []:
            if (
                len(sp["chemical_symbols"]) != 1
                or sp["concentration"] != [1.0]
                or sp["chemical_symbols"][0] in {"X", "vacancy"}
            ):
                raise ValueError("Order partial occupancies before prediction: " + key)
            types[sp["name"]] = sp["chemical_symbols"][0]
        a = Atoms(
            [types.get(v, v) for v in u["species_at_sites"]],
            positions=u["cartesian_site_positions"],
            cell=u["lattice_vectors"],
            pbc=u.get("dimension_types", [1, 1, 1]),
        )
        return self.store(
            key,
            a,
            r,
            self.endpoint + "/structures/" + quote(key, safe=""),
            self.s.get("origin", "unknown"),
            u.get("space_group_symbol_hermann_mauguin"),
            "OPTIMADE Cartesian Å → ordered ASE, original cell",
        )


register("local", Local)
register("materials_project", MP)
register("optimade", Optimade)
