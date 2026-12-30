import csv
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import yaml


def digest(obj):
    return hashlib.sha256(
        json.dumps(
            obj, sort_keys=True, allow_nan=False, separators=(",", ":"), default=str
        ).encode()
    ).hexdigest()


def atom_id(a):
    return digest(
        [
            a.numbers.tolist(),
            a.cell.array.round(10).tolist(),
            (a.get_scaled_positions() % 1).round(10).tolist(),
        ]
    )


def safe(s):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_+-]{0,119}", str(s)):
        raise ValueError(f"Invalid ID: {s!r}")
    return str(s)


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf8", delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str, allow_nan=False)
    os.replace(f.name, path)


def table(path, rows, fallback=("id", "reason")):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row)) or fallback
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError("Duplicate YAML key, check plan and site IDs")
        return result


def config(file):
    file = Path(file).resolve()
    c = yaml.load(file.read_text(encoding="utf-8-sig"), Loader=UniqueLoader)
    if not isinstance(c, dict) or c.get("schema_version") != 1:
        raise ValueError("Expected schema_version: 1")
    c["_root"] = (file.parent / c.pop("base_dir", ".")).resolve()
    c["_name"] = file.stem
    check(c)
    return c


def check(obj):
    if isinstance(obj, (list, tuple)):
        for val in obj:
            check(val)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower().replace("-", "_") in {
                "api_key",
                "apikey",
                "authorization",
                "password",
                "token",
                "secret",
                "access_token",
                "headers",
                "x_api_key",
                "key",
            } or (k == "endpoint" and v and ("@" in v or "?" in v)):
                raise ValueError("Use api_key_env, never store secrets in YAML")
            check(v)


def path(c, name):
    if not name:
        raise ValueError("Missing path")
    return (c["_root"] / Path(name).expanduser()).resolve()


def public(c):
    check(c)
    return {k: v for k, v in c.items() if not k.startswith("_")}
