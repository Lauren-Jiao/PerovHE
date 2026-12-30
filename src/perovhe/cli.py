"""PerovHE command line."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .util import config


def emit(value):
    print(json.dumps(value, ensure_ascii=False, default=str, indent=2), flush=True)


def progress(value):
    print(json.dumps(value, ensure_ascii=False, default=str), file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="perovhe", description="Plan and evaluate explicit ABX3 substitutions."
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="write an empty YAML template").add_argument(
        "--output", default="study.yaml"
    )
    for key, helptext in [
        ("doctor", "report dependencies, devices and weight checksums"),
        ("weights", "preload or verify model files"),
        ("search", "list candidates and cache source records"),
        ("sites", "list input-cell sites (one-based)"),
        ("plan", "validate structures and count tasks without model inference"),
        ("generate", "export explicit structures"),
        ("run", "evaluate structures and their references"),
        ("plot", "render plots from existing results"),
    ]:
        p = sub.add_parser(key, help=helptext)
        p.add_argument("--config", "-c", required=key != "doctor")
        if key == "run":
            p.add_argument(
                "--resume", action="store_true", help="reuse completed calculations by content"
            )
        if key == "plan":
            p.add_argument("--dry-run", action="store_true", help="planning never runs inference")
        if key == "plot":
            p.add_argument("--results", required=True, type=Path)
            p.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    cmd = args.cmd
    try:
        if cmd == "init":
            from .settings import init

            print(init(args.output))
            return 0
        c = config(args.config) if args.config else None
        if cmd in {"doctor", "weights"}:
            from .potentials import doctor, weights

            emit(doctor(c) if cmd == "doctor" else weights(c))
        elif cmd == "search":
            from .sources import search

            emit(search(c))
        elif cmd == "sites":
            from .sources import select
            from .structures import sites
            from .workflow import out, table

            target = out(c) / "sites.csv"
            table(target, sites(select(c)[0]))
            print(target)
        elif cmd == "plot":
            from .plots import plot

            _, df = plot(c, args.results, args.output)
            emit(
                dict(figures=args.output or args.results.resolve().parent / "figures", rows=len(df))
            )
        else:
            from .workflow import generate, plan, run

            if cmd == "plan":
                result = plan(c)
                emit(result)
                return 0 if result["valid"] else 2
            if cmd == "generate":
                print(generate(c, progress))
            if cmd == "run":
                folder = run(c, resume=args.resume, notify=progress)
                record = json.loads((folder / "run.json").read_text())
                emit(
                    dict(
                        run_id=folder.name,
                        results=folder / "results.csv",
                        success=record["successful_results"],
                        failures=record["failures"],
                    )
                )
                return 1 if record["failures"] else 0
    except (
        ImportError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        print(f"perovhe {cmd}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
