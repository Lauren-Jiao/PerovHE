"""PerovHE. Lazy imports keep the CLI and table-only operations free of models."""

from importlib import import_module

from .thermo import Energy, mixing_energy

__version__ = "0.1.0"
_api = {
    "config": "util",
    "init": "settings",
    "validate": "settings",
    "search": "sources",
    "source": "sources",
    "select": "sources",
    "sites": "structures",
    "generate_samples": "structures",
    "get_potential": "potentials",
    "plan": "workflow",
    "generate": "workflow",
    "run": "workflow",
    "plot": "plots",
    "doctor": "potentials",
    "weights": "potentials",
}
__all__ = ["Energy", "mixing_energy", "__version__", *_api]


def __getattr__(name):
    if name not in _api:
        raise AttributeError(name)
    return getattr(import_module("." + _api[name], __name__), name)
