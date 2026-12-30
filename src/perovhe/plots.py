"""Table-only plots. Every figure has its data and a standalone YAML snapshot."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .settings import require
from .util import safe

UNITS = {"meV/f.u.": "mix_meV_fu", "eV/f.u.": "mix_eV_fu", "meV/atom": "mix_meV_atom"}
EXTENSIONS = {}


def register_plot(kind, func):
    EXTENSIONS[kind] = func


def filtered(data, p):
    df = data.copy()
    if "status" in df:
        df = df.loc[df.status == "ok"]
    for k, v in p.get("filters", {}).items():
        if isinstance(v, dict):
            for op, val in v.items():
                if op not in ("le", "lt", "ge", "gt", "eq", "ne"):
                    raise ValueError("Unknown filter " + op)
                df = df.loc[getattr(df[k], op)(val)]
        else:
            df = df.loc[df[k].isin(v if isinstance(v, list) else [v])]
    if df.empty:
        raise ValueError("No valid points after filtering")
    return df


def pair(df, z):
    keys = ["configuration_id", "mode", "scheme"]
    if "condition_id" in df:
        keys += ["condition_id"]
    both = []
    for model in ["mace", "chgnet"]:
        sub = df.loc[df.model == model].dropna(subset=[z]).copy()
        if sub.duplicated(keys).any():
            if (sub.groupby(keys)[z].nunique() > 1).any():
                raise ValueError("Ambiguous per-model result")
            sub = sub.drop_duplicates(keys)
        if model == "chgnet":
            sub = sub[keys + [z] + [k for k in ["calculation_id", "protocol"] if k in sub]]
        sub = sub.rename(columns={k: f"{model}_{k}" for k in [z, "calculation_id", "protocol"]})
        both.append(sub)
    r = both[0].merge(both[1], on=keys, how="inner", validate="one_to_one")
    if r.empty:
        raise ValueError("No comparable paired configurations")
    r["difference"] = r["mace_" + z] - r["chgnet_" + z]
    r["model"] = "MACE − CHGNet"
    return r


def aggregate(data, cols, z, method=None):
    if method not in {None, "mean", "min", "max", "median"}:
        raise ValueError("Use mean, min, max or median")
    fields = [
        k
        for k in (
            "configuration_id",
            "calculation_id",
            "mace_calculation_id",
            "chgnet_calculation_id",
            "id",
        )
        if k in data and k not in cols
    ]

    def combine(x):
        return "|".join(dict.fromkeys(map(str, x)))

    keys = cols + [k for k in ["composition_id"] if k not in cols]
    d = data.dropna(subset=[z, *cols])
    if d.empty:
        raise ValueError("No finite plot values")
    if "configuration_id" in d:
        d = d.drop_duplicates(list(dict.fromkeys([*keys, "configuration_id", "model"])))
    if method is None and d.duplicated(cols).any():
        raise ValueError("Multiple points per cell. Set plot.aggregate explicitly")
    method = method or "mean"
    grouped = d.groupby(keys, as_index=False, observed=True)
    first = grouped.agg({z: method, **{k: combine for k in fields}})
    first["n_configs"] = grouped.size()["size"]
    g = first.groupby(cols, as_index=False, observed=True)
    out = g.agg(
        {
            z: method,
            **{k: combine for k in fields},
            "n_configs": "sum",
            **({"composition_id": combine} if "composition_id" not in cols else {}),
        }
    )
    out["n_compositions"] = g.size()["size"]
    return out


def palette(values, p):
    from matplotlib.colors import Normalize, TwoSlopeNorm

    values = np.asarray(values, float)
    lo = float(p.get("vmin", np.nanmin(values)))
    hi = float(p.get("vmax", np.nanmax(values)))
    if lo > hi:
        raise ValueError("vmin exceeds vmax")
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    if lo < 0 < hi:
        if "vmin" not in p and "vmax" not in p:
            hi = max(-lo, hi)
            lo = -hi
        return p.get("cmap", "RdBu_r"), TwoSlopeNorm(0, lo, hi)
    return p.get("cmap", "viridis"), Normalize(lo, hi)


def plot(c, results, output=None):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    require(c, "plot")
    p = c["plot"].copy()
    kind = p["kind"]
    if kind in EXTENSIONS:
        return EXTENSIONS[kind](c, results, output)
    origin = Path(results).resolve() if not isinstance(results, pd.DataFrame) else None
    data = pd.read_csv(origin) if origin else results
    df = filtered(data, p)
    observations = df
    z = p.get("color") or "mix_meV_fu"
    if "unit" in p:
        z = UNITS[p["unit"]]
    unit = next((k for k, v in UNITS.items() if v == z), z)
    label = "Mixing energy (" + unit + ")" if z in UNITS.values() else z
    x, y = p.get("x"), p.get("y")
    facet = p.get("facet", "model")
    if kind in {"agreement", "difference"}:
        df = pair(df, z)
        if facet == "model":
            facet = None
        if kind == "difference":
            z = "difference"
            label = "MACE − CHGNet (" + unit + ")"
    if kind == "pairs":
        x, y = "metal_1", "metal_2"
        records = []
        for row in df.to_dict("records"):
            for a, b in combinations(sorted(str(row["elements"]).split()), 2):
                records.extend([dict(row, metal_1=a, metal_2=b), dict(row, metal_1=b, metal_2=a)])
        df = pd.DataFrame(records)
    if facet and facet not in df:
        raise ValueError("Unknown facet " + facet)
    if df.model.nunique() > 1 and facet != "model":
        raise ValueError("Separate models via filters or facet: model")
    if any(df[k].nunique() > 1 for k in ("mode", "scheme") if k in df and k != facet):
        raise ValueError("Filter or facet incompatible modes / reference schemes")
    if kind in ("box", "errorbar"):
        x = x or "composition_id"
    if kind in ("heatmap", "matrix", "difference", "pairs") or (
        kind == "scatter" and p.get("aggregate")
    ):
        if x == y:
            raise ValueError("Select two axes")
        df = aggregate(df, ([facet] if facet else []) + [x, y], z, p.get("aggregate"))
    elif kind not in {"agreement", "scatter", "box", "errorbar"}:
        raise ValueError("Unknown plot kind " + kind)
    parts = list(df.groupby(facet, observed=True)) if facet else [("", df)]
    if not parts:
        raise ValueError("No facets to draw")
    cols = min(len(parts), int(p.get("columns", 2)))
    rows = (len(parts) + cols - 1) // cols
    fig, axes = plt.subplots(
        rows, cols, squeeze=False, figsize=(6.1 * cols + 1, 5.35 * rows + 0.7), layout="constrained"
    )
    title = p.get("title") or {
        "agreement": "Mixing energy by model",
        "pairs": "Mixing energy by dopant pair",
        "difference": "Paired energy difference",
    }.get(kind, "Mixing energy")
    methods = p.get("aggregate") or (
        "mean ± SD" if kind == "errorbar" else "individual configurations"
    )
    models = " + ".join(
        str(v).upper().replace("CHGNET", "CHGNet") for v in observations.model.unique()
    )
    modes = ", ".join(observations["mode"].unique()) if "mode" in data else ""
    refs = ", ".join(observations["scheme"].unique()) if "scheme" in data else ""
    fig.suptitle(
        title + "\n" + "   ·   ".join(v for v in [models, modes, refs, methods, unit] if v),
        size=12,
        weight="semibold",
        color="#17364b",
    )
    mappable = None
    if kind not in {"box", "errorbar", "agreement"}:
        cmap, norm = palette(df[z], p)
    output_rows = []
    for ax, (key, part) in zip(axes.flat, parts, strict=False):
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        if key:
            ax.set_title(
                str(key).replace("mace", "MACE-MPA-0").replace("chgnet", "CHGNet 0.3.0"),
                color="#23435a",
                pad=9,
            )
        if kind == "agreement":
            xs = part["mace_" + z]
            ys = part["chgnet_" + z]
            lo = min(xs.min(), ys.min())
            hi = max(xs.max(), ys.max())
            pad = max(0.06 * (hi - lo), 0.01)
            ax.plot(
                [lo - pad, hi + pad],
                [lo - pad, hi + pad],
                "--",
                color="#687d8b",
                lw=1.2,
                label="y = x",
                zorder=1,
            )
            ax.scatter(xs, ys, s=30, alpha=0.78, color="#007984", ec="white", lw=0.4, zorder=2)
            ax.set(
                xlim=(lo - pad, hi + pad),
                ylim=(lo - pad, hi + pad),
                aspect="equal",
                xlabel=f"MACE-MPA-0 ({unit})",
                ylabel=f"CHGNet 0.3.0 ({unit})",
            )
            ax.grid(color="#dae3e7", lw=0.65)
            ax.legend(loc="upper left", frameon=False, title=f"{len(part)} paired configurations")
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.yaxis.set_major_locator(MaxNLocator(6))
        elif kind == "scatter":
            mappable = ax.scatter(
                part[x], part[y], c=part[z], cmap=cmap, norm=norm, edgecolors="white", lw=0.6, s=48
            )
            ax.set(xlabel=x, ylabel=y)
            ax.grid(color="#dae3e7", lw=0.6)
        elif kind in ("box", "errorbar"):
            groups = list(part.groupby(x, observed=True))
            for i, (_key2, g) in enumerate(groups):
                v = g[z].dropna()
                if not len(v):
                    continue
                if kind == "box":
                    ax.boxplot([v], positions=[i], widths=0.55, showfliers=False)
                else:
                    ax.errorbar(
                        i,
                        v.mean(),
                        yerr=v.std() if len(v) > 1 else None,
                        fmt="o",
                        capsize=4,
                        color="#a74727",
                    )
                ax.scatter(
                    np.linspace(i - 0.1, i + 0.1, len(v)) if len(v) > 1 else [i],
                    v,
                    s=18,
                    color="#007984",
                    alpha=0.72,
                )
                output_rows.append(
                    g.assign(n_valid=len(v), mean=v.mean(), std=v.std(), minimum=v.min())
                )
            ax.set_xticks(range(len(groups)), [str(k) for k, _ in groups], rotation=35, ha="right")
            ax.set(xlabel=x, ylabel=label)
            ax.grid(axis="y", color="#dae3e7")
        else:
            grid = part.pivot(index=y, columns=x, values=z).reindex(
                index=sorted(df[y].unique()), columns=sorted(df[x].unique())
            )
            cm = plt.get_cmap(cmap).with_extremes(bad="#e7ecee")
            mappable = ax.imshow(
                grid.to_numpy(float), cmap=cm, norm=norm, interpolation="none", aspect="equal"
            )
            ax.set_xticks(
                range(len(grid.columns)), grid.columns, rotation=35 if kind != "pairs" else 0
            )
            ax.set_yticks(range(len(grid.index)), grid.index)
            ax.set_xticks(np.arange(-0.5, len(grid.columns)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(grid.index)), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.4)
            ax.tick_params(which="both", length=0, pad=6)
            if kind != "pairs":
                ax.set(xlabel=x, ylabel=y)
            if p.get("annotate", grid.size <= 144):
                for (iy, ix), v in np.ndenumerate(grid.values):
                    color = (
                        "#6d858f"
                        if pd.isna(v)
                        else ("white" if np.mean(cm(norm(v))[:3]) < 0.48 else "#152d38")
                    )
                    ax.text(
                        ix,
                        iy,
                        "—" if pd.isna(v) else format(v, p.get("number_format", ".1f")),
                        color=color,
                        ha="center",
                        va="center",
                        fontsize=8,
                    )
    for ax in list(axes.flat)[len(parts) :]:
        ax.set_visible(False)
    if mappable is not None:
        fig.colorbar(mappable, ax=list(axes.flat)[: len(parts)], label=label, shrink=0.78)
    dest = Path(output) if output else (origin.parent / "figures" if origin else Path("figures"))
    dest.mkdir(parents=True, exist_ok=True)
    stem = safe(p.get("name", kind))
    for fmt in p.get("formats", ["png", "svg"]):
        if fmt not in ("png", "svg", "pdf"):
            raise ValueError("Output format: png, svg or pdf")
        fig.savefig(dest / f"{stem}.{fmt}", dpi=200, bbox_inches="tight")
    plotted = pd.concat(output_rows) if output_rows else df
    plotted.to_csv(dest / f"{stem}.csv", index=False, encoding="utf-8-sig")
    (dest / f"{stem}.yaml").write_text(
        yaml.safe_dump(
            {"schema_version": 1, "plot": p, "results": str(origin)},
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf8",
    )
    return fig, plotted
