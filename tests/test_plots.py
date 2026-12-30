import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")
from perovhe.plots import aggregate, pair, plot


@pytest.fixture
def df():
    return pd.DataFrame(
        [
            dict(
                id=f"s{i}",
                configuration_id=str(i),
                composition_id="a" if i <= 1 else "b",
                model=m,
                mode="single_point",
                scheme="provided",
                condition_id="same",
                calculation_id=m + str(i),
                status="failed" if i == 3 else "ok",
                mix_meV_fu=z + j,
                mix_meV_atom=(z + j) / 5,
                x="Ca",
                y="Zn",
                elements="Ca Co Cu Zn",
            )
            for i, z in enumerate([-10, 0, 20, 40])
            for j, m in enumerate(["mace", "chgnet"])
        ]
    )


@pytest.mark.parametrize(
    "kind", ["agreement", "scatter", "heatmap", "difference", "box", "errorbar", "pairs"]
)
def test_figures(tmp_path, df, kind):
    cfg = dict(
        plot=dict(
            kind=kind,
            x="x",
            y="y",
            facet="model",
            aggregate="mean",
            formats=["png", "svg"],
            unit="meV/atom",
        )
    )
    fig, data = plot(cfg, df, tmp_path)
    for ext in ["csv", "png", "svg", "yaml"]:
        assert (tmp_path / (kind + "." + ext)).stat().st_size > 10
    if kind == "agreement":
        assert len(data) == 3 and data["difference"].values == pytest.approx([-0.2] * 3)
    if kind == "heatmap":
        assert data["mix_meV_atom"].tolist() == pytest.approx([1.7, 1.5])
    if kind == "box":
        assert 3 in data.n_valid.values
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_pair_and_group(df):
    d = df[df.status == "ok"]
    with pytest.raises(ValueError, match="Multiple"):
        aggregate(d, ["model", "x", "y"], "mix_meV_fu")
    assert len(pair(d.iloc[1:], "mix_meV_fu")) == 2
    changed = d.copy()
    changed.loc[changed.model == "mace", "condition_id"] = "other"
    with pytest.raises(ValueError, match="comparable"):
        pair(changed, "mix_meV_fu")
