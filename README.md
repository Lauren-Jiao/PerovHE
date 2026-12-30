# PerovHE

PerovHE is a Python toolkit for explicit substitutions in ABX₃ perovskites. It builds ordered supercells, evaluates them with MACE or CHGNet, and compares mixing energies against composition-matched endmembers.

PerovHE 用一份 YAML 管理母相、位点、掺杂比例、模型和端元。每个构型都保留原子编号映射，可以从结果表追溯到输入结构、计算条件和参照相。

## 安装

使用 Python 3.11 或更高版本。在仓库根目录运行以下命令，先安装结构处理和任务规划所需的依赖。

```bash
git clone https://github.com/Lauren-Jiao/PerovHE.git
cd PerovHE
python -m pip install .
```

## 从一个小算例开始

仓库不附带结构文件。下面的脚本在本地 `runs/demo/` 创建一个理想立方 SrTiO₃ 晶胞，用于演示流程。它会保留已有的同名文件。示例晶格常数为 4.0 Å，不代表弛豫或实验结果。

```bash
python scripts/make_demo.py
perovhe sites -c examples/study.yaml
perovhe plan -c examples/study.yaml --dry-run
perovhe generate -c examples/study.yaml
```

[固定占位示例](examples/study.yaml) 将 5 原子晶胞扩成 2 × 2 × 4 超胞，分别构建一个 Mn 取代和一个 Zr、Mn、Sn、Hf 共掺构型。规划结果应包含 2 个构型、5 个端元，每个模型共 7 项计算。以上步骤无需模型权重。

| 想做的操作 | 入口 |
| --- | --- |
| 从空白配置开始 | `perovhe init --output study.yaml` |
| 改变替换元素和位点 | [固定占位配置](examples/study.yaml) |
| 对多种随机排布做对称性去重 | [随机采样配置](examples/random.yaml) |
| 从候选元素中枚举不同掺杂种数 | [组合枚举脚本](scripts/enumerate_dopants.py) |
| 在 Jupyter 中检查结构和组成 | [交互示例](examples/quickstart.ipynb) |
| 检索数据库 | [Materials Project](examples/mp.yaml) · [OPTIMADE](examples/optimade-mp.yaml) · [COD](examples/cod.yaml) |

## 计算能量

```bash
python -m pip install ".[all]"
perovhe weights -c examples/study.yaml
perovhe doctor -c examples/study.yaml
perovhe run -c examples/study.yaml --resume
```

示例使用 MACE-MPA-0 和 CHGNet 0.3.0。只用一个模型时，保留 `models` 中对应的一项，并安装 `.[mace]` 或 `.[chgnet]`。首次准备 MACE 权重需要网络，也可以在配置中指定本地权重路径。程序检查权重摘要，并按结构与计算协议复用已有结果。

### 枚举多元掺杂

以下命令从 6 种候选元素中选 2 至 6 种，为每个组合生成一个固定排布。共 57 个组合。前面的参数决定元素顺序，位点列表按顺序截取。脚本只写配置，运行计算前可以先检查任务数。

```bash
python scripts/enumerate_dopants.py examples/study.yaml --elements Zr Hf Sn Mn Ge V --sizes 2 3 4 5 6 --indices 2 27 52 77 12 37
perovhe plan -c examples/combinations.yaml --dry-run
```

### 读取结果

运行结束后，终端会显示结果文件的完整路径。将下方的 `RUN_ID` 替换为实际运行目录名。

```bash
python scripts/compare_models.py runs/RUN_ID
perovhe plot -c examples/study.yaml --results runs/RUN_ID/results.csv
```

| 文件 | 内容 |
| --- | --- |
| `results.csv` | 每个构型的总能、实际占位、混合能和状态 |
| `references.csv` | 各端元的权重、能量和贡献 |
| `comparison.csv` | 双模型逐构型对照，由比较脚本生成 |
| `summary.csv` | 按组成和模型汇总的有效结果 |
| `failures.csv` | 计算失败、未收敛和缺少参照的原因 |
| `structures/` | 本地导出的 CIF、POSCAR 和位点映射 |

混合能按各端元的实际子晶格分数配平。负值只表示能量低于所选端元的线性组合。不同参照系之间的结果不可直接比较。

[配置、单位与 Python 接口](docs/guide.md) · [MACE](https://github.com/ACEsuit/mace) · [CHGNet](https://github.com/CederGroupHub/chgnet)

## 测试与构建

```bash
python -m pip install -e ".[dev,plot]"
python -m pytest -q -m "not real"
python -m build
```

真实模型测试需要先安装模型依赖并准备权重。在 Linux 或 macOS 上执行 `PEROVHE_REAL=1 python -m pytest -q tests/test_real.py`。两项测试分别检查单点能、力、应力及固定晶胞和变胞弛豫接口。
