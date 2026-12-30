# 配置与计算约定

## 母相及位点

所有相对路径以配置文件所在目录为基准。使用 `perovhe init --output study.yaml` 创建模板。模板中的空值需要按任务填写。已有文件不会被覆盖。

- `source.provider: local` 可读取 CIF、POSCAR、CONTCAR、VASP 文件或包含这些文件的目录。使用 `source.local_path` 指定位置。多个候选需用 `record_id` 选择。
- `materials_project` 和 `optimade` 提供远端检索。可按化学式、元素、空间群和记录 ID 筛选。`api_key_env` 只填写环境变量名，例如 `MP_API_KEY`。不要把凭据写进文件。
- `perovhe search -c study.yaml` 获取候选。`offline: true` 只读已有缓存，`refresh: true` 重新检索。
- `structure.sublattices` 显式指定 A、B 和 X 的元素，母体计数应为 1∶1∶3。部分占位结构需先转为确定的有序构型。
- `structure.supercell` 可填三个整数、非奇异的整数矩阵，或 `auto`。自动扩胞会根据目标分数和晶格形状选择对角超胞。可用 `max_atoms` 限制规模，只有启用 `allow_approximation` 才采用近似比例。

## 取代方案

`doping.plans` 内的每项都需要唯一的 `id`。也可用 `doping.plans_file` 指向 YAML 列表或 CSV。两种方式选其一。CSV 中的数组和映射写为 JSON。

```yaml
doping:
  sampling: explicit
  plans:
    - id: Mn_one
      site: B
      index_frame: supercell
      indices: [2]
      basis: selected
      fractions: {Mn: "1"}
      assign: {2: Mn}
```

`indices` 和 `assign` 使用从 1 开始的全结构编号。`index_frame: input` 把输入位点的选择应用到所有周期副本，`supercell` 在扩胞后编号。`perovhe sites` 列出输入晶胞中的位点。扩胞后的对应关系见导出的 `site_map.csv`。

`basis: selected` 以选中的位点为分母，`basis: sublattice` 以整个目标子晶格为分母。例如，16 个 B 位中只选一个并将其完全替换，实际端元权重为 1/16。

随机取代可指定 `sampling: random`、`seed` 和 `n_configurations`，并省略 `assign`。对称性去重后，实际返回数可能少于请求数。已有构型可用 `id` 和 `path` 导入。程序将它与未弛豫母体做周期坐标匹配。

## 模型与弛豫

| 配置项 | 含义 |
| --- | --- |
| `calculation.mode` | `single_point`、`relax_atoms` 或 `relax_cell` |
| `device` | `auto`、`cpu` 或 `cuda:0` 等设备 |
| `precision` | 默认 `float32`，MACE 也支持 `float64` |
| `optimizer` | FIRE、BFGS 或 LBFGS |
| `fmax_eV_A`、`stress_tol_GPa`、`max_steps` | 力阈值、变胞应力阈值和最大步数 |
| `workers`、`batch_size` | 工作进程数及每批分配的结构数 |

MACE 使用 `medium-mpa-0`。可通过模型的 `weights_path`、`PEROVHE_MODEL_DIR`、工作目录中的 `models/` 或用户缓存提供权重。CHGNet 0.4.2 库中包含 `0.3.0` 权重。程序在加载前校验文件摘要。

`--resume` 按结构、模型权重、版本、精度、设备和计算设置复用原始能量。未收敛和缺少端元的构型不会进入默认混合能统计。应力顺序为 xx、yy、zz、yz、xz、xy，拉伸为正。

## 端元与单位

`references.scheme` 支持三种模式。

| 模式 | 参照选择 |
| --- | --- |
| `full_substitution` | 在相同母体中分别将目标子晶格换成单一元素 |
| `provided` | 读取 `entries` 中指定的元素、结构路径和相名 |
| `manual` | 显式列出参照、结构路径、相名和权重，并核对元素守恒 |

以相同模型和计算协议得到的整胞能量为基础，各结构先除以自身的化学式单元数。对于完整 ABX₃，化学式单元数等于原子数除以 5。

```text
E_mix = E_doped / N_doped - sum_i(w_i * E_i / N_i)
mix_cell_eV = E_mix * N_doped
mix_meV_fu = 1000 * E_mix
mix_meV_atom = mix_meV_fu / 5
```

单子晶格取代的权重由实际占位确定。多个子晶格同时变化时，需要明确提供配平的参照。缺少唯一参照时仍可查看总能和诊断信息。

## Python 接口

先在仓库根目录执行一次 `python scripts/make_demo.py`，再运行下面的代码。

```python
import perovhe as ph

config = ph.config("examples/study.yaml")
parent, metadata = ph.select(config)
print(ph.sites(parent))
print(ph.plan(config))
folder = ph.generate(config)
print(folder)
```

安装模型依赖并准备权重后，执行 `ph.run(config, resume=True)` 获取运行目录。使用 `ph.plot(config, folder / "results.csv")` 根据结果表绘图。绘图与推理分开执行，调整图表无需重复计算。
