# PerovHE

PerovHE is a Python toolkit for studying substitutional doping in ABX₃ perovskites. It builds ordered supercells, calculates energies with MACE or CHGNet, and computes mixing energies relative to endmembers weighted by composition.

## Installation

Clone the repository, then choose either pip or Conda. Run the installation commands from the repository root.

```bash
git clone https://github.com/Lauren-Jiao/PerovHE.git
cd PerovHE
```

### Install with pip

PerovHE requires Python 3.11 or later. The commands below create an isolated environment with Python 3.11.

**Linux and macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

With the environment active, choose one installation command. Each option includes the core tools for structure generation and calculation planning.

| Components | Command |
| --- | --- |
| Core tools only | `python -m pip install .` |
| Core tools and plotting | `python -m pip install ".[plot]"` |
| MACE and plotting | `python -m pip install ".[mace,plot]"` |
| CHGNet and plotting | `python -m pip install ".[chgnet,plot]"` |
| MACE, CHGNet, and plotting | `python -m pip install ".[all]"` |

Both model backends require PyTorch 2.6.0. The MACE package and its pretrained weights are distributed separately. CHGNet includes its pretrained weights.

### Install with Conda

The included `environment.yml` creates a Python 3.11 environment with PerovHE, both model backends, plotting libraries, and development tools.

```bash
conda env create -f environment.yml
conda activate perovhe
```
