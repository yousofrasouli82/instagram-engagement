# Instagram engagement analysis

How much of an engagement score can we recover from activity measured in the same record?

Individual undergraduate capstone · Python · seven stages

**Dataset** · [Social Media User Analysis](https://www.kaggle.com/datasets/rockyt07/social-media-user-analysis) by rockyt07 on Kaggle · [File and reproduction details](DATA.md)

## Main finding

A model using only activity fields matched the 12-feature model to four decimals. The three lifestyle fields alone explained only 1.33% of held-out variance.

![Held-out feature comparison](docs/ablation.png)

## Run locally

Use Python 3.12 from the repository root. These commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe main.py
```

On Linux or macOS, use `.venv/bin/python` as the interpreter after creating the environment. Use the environment interpreter for all additional commands.

The default run generates 6,000 fictitious rows, prints metrics and writes figures to `outputs/`. Run `python ablation.py` afterwards to compare feature groups on that run. For the original experiment, see [data notes](DATA.md).

## Interpretation

The score formula and sampling process remain unverified. A random split measures reconstruction of the recorded score. It cannot establish future behavior or a causal effect.

[Read the technical report](docs/report.md) · [Inspect the implementation](main.py) · [Review the test](test_main.py)
