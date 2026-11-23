# Implementation decisions

Choices not fixed by the project brief, in the order they were made.

## Setup
- **Python 3.11.9**, versions pinned in `requirements.txt` as installed on 2026-11-23.
- **Output redirection.** `--smoke` writes to `outputs/smoke/<run_name>/`; robustness runs
  (`run_name != main`) write to `outputs/robustness/<run_name>/`. Data inputs are shared.
- **Config overrides.** Robustness variants are small YAML files in `configs/` that are merged
  recursively over `config.yaml` (`--override configs/w1000.yaml`).
- **LaTeX tables** are written by a small helper (booktabs) to avoid the jinja2 dependency of
  `DataFrame.to_latex`.
