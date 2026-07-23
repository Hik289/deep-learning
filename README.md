# Deep Learning Research Workspace

<p align="center">
  <a href="#license"><img src="https://img.shields.io/badge/license-pending-0E7C66.svg" alt="License"></a> <a href="#paper-or-reference"><img src="https://img.shields.io/badge/paper-reference-1F4E79.svg" alt="Paper or reference"></a> <img src="https://img.shields.io/badge/language-Python-3776AB.svg" alt="Python">
</p>

<p align="center">
  <strong>Time-series, feature-selection, and transformer-style models for applied forecasting research.</strong>
</p>

<p align="center">
  <img src="assets/readme-figure.png" alt="Deep Learning Research Workspace overview" width="100%">
</p>

The overview figure presents the repository as an applied modeling stack: clean data, select features, train specialized architectures, and compare results through repeatable experiments.

## Overview

Deep Learning Research Workspace collects model families and utilities used across time-series forecasting, feature selection, and financial modeling experiments. The code is organized around reusable model folders and project-specific research tracks.

## What Is Included

- `feature_selector.py`: feature screening and selection utilities.
- `dqac_sxy.py`: data-quality and cleaning helpers.
- `HIST/`, `IGMTF/`: model-specific research folders.
- `spacetimeformer/`, `transformer/`: sequence modeling architectures and experiments.
- `qlib/`: quant research tooling integrated into the workspace.

## Quick Start

1. `git clone git@github.com:Hik289/deep-learning.git`
2. `python -m venv .venv && source .venv/bin/activate`
3. `python -m pip install -U pip numpy pandas scipy scikit-learn matplotlib torch`
4. Choose the model folder that matches the experiment, then run its local scripts or notebooks with the needed data paths.

## Suggested Workflow

1. Start with the smallest runnable script or notebook listed above.
2. Keep raw data paths and credentials outside the repository.
3. Save generated figures, tables, and reports under the existing result folders.
4. When an experiment becomes stable, record the exact data window, parameters, and command used to reproduce it.

## Repository Map

- `assets/readme-figure.png`: README overview figure.
- Project scripts and notebooks: core research entry points.
- Result or report folders: generated artifacts used for analysis and review.

## Paper or Reference

No external paper link is currently attached to this project. For now, the code, notebooks, and notes in this repository are the primary reference artifact.

## License

No explicit license file is included yet. Add one before public reuse, redistribution, or package release.

## Maintenance Notes

- Add a pinned environment file if this project is prepared for external installation.
- Keep large datasets outside Git and document where each script expects them locally.
- Prefer small, named experiment outputs over overwriting shared result files.
