# Heliostat inverse-rendering benchmark

Code and archived outputs for the paper

> **Fitting the light without recovering the shape: a pre-registered field benchmark of physics-based inverse rendering**
> Wei Chen Ng, Qiyi Xie, Yan Kang Lee, Nur Afifah Binti Kamaruzaman, Hakim Qaid Abdullah Abdulrab, Wei Hown Tee, Jian Ding Tan. *Manuscript under review.*

The study evaluates physics-based differentiable inverse rendering of heliostat mirror surfaces on field data from the PAINT database. Reconstructions are made with the ARTIST ray tracer and scored against deflectometry. Every confirmatory analysis was fixed before the held-out Test set was unsealed. The results, and the limits on what they support, are given in the paper; this repository does not restate them.

## Pre-registration and code provenance

- **Pre-registration.** The Test protocol, frozen null-model tables and frozen models are time-stamped on Zenodo: [doi:10.5281/zenodo.25318742](https://doi.org/10.5281/zenodo.25318742).
- **Frozen code.** The code as frozen before unsealing (development commit `eba89ea`) is inside that bundle, and the bundle's SHA-256 is listed in the paper.
- **Post-unsealing fixes.** Two engineering fixes were made after unsealing (development commits `67f7c7d`, `d5aaebf`). Their complete diffs are in the paper's Supplementary Information.
- **Git history.** This repository is a clean snapshot of the development repository at submission and does not include its git history, so the commit hashes above refer to that history.
- **Code is verbatim.** Source files are copied without editing, so they can be compared against the frozen bundle. As a result:
  - Comments and docstrings cite the pre-registration decision record by entry, e.g. `LEDGER.md v6.9 Open #6` or `Settled #5`. These identify which registered rule a piece of code implements. Those entries are dated decisions in the decision record, and the pre-unsealing snapshot of that record is part of the Zenodo bundle.
  - Paths such as `docs/OPEN9_TEST_PREREG_DRAFT.md` point to protocol documents that are distributed in that bundle rather than here.

## Repository layout

```
scripts/    preprocessing, inversion, receiver propagation, statistics, figures
tests/      unit tests (python -m unittest)
slurm/      job scripts used on the GPU cluster (templates; site paths will differ)
envs/       pip freeze of the environments used (macOS CPU; Linux CUDA nodes)
data/
  splits/       the three mirror-level splits (id_random, near_far, east_west)
  clean_pool/   mirror manifests, NURBS fit caches, deflectometry QC exclusion lists
  audit/        PAINT metadata audits used to define the clean pool
results/
  test/         confirmatory Test outputs and verdict files
  open9_null/   frozen null-model and power tables used by the Test analysis
  open8/        Train-set mechanism study and frozen S-2 models
  posthoc_receiver_screening.json, audit_defl_fill_share.json
                descriptive analyses added after unsealing (see below)
  ...           Train/Val outputs from the pre-registered development stages
  archive/2026-12_biased_truth/
                superseded Val outputs computed before the ground-truth degree
                audit (see Methods); kept only because regression tests check
                parity against them; not reported in the paper
```

## Installation

Python 3.11. The exact environments are recorded in `envs/`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r envs/csp-inv-mac-freeze.txt        # macOS / CPU
# or
pip install -r envs/csp-inv-staff17-freeze.txt    # Linux with CUDA
```

The core dependencies are [`ARTIST`](https://github.com/ARTIST-Association/ARTIST) (`artist-csp==2.0.0`), [`PAINT`](https://paint-database.org) (`paint-csp==3.1.0`) and PyTorch `2.15.0`.

## Data

Raw deflectometry scans, calibration images and heliostat metadata come from the PAINT database (<https://paint-database.org>) and are **not redistributed here**; please follow PAINT's terms of use and cite it. This repository ships only derived files (`data/`): split assignments, manifests, NURBS fit caches and QC lists.

To download the raw data for the Train/Val mirrors into `data/clean_pool/<heliostat_id>/`:

```bash
python scripts/download_clean_pool.py
```

The Test mirrors are downloaded by `scripts/run_open9_test_prep.py`, which is sealed (see below).

## Reproducing the figures

Figures 1–6 are drawn only from the archived files in `data/` and `results/`; no GPU and no raw data are needed:

```bash
python scripts/plot_main_figures.py      # writes docs/figures_main/fig*.{pdf,png}
```

`scripts/plot_paper_figures.py` draws an earlier version of the same figures and is kept unchanged.

## Analyses added after unsealing

Both are descriptive. Neither reruns an inversion nor changes a verdict.

- `scripts/posthoc_receiver_screening.py` re-analyses values already stored in `results/test/` and writes `results/posthoc_receiver_screening.json` (Fig. 6c,d and Supplementary Table S7). It needs only the files shipped here.
- `scripts/audit_defl_fill_share.py` estimates the share of filled points in the deflectometry scans and writes `results/audit_defl_fill_share.json` (Supplementary Table S2g). Rerunning it needs network access to PAINT and the raw scans on disk.

## Running the tests

```bash
python -m unittest tests/test_*.py
```

- **Run from a git clone.** `scripts/code_version.py` records the commit SHA in every output, so the tests expect a git checkout.
- **Raw data needed for seven tests.** They read raw PAINT files for mirrors AA23, AA36 and AB44, so they fail with `FileNotFoundError` until the raw data have been downloaded. All other tests run on the files shipped here.

## Test-set scripts are sealed

The scripts that touch the Test set (`scripts/run_open9_test_*.py`) refuse to run unless all of these are given:
- `--allow-test`;
- `--prereg-ref` (the pre-registration DOI);
- a clean git tree, or `CSP_CODE_SHA` set.

They need a CUDA GPU. `slurm/run_open9_test_*.slurm` show the exact invocations that were used. These guards are part of the registered protocol and are kept as they were. The archived outputs of the single confirmatory run are in `results/test/`.

## Citation

Please cite the paper (citation to be added on publication). A `CITATION.cff` is included.

## Licence

Code in this repository: MIT (see `LICENSE`). ARTIST and PAINT are distributed under their own licences.
