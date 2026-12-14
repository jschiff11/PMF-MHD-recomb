# PMF-MHD-recomb

Numerical pipeline for computing the imprint of primordial magnetic fields (PMFs) on the CMB via perturbations to the recombination history by coupling linearized magnetohydrodynamics (LMHD) to non-local perturbed radiative transfer recombination. Given a magnetic field strength B₀ and spectral index ε, the code propagates MHD perturbations through the tight-coupling and free-streaming regimes, computes the resulting second-order ionization perturbation δxe², and produces the visibility function prefactor used in CMB power spectrum calculations.

Companion code to J. Schiff and T. Venumadhav, *Primordial magnetic fields and modified recombination histories*,
Phys. Rev. D (2026), [doi:10.1103/mq1t-24l4](https://doi.org/10.1103/mq1t-24l4) ([arXiv:2506.16517](https://arxiv.org/abs/2506.16517)); see [Citation](#citation).

The figures of the paper and the numbers behind them are in [`paper_data_plots/`](paper_data_plots/); see
[Reproducing the paper's figures](#reproducing-the-papers-figures).

This branch carries changes that are not yet released and needs rebuilt moment tables; see
[Unreleased changes](#unreleased-changes-branch-l2s1s-standard).

---

## Physics overview

The pipeline models how a stochastic PMF with power spectrum P_B ∝ k^(ε-3) perturbs the photon-baryon fluid prior to and through recombination (z ~ 600–2000). It solves:

1. **MHD transfer functions** — Alfvén and magnetosonic mode ODEs in the tight-coupling regime (TCR) and free-streaming regime (FSR), for both Saha and 3-level-atom (TLA) ionization histories.
2. **Angular averaging** — Integrates over magnetic field orientations (θ ∈ [0, π/2]) to produce isotropically averaged transfer functions.
3. **Boltzmann solver** — Perturbed Lyman-alpha photon distribution incorporating radiative transfer.
4. **Correlation and source functions** — Builds the full two-point statistics of the fluid perturbations.
5. **Second-order ionization** — Solves the ODE for δxe²(z) driven by the PMF source terms.
6. **Visibility function** — Integrates the second-order optical depth and constructs the visibility prefactor that modifies the homogeneous visibility function.

---

## Pipeline stages

The computation proceeds in the following order; each stage reads outputs from the previous one. Every script takes plain positional arguments — a magnetic-field-strength index `bind` and either a wavenumber index `kind` or spectral-index `epsind` — and is designed to be run in parallel across the grid (e.g. via the `slurmloop_*.py` drivers described in `paper_data_plots/README.md`). Output paths are controlled by the `PMHD_OUTDIR` environment variable, read by every script (default: `data/outputs/` relative to the repo root; the paper's own figures are regenerated with `PMHD_OUTDIR=paper_data_plots/data`).

| Stage | Args | Scripts | Outputs (under `$PMHD_OUTDIR/`) |
|-------|------|---------|---------|
| **TFS** | `bind kind` | `TCR_Tfs.py`, `FSR_saha_Tfs.py`, `FSR_TLA_Tfs.py`, `TCR_Tfs_FM.py` | `Tfs/` |
| **ANGAVG** | `bind kind` | `angle_avging_saha.py`, `angle_avging_TLA.py`, `angle_avging_opt_depth.py` | `ang_avg/` |
| **CORRS** | `bind epsind` | `cross_corr_and_source_fncs.py`, `cont_source.py` | `cross_corr/`, `source_fncs/` |
| **XE2** | `bind epsind` | `xe2.py` | `xe2/` |
| **VISIB** | `bind` / `bind epsind` | `opt_depth.py`, `visib_integ.py` | `visib/` |

**Baryon heating (T_b) variant** — a parallel set of stages coupling a baryon-temperature perturbation into the ODEs, run alongside (not instead of) the ones above (they also depend on ANGAVG/CORRS outputs from the main pipeline):

| Stage | Args | Scripts | Outputs |
|-------|------|---------|---------|
| **TFS (Tb)** | `bind kind` | `FSR_TLA_Tfs_Tb.py` | `Tfs/` |
| **ANGAVG (Tb)** | `bind kind` | `angle_avging_TLA_Tb.py` | `ang_avg/Tb/` |
| **CORRS+XE2 (Tb)** | `bind epsind` | `cross_corr_and_source_funcs_Tb.py`, `xe2_Tb.py` | `cross_corr/`, `source_fncs/`, `xe2/` |
| **VISIB (Tb)** | `bind epsind` | `visib_integ_Tb.py` | `visib/` |

---

## Installation

**Requirements:** Python ≥ 3.9. [mamba](https://mamba.readthedocs.io) or [micromamba](https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html) are strongly recommended over plain conda — environment creation is typically 5–10× faster.

### With mamba (recommended)

```bash
# Install mamba into your base conda environment (once)
conda install -n base -c conda-forge mamba

# Create the environment and activate it
mamba env create -f environment.yml
conda activate pmhd

# Install the package in editable mode
pip install -e .
```

### With micromamba (recommended for fresh installs)

```bash
# Install micromamba — see https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html
# Then:
micromamba env create -f environment.yml
micromamba activate pmhd

pip install -e .
```

### With plain conda (slower)

```bash
conda env create -f environment.yml
conda activate pmhd
pip install -e .
```

**Dependencies:** `numpy`, `scipy`, `astropy`, `matplotlib`

---

## Running the pipeline

Scripts can be run locally or submitted to a SLURM cluster. Each physics script is self-contained and accepts command-line arguments.

### Local (single parameter point)

Scripts read `$PMHD_OUTDIR` for where to write/read stage outputs (default `data/outputs/` at the repo root):

```bash
export PYTHONPATH=src
export PMHD_OUTDIR=data/outputs   # or e.g. paper_data_plots/data

# Tight-coupling transfer functions — bind 40, k-mode 30
python src/pmhd/physics/TCR_Tfs.py 40 30

# Free-streaming (TLA) — bind 40, k-mode 30
python src/pmhd/physics/FSR_TLA_Tfs.py 40 30

# Angular averaging (TLA) — bind 40, k-mode 30
python src/pmhd/physics/angle_avging_TLA.py 40 30

# Second-order ionization — bind 40, spectral index 9
python src/pmhd/physics/xe2.py 40 9

# Visibility — bind 40, spectral index 9
python src/pmhd/physics/opt_depth.py 40
python src/pmhd/physics/visib_integ.py 40 9
```

For regenerating the full paper dataset and figures across the whole (bind, kind, epsind) grid via SLURM, see `paper_data_plots/README.md`.

---

## Reproducing the paper's figures

`paper_data_plots/plots/` holds the figure files, and [`paper_data_plots/README.md`](paper_data_plots/README.md) maps
each figure of the paper to its file and plotting script and gives the full regeneration workflow.

- **Numbers behind the figures and the text:** `paper_data_plots/manuscript_sync/final_results.npz` (described in
  [`paper_data_plots/manuscript_sync/README.md`](paper_data_plots/manuscript_sync/README.md)). For example, the largest
  shift of the visibility peak, Δz_* = 0.744 at B₀ = 2685 pG and ε = −0.09, is the maximum of its `dzstar` array.
- **Figure 8** (`18_lyman_alpha_moments.png`) and **Figure 17** (`19_hyrec_saha_3la_psd_lineshape.png`) are computed on
  the fly by `analysis/plot_moments_and_lineshape.py`, with no pipeline data.
- **All other figures** read the full grid of pipeline outputs (about 150 GB, not included in the repository). The
  SLURM drivers in `src/pmhd/physics/` regenerate it stage by stage; then run the plotting scripts in `analysis/`
  with `PMHD_OUTDIR` pointing at the outputs.

---

## Repository structure

```
PMF-MHD-recomb/
├── src/pmhd/
│   ├── cons.py                    # Physical and cosmological constants (Planck18)
│   ├── pars.py                    # Core physics: ionization histories, ODEs, profiles
│   ├── data/
│   │   ├── grids.py               # Grid generators (k, z, θ, B₀, ε)
│   │   ├── tables.py              # Location and provenance check of the moment tables
│   │   └── pre_stored_data/       # Lyman-α moment tables (f₂bars, ā/b̄/c̄) + TABLES_PROVENANCE.json
│   └── physics/
│       ├── TCR_Tfs.py             # Tight-coupling transfer functions
│       ├── FSR_saha_Tfs.py        # Free-streaming TFs (Saha ionization)
│       ├── FSR_TLA_Tfs.py         # Free-streaming TFs (3-level atom)
│       ├── TCR_Tfs_FM.py          # Fast-mode (density-seeded) TCR transfer functions
│       ├── angle_avging_saha.py   # Angular averaging (Saha)
│       ├── angle_avging_TLA.py    # Angular averaging (TLA)
│       ├── angle_avging_opt_depth.py
│       ├── inhomo_moments.py      # Perturbed Boltzmann moments
│       ├── firstOmoments_and_secondO_soln_PRD_fullk.py
│       ├── hompsd.py              # Homogeneous phase-space density
│       ├── cross_corr_and_source_fncs.py
│       ├── cont_source.py         # Continuum source terms
│       ├── xe2.py                 # Second-order ionization δxe²
│       ├── opt_depth.py           # Optical depth
│       ├── visib_integ.py         # Visibility function
│       ├── source_assembly.py     # Cross-correlations and second-order Lyman-α source terms (shared)
│       ├── single_mode_source.py  # Second-order ionization shift for a single (k, θ) mode
│       ├── ode_atol.py            # Component-scaled tolerances for the transfer-function solves
│       ├── theta_pool.py          # Parallel per-angle integration (PMHD_NPROC)
│       ├── assemble_fbars_master.py # Assembles the moment tables from per-redshift chunks
│       ├── slurmloop_*.py         # SLURM drivers for the full grid (see paper_data_plots/README.md)
│       ├── test_table_builder.py  # Smoke test of the moment-table builder
│       └── *_Tb.py                # Baryon-heating (T_b) variants of the above stages
├── analysis/
│   ├── plot_transfer_and_damping.py
│   ├── plot_power_spectra_and_clumping.py
│   ├── plot_xe2_and_visibility.py
│   ├── plot_baryon_heating.py
│   ├── plot_moments_and_lineshape.py
│   └── plot_20keV_*.py            # Supplementary check of neglecting e+e- annihilation (needs a separate run)
├── paper_data_plots/
│   ├── plots/                     # Figure files: the 14 of the paper and 6 supplementary
│   ├── manuscript_sync/           # final_results.npz: the numbers behind the figures and the text
│   ├── theta_converged/           # θ-refined angular averages used for Figure 6
│   ├── data/                      # Full-grid pipeline outputs (not tracked, ~150 GB)
│   └── README.md                  # Figure index and the regeneration workflow
├── data/
│   └── outputs/                   # Default stage-output location (not tracked; used when PMHD_OUTDIR is unset)
├── tests/
├── environment.yml
└── pyproject.toml
```

---

## Pre-stored data

The `src/pmhd/data/pre_stored_data/` directory contains the Lyman-α moment tables: the `f2bars` dictionaries and the
ā, b̄, c̄ interpolation tables read by the TLA, correlation and second-order stages. They are tracked in this repository
(~43 MB). `TABLES_PROVENANCE.json` records the builder settings and the background they were built on, and the code
checks it when it reads the tables.

To rebuild them, run `firstOmoments_and_secondO_soln_PRD_fullk.py` per redshift chunk (driver `slurmloop_fbars.py`)
and assemble the results with `assemble_fbars_master.py`; see step 0 in `paper_data_plots/README.md`.

---

## Citation

If you use this code, please cite:

```bibtex
@article{mq1t-24l4,
  title = {Primordial magnetic fields and modified recombination histories},
  author = {Schiff, Jonathan and Venumadhav, Tejaswi},
  journal = {Phys. Rev. D},
  pages = {},
  year = {2026},
  month = {Aug},
  publisher = {American Physical Society},
  doi = {10.1103/mq1t-24l4},
  url = {https://link.aps.org/doi/10.1103/mq1t-24l4}
}
```

---

## Unreleased changes (branch `l2s1s-standard`)

- **Two-photon rate.** `cons.L2s1s` is 8.2245809 s⁻¹ (Goldman 1989; the value used by RECFAST, HyRec and CLASS) instead
  of the rounded 8.22. The background x_e changes by −1.8e-4 at z = 1200 and −3.4e-4 at z = 1000.
- **Background below z = 201.** The homogeneous x_e and the Saha curve are solved down to z = 90 (`pars._XE_ZSTOP`).
  Before, both ended at z = 201 and everything below was spline extrapolation (x_e off by up to 4e-4 at z = 100, the
  Saha curve negative below z = 200).
- **RECFAST fudge factor, off by default.** `PMHD_FUDGE=1` multiplies the case-B coefficient α_B (and so β_B) by
  F = `PMHD_FUDGE_F` (default 1.14; Seager, Sasselov & Scott 1999) in every calculation. With the fudge on, the
  background, the free-streaming redshifts and the moment tables live in separate files tagged `_fudge<F>`, and each
  set must be built for that setting. Against HyRec, the unfudged three-level atom is within 1 % at z ≥ 1000 but 5–18 %
  high at z ≤ 800; with F = 1.14 it is within 2 % from z = 1300 down to z = 200.
- **Provenance checks.** The background cache records Λ_2s1s, α_B and the fudge factor; the free-streaming cache
  (`zfsarr*.npy`) now has a provenance record and is checked against the background in use; the table check compares
  against the active background and the fudge factor.

**The moment tables in `pre_stored_data/` were built on the previous background, and this branch refuses them** (by
design: the second-order coefficients cancel to 5–7 digits, so tables and background must match). Rebuild them as
described under [Pre-stored data](#pre-stored-data) before running the pipeline on this branch. The `main`
branch corresponds to the published results.
