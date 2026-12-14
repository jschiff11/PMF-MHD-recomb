# Paper data and plots

The figures of J. Schiff and T. Venumadhav, *Primordial magnetic fields and modified recombination histories*,
Phys. Rev. D (2026), [doi:10.1103/mq1t-24l4](https://doi.org/10.1103/mq1t-24l4), the numbers behind them, and how to
regenerate both with the code in this repository.

## Contents

- `plots/`: the figure files (the 14 of the paper and 6 supplementary ones; see the index below).
- `manuscript_sync/final_results.npz`: the numbers behind the figures and the text, described in
  [`manuscript_sync/README.md`](manuscript_sync/README.md).
- `plots/fig20_y_pieces.npz`: the drag and Thomson-heating pieces of the Compton y of Figure 16.
- `theta_converged/ang_avg_TLA_B315pG_converged.npz`: θ-refined angular averages used for Figure 6 (see
  [Figure 6](#figure-6-θ-grid-convergence) below).
- `data/` (not tracked): the full grid of pipeline outputs, about 150 GB, regenerated as described below.

Helium recombination is included in the transfer-function stage; the perturbed-ionization and Saha response terms are
hydrogen-only, since helium's own perturbed ionization is not tracked.

## Figure index

| Paper | File | Plotting script |
|---|---|---|
| Fig. 1 | `01_damping_length_vs_theta.png` | `plot_transfer_and_damping.py` |
| Fig. 2 | (coordinate diagram, drawn in the manuscript) | |
| Fig. 3 | `03_transfer_scatter.png` | `plot_transfer_and_damping.py` |
| Fig. 4 | `02_stokes_by_evolution_z4500.png` | `plot_transfer_and_damping.py` |
| Fig. 5 | `06_clumping_power_spectrum.png` | `plot_power_spectra_and_clumping.py` |
| Fig. 6 | `05_magnetic_power_spectrum.png` | `plot_power_spectra_and_clumping.py` |
| Fig. 7 | (schematic, drawn in the manuscript) | |
| Fig. 8 | `18_lyman_alpha_moments.png` | `plot_moments_and_lineshape.py` |
| Fig. 9 | `07_xe2_curves.png` | `plot_xe2_and_visibility.py` |
| Fig. 10 | `11_clumping_and_visibility_side_by_side.png` | `plot_xe2_and_visibility.py` |
| Fig. 11 | (diagram, drawn in the manuscript) | |
| Fig. 12 | `12_lmhd_coupling_kernel.png` | `plot_baryon_heating.py` |
| Fig. 13 | `04_fm_amplitude_ratio.png` | `plot_transfer_and_damping.py` |
| Fig. 14 | `16_dTb2_amplitude.png` | `plot_baryon_heating.py` |
| Fig. 15 | `17_pctdiff_xe2_Tb.png` | `plot_baryon_heating.py` |
| Fig. 16 | `20_photon_bath_ydistortion.png` | `plot_baryon_heating.py` |
| Fig. 17 | `19_hyrec_saha_3la_psd_lineshape.png` | `plot_moments_and_lineshape.py` |

Supplementary files (not in the paper): `08_min_xe2_heatmap.png` (largest |Δx_e| over the (B₀, ε) grid),
`09_visibility_shift_heatmap.png` and `10_clumping_heatmap.png` (the two panels of Fig. 10 on their own), all from
`plot_xe2_and_visibility.py`; `13_pctdiff_clumping_Tb.png`, `14_TbTb_power_spectrum.png` and
`15_pctdiff_ionization_Tb.png` (effect of the baryon-temperature coupling on the δ_b and δx_e power spectra), from
`plot_baryon_heating.py`.

## Reproducing the figures

Figures 8 and 17 need no pipeline data: `plot_moments_and_lineshape.py` computes everything on the fly. The other
plotting scripts read the pipeline outputs:
```
export PYTHONPATH=src
PMHD_OUTDIR=paper_data_plots/data PMHD_PLOTDIR=paper_data_plots/plots \
  python analysis/plot_xe2_and_visibility.py
```
The plotting scripts read `PMHD_OUTDIR` (pipeline outputs), `PMHD_PLOTDIR` (where figures are written) and
`PMHD_CACHEDIR` (where the Figure 9 and Figure 16 caches go; use a separate one per data set).

## Regenerating the pipeline outputs

Each stage is a script in `src/pmhd/physics/` that takes a field index `bind` and a wavenumber index `kind` or tilt
index `epsind`. The SLURM drivers in the same directory run them over the grid: one job per field, looping over
`kind`/`epsind` inside the job (`slurmloop_repo.py` and `slurmloop_TLA.py` split each field into chunks of
`PMHD_KCHUNK` wavenumbers). In dependency order:

0. *(Only if the physics of the moment tables changes; the tables ship in `src/pmhd/data/pre_stored_data/`.)*
   `slurmloop_fbars.py all` runs `firstOmoments_and_secondO_soln_PRD_fullk.py` for 130 chunks of 10 redshifts (about
   150 core-hours, 20 GB per job), writing under `PMHD_FBARS_OUTBASE`. Then build the tables:
   `assemble_fbars_master.py --fbars-dir $OUTBASE/fbars/f1bars --out-dir <tables_dir> --f2bars-dir $OUTBASE/fbars/f2bars_dict`,
   and point the pipeline at them with `PMHD_TABLES_DIR`.
1. `slurmloop_repo.py all`: `TCR_Tfs.py`, `FSR_saha_Tfs.py` and `angle_avging_saha.py`, all 61 fields.
2. `slurmloop_TCR_FM.py` (default subset of 7 fields, `bind = 0, 10, …, 60`): the fast-mode transfer functions for
   Figs. 1 and 13. `slurmloop_FSR_z4500.py` (default 3 fields × 7 wavenumbers): the z = 4500 initialization of Fig. 4.
   Both are independent of the other stages.
3. `slurmloop_TLA.py all`: `FSR_TLA_Tfs.py` and `FSR_TLA_Tfs_Tb.py`, all 61 fields (needs step 1).
4. `slurmloop_ang_avg_downstream.py all`: `angle_avging_TLA.py`, `angle_avging_TLA_Tb.py` and
   `angle_avging_opt_depth.py`, all 61 fields.
5. `slurmloop_xe2_visib.py --binds all --epsinds 0-24`: `opt_depth.py` once per field, then `cont_source.py`,
   `cross_corr_and_source_fncs.py`, `xe2.py` and `visib_integ.py` per tilt; 61 fields × 25 tilts.
6. `slurmloop_tb_xe2_visib.py`: `cross_corr_and_source_funcs_Tb.py`, `xe2_Tb.py` and `visib_integ_Tb.py` for the 13
   (field, tilt) pairs of the baryon-heating figures.

After each stage, check that the expected number of output files exists before starting the next.

### Grid

- 61 field strengths `B0`, 5 pG to 5 nG (step 2 uses the subsets above).
- 69 wavenumbers (`k_grid()`), 3 × 10⁻² to 2 × 10⁵ Mpc⁻¹.
- 25 of the 100 tilts in `eps_grid()` (`epsind = 0..24`, ε = −0.01 to −0.25); the baryon-heating figures use 13
  (field, tilt) pairs.
- 17 angles θ in [0, π/2], mirrored to [0, π] for the angular averages.
- 1300 redshifts, z = 1900 to 601.

## Configuration

The drivers read these environment variables (absolute paths; on clusters whose compute nodes cannot see `/tmp`, keep
everything on a shared filesystem) and pass them to the jobs they submit:

| Variable | Meaning | Default |
|---|---|---|
| `PMHD_REPO` | repository root used in the job scripts | the clone the driver is in |
| `PMHD_PYTHON` | interpreter the jobs run | `<repo>/.conda/bin/python` if it exists, else the interpreter running the driver |
| `PMHD_OUTDIR` | pipeline output directory | `<repo>/paper_data_plots/data` |
| `PMHD_TABLES_DIR` | moment tables | `<repo>/src/pmhd/data/pre_stored_data` |
| `PMHD_LOGDIR` | job logs | `$PMHD_OUTDIR/logs` |
| `PMHD_NPROC` | worker processes over θ in `TCR_Tfs.py`, `TCR_Tfs_FM.py`, `FSR_saha_Tfs.py`, `FSR_TLA_Tfs*.py` (set `--cpus-per-task` to match); results are identical to the serial loop | `1` |
| `PMHD_TB_BINDS` | subset of the baryon-heating driver's (field, tilt) pairs, by field | all 13 pairs |
| `PMHD_KINDS`, `PMHD_KCHUNK`, `PMHD_MAX_QUEUED` | TLA driver: wavenumber subset, wavenumbers per job, cap on queued jobs | all, 10, 190 |
| `PMHD_ATOL_SCALED`, `PMHD_ATOL_FRAC`, `PMHD_ATOL_PASSES`, `PMHD_ATOL_LSODA_BUDGET` | component-scaled absolute tolerances in the Saha, TLA and T_b transfer-function solves (`ode_atol.py`; see [Solver tolerances](#solver-tolerances)) | `1`, `1e-3`, `4`, `2400` |
| `PMHD_ODE_METHOD`, `PMHD_TOL_SCALE` | transfer-function solver method and a tolerance multiplier (for convergence tests) | `LSODA`, `1` |

The defaults reproduce the paper. The following switches restore earlier forms of individual terms and exist only for
comparison with previous versions of the code:

| Variable | Effect when changed from its default |
|---|---|
| `PMHD_DOPPLER_TERMS=0` | drops the second-order Doppler/aberration terms in the source `ftot` |
| `PMHD_EQ63_TERM`, `PMHD_A40C_TERM`, `PMHD_GRAV11`, `PMHD_LOS_KERNEL`, `PMHD_DALPHA_FEQ`, `PMHD_ZFS_HE`, `PMHD_TCR_DELTA_B`, `PMHD_TB_INPUTS`, `PMHD_HOMPSD_BB_CENTER` `=0` | each drops one term of the published equations, or restores its earlier approximation: the convective term of Eq. (63), the form of Eq. (A40c), the gravitational term of Eq. (54), the photon-path optical depth of Eqs. (65)–(69), δα_B in δf_eq⁽¹⁾, helium electrons in z_FS, δ_b = 3δ_γ in the tight-coupling era, the T_b chain's own inputs, and the line-centre blackbody boundary of the homogeneous line solution |
| `PMHD_B30_OLD`, `PMHD_ADVLENS_OLD`, `PMHD_DOP_SIGN_OLD`, `PMHD_HPRIME_OLD`, `PMHD_LOCAL_PI2_ZERO` `=1` | earlier coefficients or conventions in Eqs. (B30), (B32)+(B37), the Doppler sign, H′, and the θ = π/2 node of the local three-level-atom comparison |
| `PMHD_XE_BG_OLD=1` | default-tolerance `odeint` background instead of the cached tight solve (the tables are built on the tight one, and the table check is skipped) |
| `PMHD_TB_COEFF_TG=1` | T_γ instead of T_b in the T_b variant's pressure and δα_B response terms |

## Solver tolerances

By default (`PMHD_ATOL_SCALED=1`) the first-order transfer-function solves give each component an absolute tolerance
scaled to its own size (`atol_i = PMHD_ATOL_FRAC × rtol × max|y_i|` from the previous pass, iterated until stable) and
solve the TLA and T_b Alfvén modes at rtol = 10⁻⁶. Without this, the smallest components of weak-field, low-k transfer
functions (δx_e, and at the lowest k also δ, Θ, Φ, which can be 10⁻⁸–10⁻¹² of the magnetic component) are not
resolved. A pass that LSODA does not finish within `PMHD_ATOL_LSODA_BUDGET` seconds is redone with Radau.

The data set behind `final_results.npz` was computed with `PMHD_ATOL_SCALED=0`. Against the default, Δx_e differs by
at most 1.9 × 10⁻⁵ of its maximum and Δz_* by at most 1.8 × 10⁻⁶. The supplementary files 13–15 were drawn with the
scaled tolerances: their low-k percent differences are not resolved without them.

## Notes on individual figures

### Figure 6: θ-grid convergence

The angular averages use a uniform 33-node grid over [0, π] (`theta_gridfull()`, Δθ = π/32), with θ = π/2 on a node.
At θ = π/2 the Alfvén restoring force (∝ cos²θ) vanishes, so that mode stays undamped while oblique angles damp away.
The surviving wedge has angular width ~1/(k v_A), which at high k is far narrower than Δθ, so the spline quadrature
over-weights it and `bxbxbar` saturates at Δθ. In Δ²_B(k) this appears as a flat high-k plateau.

`plot_power_spectra_and_clumping.py` therefore replaces `bxbxbar` and `bybybar` for wavenumber indices 0–18 at
B₀ = 315 pG (the only field this figure plots) with `theta_converged/ang_avg_TLA_B315pG_converged.npz`. These come from
re-solving the transfer functions on a grid that keeps the 17 production nodes and adds 14 geometric bisections toward
π/2, down to 6 × 10⁻⁶ rad; restricted to the production nodes they reproduce the pipeline arrays exactly. Index 18 agrees
with the production value to 0.1–0.7%, so indices 19–68 are used as computed.

The artifact affects only the Alfvén branch. Magnetosonic quantities (`deltamdeltambar`, `xexebar` and their
cross-correlations) converge by k ~ 2 × 10⁴ Mpc⁻¹, because their driving term (∝ sin θ cos θ) also vanishes at
θ = π/2. The correction changes the clumping factor by −0.4% to −0.7% and leaves Figure 5 unchanged.

### Figure 8: parameters

`plot_moments_and_lineshape.py` needs no pipeline data, but several of its inputs appear only as array indices:

| Parameter | Value |
|---|---|
| Wavenumber | `karr[3]` = 3.149052 × 10⁻²⁰ m⁻¹ = **97169.60 Mpc⁻¹** |
| Redshift | `zind = 800` of `z_grid(1900, 600, -1)`, i.e. **z = 1100** (the solver spans z = 1100–1099; the plotted row is z = 1100) |
| Multipole cutoff | `nm = 15`, hierarchy closed at **ℓ = 14** |
| Frequency grid | x in [−1000, +1000] Doppler widths, `steps = 100001`, **dx = 0.02**; plotted over x in [−200, 200] |
| Boundary condition | **non-reflecting closure** at ℓ = nm − 1: the ℓ_max diagonal gets −dx·\|τ_vsh\|·α_(L,1), α_(L,1) = √((L²−1)/(4L²−1)), as in the moment tables |
| Doppler source | the D± bases include the first-order Doppler ℓ = 1 source, +1/2 (m = +1) and +1/6 (m = −1) times (aH/ck) df/dx; at this k, aH/ck ~ 5 × 10⁻⁸ |
| Cosmology | astropy **Planck18**: H₀ = 2.192711 × 10⁻¹⁸ s⁻¹, Ω_m = 0.309660, Ω_Λ = 0.688846, N_eff = 3.046, T₀ = 2.7255 K, Y_p = 0.2454, Ω_b h² = 0.022418 |
| Plotted curves | ℓ = 1 is `p1moms[0, 1::15, 0]`, ℓ = 2 is `p1moms[0, 2::15, 0]`; the `::15` stride is the `nm` interleaving and the trailing `0` selects the first of three basis solutions |

The basis-solution index and the multipole normalization are where an independent implementation is most likely to
pick up an overall amplitude offset while reproducing the shape.

### Figure 10: the visibility-peak shift

Δz_* is the shift of the peak of the visibility function per unit conformal time. Both the perturbed and the no-field
peak are found as the zero of the derivative of a cubic spline through all 1300 redshifts. Over the computed grid the
largest shift is Δz_* = 0.744, at B₀ = 2685 pG and ε = −0.09 (`final_results.npz`, array `dzstar`).

## Practical notes

- The job templates request one CPU (`--cpus-per-task=1`); to run the θ loop in parallel with `PMHD_NPROC`, raise
  `--cpus-per-task` in the template to match. Looping over wavenumbers or tilts inside a job keeps the number of queued
  jobs small.
- On clusters with a per-account limit on queued jobs, a refused `sbatch` is not visible in your own queue.
  `slurmloop_TLA.py` throttles on the whole account's queue (`PMHD_MAX_QUEUED`) and retries refusals;
  `slurmloop_repo.py` keeps at most 180 of its own jobs queued.
- The integrations are stiffest at the strong-field end: `TCR_Tfs_FM.py` and `FSR_TLA_Tfs_Tb.py` are markedly slower
  for the lowest `bind` indices.
- Runtime of the first-order transfer functions per mode (Saha + TLA + T_b) with the default tolerances, measured on
  Intel Xeon Gold 6326 nodes with `PMHD_NPROC=17` and `--cpus-per-task=17`, mean (maximum): 34 s (108 s) at 5 pG,
  37 s (106 s) at 20 pG, 2 min (19 min) at 315 pG, 5–6 min (1.2–1.7 h) at 2.5–2.7 nG and 14 min (2.6 h) at 5000 pG. The
  slowest are the stiffest strong-field modes (k index 0–7), where the Radau fallback takes over. With `PMHD_NPROC=1`
  the 17 angles run serially, about 17× slower. Allow up to 4 h for the stiff strong-field jobs.
- The full set of intermediate outputs takes about 150 GB.
