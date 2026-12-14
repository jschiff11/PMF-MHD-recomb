# Final results

`final_results.npz` holds the numbers behind the figures and the text of the paper, so that they can be checked or
re-plotted without regenerating the full pipeline outputs (about 150 GB, not included in the repository).

```python
import numpy as np
r = np.load("paper_data_plots/manuscript_sync/final_results.npz")
i, j = np.unravel_index(np.nanargmax(r["dzstar"]), r["dzstar"].shape)
print(r["dzstar"][i, j], r["B0_pG"][i], r["eps"][j])   # 0.7436, 2685 pG, -0.09
```

## Arrays

| Key | Shape | Contents |
|---|---|---|
| `B0_pG` | 61 | field strengths B₀ in pG |
| `eps` | 25 | spectral tilts ε (−0.01 to −0.25) |
| `z` | 1300 | redshifts, 1900 to 601 |
| `dzstar` | 61 × 25 | shift Δz_* of the peak of the visibility function per unit conformal time, for each field and tilt (Fig. 10, right) |
| `visibility_peak_z` | 61 × 25 | redshift of the perturbed visibility peak |
| `no_field_peak_z` | scalar | redshift of the no-field visibility peak |
| `visibility_no_field` | 1300 | the no-field visibility on `z`, n_H x_e σ_T e^(−τ)/(1+z) in cm⁻¹ (the peak finder needs only its shape) |
| `fig08_xe2_min` | 61 × 25 | most negative Δx_e(z) for each field and tilt (supplementary `08_min_xe2_heatmap.png`) |
| `fig10_deltamrms_1295` | 61 × 25 | clumping factor b = ⟨δ_b²⟩ at z = 1295 (Fig. 10, left) |
| `xe2_eps_m0p1` | 61 × 1300 | Δx_e(z) at ε = −0.1 for every field (Fig. 9, left) |
| `xe2_B2506pG_all_eps` | 25 × 1300 | Δx_e(z) at B₀ = 2506 pG for every tilt (Fig. 9, right) |
| `tb_pairs` | 13 × 2 | field and tilt indices of the 13 baryon-heating cases |
| `xe2_tb_pairs`, `xe2_Tb_tb_pairs` | 13 × 1300 | Δx_e(z) without and with the baryon-temperature coupling (Fig. 15) |
| `dTb2_tb_pairs` | 13 × 1300 | ⟨δ_Tb⁽²⁾⟩(z) (Fig. 14) |

Δz_* uses the same peak finder for the perturbed and the no-field visibility: the zero of the derivative of a cubic
spline through all 1300 redshifts.

`../plots/fig20_y_pieces.npz` holds the pieces of the Compton y of Fig. 16 for the plotted cases (keys
`b{field}_e{tilt}_z`, `_y_drag`, `_y_T`, `_y_T_ion`, `_y_T_temp`: the drag term and the Thomson-heating term with its
ionization and temperature parts).

## How the data set was computed

With the code in this repository, run as described in [`../README.md`](../README.md), on the full grid (61 fields,
69 wavenumbers, 25 tilts; the 13 baryon-heating pairs for Figs. 14–15) and with the moment tables in
`src/pmhd/data/pre_stored_data/`. All settings were at their defaults except `PMHD_ATOL_SCALED=0`, the
transfer-function tolerances in use at the time; with the current default (`1`), Δx_e changes by at most
1.9 × 10⁻⁵ of its maximum and Δz_* by at most 1.8 × 10⁻⁶ (see "Solver tolerances" in [`../README.md`](../README.md)).
