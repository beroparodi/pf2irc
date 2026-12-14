# Growing a dwarf galaxy analytically: from a primordial fluctuation to its rotation curve

Code, data and the interactive tool accompanying

> B. R. Parodi, *Growing a dwarf galaxy analytically: from a primordial fluctuation to its rotation curve*, submitted to Phys. Rev. D (14 Dec 2026)

Section, figure, table and equation numbers below refer to the paper as submitted to Physical Review D (version of 14 December 2026); "SM" is its Supplemental Material (Secs. S1–S12, Figs. S1–S5, Tables S1–S5). Versions up to 1.3.3 of this repository accompanied an earlier, longer version of the paper, and comments inside some of the older scripts still use its numbering (Sect. 5.3, App. F, ...); the tables below give the numbering of the PRD paper.

## Grow a Dwarf Galaxy (interactive)

Open **https://beroparodi.github.io/pf2irc/** in any browser, or download `index.html` and open it locally (no installation needed).
Set the flat speed *v*, the spin λ, the redshift at which growth ends, the feedback ε and the profile exponent *n*, and grow any of the 79 SPARC dwarfs of the paper. Each galaxy opens at its best fit (its own *v*, the median spin, ε = 0 and the end of growth that gives its fitted core), from which other values can be tried; the button “Best fit” returns there. A clock dial shows when growth ends: cosmic time and redshift on the rim, the core gradient *v*/*r*<sub>c</sub> on the face, one hand for the model and one for the chosen galaxy, and the range of the 79 dwarfs (Secs. V A and VI C).

## Code (`code/`)

Run the scripts from the `code/` folder with Python 3 (numpy, scipy, matplotlib; the versions used are pinned in `code/requirements.txt`). `python3 run_all.py` runs all of them in order and reports failures (`--quick` skips the mock calibrations and the slow halo fits with baryons; `shells/edge_terms.py` runs only if the collisionless shell run `shells/run_seed035.pkl` exists, see `shells/` below). The numbers of the ΛLTB check of Sec. III (83.6 kpc, *y* = 34.6, *r*<sub>c</sub> = 2.42 kpc) are in `results.txt`, written by `make_figures.py`.

### The model and the data

| file | purpose |
|---|---|
| `recipe.py` | the whole path in 37 lines (Sec. V A): core at the end of growth and today, rotation curve, end of growth from an observed *v* and *r*<sub>c</sub>; used by `fig_grow.py`, `fig_sidm.py` and `seed_center.py` |
| `seed_center.py` | a flat-topped center of the seed (Sec. III B): energy deficit 0.4 *f*, the core and the clock reading for *f* given at the end of growth, and the rise of *v*/*r*<sub>c</sub> for a center of fixed mass (Fig. 6, dashed); output `seed_center_out.txt` |
| `make_figures.py` | Figs. 1, 4 and 5 and Fig. S1, and most numbers of the paper; writes `results.txt` (included, from the run of 14 Dec 2026). It also draws figures of the earlier, longer version that the PRD paper does not use |
| `fig_grow.py` | Fig. 2, the clock (Eq. 18): end of growth against the *v*/*r*<sub>c</sub> seen today, with the range of Table II and the 79 dwarfs, the clock of the truncated isothermal sphere (Iliev & Shapiro 2001; total matter, and the dark-matter halos via `tis_epoch.py`) and a top axis in the density Δ<sub>V/2</sub> of Alam et al. (2002); Fig. 3, the recipe inverted for DDO 154 and NGC 2915; output `fig_grow_out.txt` |
| `seed_profile.py` | how steep a typical seed is: the mean overdensity around a point of the Gaussian ΛCDM field, ⟨δ⟩ ∝ *M*<sup>−0.2</sup> on dwarf scales, against *M*<sup>−2/3</sup> for the seed of (A2) (Secs. III A, III B); output `seed_profile_out.txt` |
| `spin_collapse.py` | effect of the spin on the collapse, with the spin assigned at turnaround or built up by tidal torques (Sec. III A): the centrifugal term that Eq. (5) omits changes the infall speed at halting by 0.4% for the median spin and 1% at the 84th percentile; output `spin_collapse_out.txt` |
| `lag_check.py` | accuracy of the first-order Λ lag of the front, Eq. (9), against exact integration (Sec. III C, SM Sec. S2); output `lag_check_out.txt` |
| `y_band.py` | the core ratio *y* and the end of growth under the open modeling choices, including the NFW-like *n* = 1 and the pseudo-isothermal sphere (Sec. IV A, Table II), and the rise of *v*/*r*<sub>c</sub> from *z* = 0.5 to 2 over all their combinations (Sec. VII C); output `y_band_out.txt` |
| `edge_check.py` | the edge of the settled galaxy (Sec. IV A): a radial dispersion at the front as a loss in the core equation, the end of core growth it implies, the rise of *v*/*r*<sub>c</sub> from *z* = 0.5 to 2 under every modeling choice against the halo models, and the edge of NFW halos in Jeans equilibrium; writes `edge_check_out.txt` |
| `core_energy.py` | what the growing core needs (Sec. VIII): the energy to lift the core, about 0.48 *v*<sup>4</sup>*r*<sub>c</sub>/*G*, against the supernova energy of each dwarf's observed stars (SPARC 3.6 μm profiles), and how much spin moves the inner scale with a cold front (cusp closure) and with the hot front of an NFW halo; writes `core_energy_out.txt` |
| `tacc_mass.py` | when core growth would end if it followed ΛCDM assembly (extended Press–Schechter main-progenitor histories, calibrated so that the median dwarf ends at *z* = 0.64): its mass dependence and the slope *b* ≈ 1.15 it implies, the spread of *v*/*r*<sub>c</sub> it adds, the 35% of the mass gained afterward, and the end epochs of the lensing disks; writes `tacc_mass_out.txt` |
| `tis_epoch.py` | the clock against the truncated isothermal sphere: collapse epochs that the recipe of Iliev & Shapiro (2001) gives for the Burkert halos P18 fitted to the 79 dwarfs, against our end of core growth (Sec. VI C); output `tis_epoch_out.txt` |
| `data_checks.py` | checks of the sample (Sec. VI A, VII A): fits that constrain *v* poorly, fits with the SPARC errors alone, *v*/*r*<sub>c</sub> against distance and angular core size (beam smearing), and the observed median on the galaxies each halo model keeps; output `data_checks_out.txt` |
| `population_check.py` | the distribution of *v*/*r*<sub>c</sub> of the 79 dwarfs against end epochs drawn from ΛCDM main-progenitor histories, spin and errors, with a calibrated Kolmogorov–Smirnov test (Sec. VI C); writes `population_check_out.txt` |
| `vflat_slope.py` | the slope *b* with *v* fixed at the measured flat speed of P18 (54 galaxies) or SPARC (34) and *r*<sub>c</sub> refitted, and its own mock calibration (Sec. VI B, SM Sec. S11, Table S3); writes `vflat_slope_out.txt` |
| `slope_interval.py` | the calibrated interval of *b* for all 79 galaxies from the rank correlation of the mock samples (Neyman construction; SM Sec. S11); writes `slope_interval_out.txt` |
| `c_family.py` | the cored family *u<sub>a</sub>* = 1 + (*ax* − 1)e<sup>−*x*</sup> (*a* = 1: P18): mass excess *c*, core constant, core ratio and end of growth for *c* = 0–0.3 (Sec. IV A, "The role of the mass excess"; SM Sec. S1); output `c_family_out.txt` |
| `robustness.py` | χ² of the fits (Sec. VI A), the slope of *r*<sub>c</sub> ∝ *v*<sup>*b*</sup> for all estimators and subsamples (SM Sec. S11, Table S3), the energy budget (Sec. V B, Table III; SM Sec. S5, Table S1) and the disk test (Sec. VI D, SM Sec. S6); output `robustness_results.txt` |
| `gnfw_check.py` | a generalized NFW profile, ρ ∝ *r*<sup>−γ</sup>(1 + *r*/*r*<sub>s</sub>)<sup>γ−3</sup> with γ = 2 − *n* free, fitted to the total curves of the 79 dwarfs like the other profiles; compared with the P18 family with *n* free (Sec. VI A); output `gnfw_check_out.txt` |
| `mock_calib2.py`, `mock_calib2_summary.py` | mock calibration of the slope test used in the paper: three noise models (scaled, full errors, resampled residual pattern), 1000 samples, binomial intervals (Sec. VI B, SM Sec. S11, Table S4); results `mock2_*.npy`, `mock_calib2_summary.txt` |
| `mock_calib.py`, `mock_calib_summary.py` | the first calibration, independent noise scaled to χ²<sub>ν</sub>; results `mock_calib_*.npy`, `mock_calib_summary.txt` |
| `rar_check.py` | the radial acceleration relation and the MOND central surface density relation, the peak acceleration of P18 against *g*<sub>†</sub> (Sec. VI B, SM Sec. S10); output `rar_check_out.txt` |
| `compactness_check.py` | *v*/*r*<sub>c</sub> against the central surface brightness of the disk where dark matter dominates at *r*<sub>c</sub>, and for the dark matter alone after subtracting the baryons of the SPARC mass models (Sec. VI D; row "dark matter alone" of Table IV); output `compactness_check_out.txt` |
| `r1_size.py` | the stellar threshold size *R*<sub>1</sub> (radius where Σ<sub>*</sub> = 1 M<sub>⊙</sub> pc<sup>−2</sup>) against *r*<sub>c</sub> and *R*<sub>d</sub> (SM Sec. S6); output `r1_size_out.txt` |
| `checks_sec6to8.py` | further numbers not printed by `make_figures.py`: the epoch for other spins and calibrations (Sec. VI C), *y* and the epoch for *n* = 1.76 (SM Sec. S7), the pericenter of a shell falling into the settled galaxy (SM Sec. S8), the mass excess and central surface density implied by the radial acceleration relation (Sec. VI B, SM Sec. S10) |
| `seed_early.py` | how small the seed of the example galaxy was early on: its mean overdensity at recombination (0.25%, 1% in its inner tenth) and at z = 100, 30, 10, and the comoving size of the seed (Sec. III B, "A picture"); output `seed_early_out.txt` |
| `lensing_check.py` | circular speed of the excess mass beyond the accretion front, and the front today, for comparison with stacked weak lensing (Secs. VII E, IX); output `lensing_check_out.txt` |
| `outer_resid.py` | stacked outer residuals of P18 and the pseudo-isothermal sphere (SM Sec. S1); output `outer_resid_out.txt` |
| `urc_bhatia.py` | the extended URC of Bhatia et al. (2026; coadded SPARC curves in units of *R*<sub>opt</sub> = 3.2 *R*<sub>d</sub>, out to about 1.85 *R*<sub>opt</sub>) against the IRC of our dwarfs, binned like theirs by *V*<sub>opt</sub>, and the deviation of all 964 points from the IRC against *R*/*r*<sub>c</sub> (Sec. VI A); output `urc_bhatia_out.txt` |
| `fit_exponent.py` | fits the generalized profile with *v*, *r*<sub>c</sub> and *n* free (SM Sec. S7); outputs `fit_exponent_out.txt`, `fit_exponent_results.csv` |
| `n_vflat.py` | the free exponent *n* with *v* tied to an independent flat speed (SM Sec. S7, Table S2); outputs `n_vflat_out.txt`, `n_vflat_results.csv` |
| `fig_nfree.py`, `fig_ddo161.py`, `fig_alpha.py` | Figs. S2, S3 and S4 |
| `baryon_share.py` | baryon share of *V*² at *r*<sub>c</sub> (daggers in Table S5); output `baryon_share_out.txt` |
| `make_table.py` | Table S5 (the 79 galaxies, SM Sec. S12) |
| `shells/` | one-dimensional collisionless shell runs (SM Secs. S8, S9): `shells.py`, `driver2.py` (runs), `analyse2.py`, `fig.py` (Fig. S5, written as `shells_profile.png`), `selfsim_check.py`, `vc_check.py` and `edge_terms.py` (energy, radial dispersion and surface term of the halted matter at the front, SM Sec. S5 A) with their outputs. `shells2.py`, `shells3.py`, `driver3.py`, `driver4.py`, `analyse3.py` are exploratory transport experiments not used in the paper; `shells3.py` still has the initial cycloid of the first code version |
| `sparc_data/` | SPARC rotation curves, the fits used in the paper and the out-of-sample curves |
| `lensing_data/` | Table 1 of Mistele et al., Astrophys. J. Lett. 969, L3 (2024), machine-readable version, unchanged (CC BY 4.0); `covariance/README.txt` describes the covariance matrices of the same speeds provided by T. Mistele (Dec 2026), which the paper's fits use; the matrices themselves are not in this repository but are available from T. Mistele on request; without them the code falls back to diagonal errors |

### Comparison with halo models (Sec. VII)

All halos are fitted with the P18 profile exactly as the data (Sec. VII A).

| file | purpose |
|---|---|
| `sidm_compare.py` | CDM halos (NFW, concentrations of Dutton & Macciò 2014 at each redshift) and SIDM halos (parametric model of Yang et al., age 0.75 *t*(*z*)) without baryons: slope *b* and *v*/*r*<sub>c</sub> against redshift (Sec. VII C; lines of Fig. 6; Table IV); output `sidm_compare_out.txt` |
| `sidm_baryons.py` | SIDM (isothermal Jeans model) and CDM halos around each galaxy's own baryons (Sec. VII B; Table IV; square in Fig. 6); outputs `sidm_baryons_out.txt`, `sidm_baryons_pred.csv`. The slowest script: allow well over ten minutes |
| `sidm_branch.py` | SIDM with baryons on the denser branch of the isothermal matching instead of the cored one (Sec. VII A); output `sidm_branch_out.txt` |
| `corenfw_baryons.py` | CDM with feedback cores (coreNFW of Read et al. 2016) around each galaxy's own baryons (Sec. VII B; Table IV); outputs `corenfw_baryons_out.txt`, `corenfw_baryons_pred.csv` |
| `corenfw_track.py` | coreNFW halos without baryons seen at redshift *z* (Sec. VII C; brown line and band of Fig. 6); output `corenfw_track_out.txt`; run `corenfw_baryons.py` first |
| `outer_curve.py` | where the flat curve ends: our model against CDM and SIDM halos of the same inner *v* (Sec. VII E); also `ours_surroundings`, our curve as the matter halted by today plus the outer term of Diemer & Kravtsov (2014), the infalling matter and neighbors of an average halo, as for the ΛCDM halo; output `outer_curve_out.txt` |
| `lensing_stacks.py` | our curve, scaled to each galaxy's *v*, fitted with the covariance between radii (statistical covariance from T. Mistele plus the published systematic errors), against the stacked weak-lensing circular speeds of isolated KiDS galaxies (Mistele et al. 2024, Table 1; late types, early types, all; radii rescaled from *H*<sub>0</sub> = 73 to 70 km/s/Mpc, fit range 50 kpc – 1 Mpc, statistical and systematic errors in quadrature, no covariances between radii yet): χ² per mass bin for a flat line and for our curve with the seed used up at *z* = 0.6 or at the epoch ΛCDM assembly gives these disks, followed by the later, less bound infall of ΛCDM, by nothing, or by accretion at the seed's energy until today, and with the surroundings of an average halo; χ² bin by bin split into the parts inside and beyond 300 kpc; fronts frozen at other epochs; CDM halos fitted the same way (NFW with the Dutton & Macciò concentration or a free one, generalized NFW with a free inner slope); the correlation factor estimated from the published averaged speeds; and the baryonic masses and speeds of our dwarfs against the lensing bins (Sec. VII E); output `lensing_stacks_out.txt` |
| `lensing_lcdm.py` | ΛCDM halos with their infall region and surroundings (Diemer & Kravtsov 2014 profile: truncated Einasto with or without its outer term; CDM concentrations; halo masses scattered by 0.2 dex in each bin) fitted to the same stacks over 50 kpc – 1 Mpc and 50–300 kpc, where the isolation of the lenses is certain (Sec. VII E); our curve without and with the same surroundings; the heaviest bin at about 1 Mpc in all three samples against both curves; also the same halo for the dwarf of Fig. 7, left (*v* = 73 km/s), against NFW and our curve; output `lensing_lcdm_out.txt` |
| `fig_lensing.py` | Fig. 7, right: the stacks of late-type galaxies in physical units, one panel per mass bin, labeled with its bin in log *M*<sub>b</sub> as published, with our curve and the ΛCDM halo, both with the surroundings of an average halo, and a flat line, each fitted to each bin (`fig_lens.png`); output `fig_lens_out.txt` |
| `fig_sidm.py` | Fig. 6 and Fig. 7, left (`fig_sidm.png`, `fig_outer.png`); Fig. 6 includes our clock for a flat-topped seed center of fixed mass (1% of the mass inside the front at *z* = 0.5, Sec. III B); writes the published lower limits on *v*/*r*<sub>c</sub> at *z* ≳ 1 (Sec. VII D) to `fig_sidm_limits_out.txt` and the radii reached by the SPARC curves of the dwarfs with *v* = 55–95 km/s (gray band and ticks of Fig. 7) to `fig_outer_out.txt`; needs the outputs of `sidm_baryons.py` and `corenfw_baryons.py` |

## Supplementary notes (`notes/`)

These notes were written for the earlier, longer version of the paper, and their section numbers refer to it. The PRD paper and its Supplemental Material are self-contained and do not cite them; they remain here as background. Each note has its PDF, LaTeX source and code.

| folder | topic |
|---|---|
| `tophat_note/` | two pictures of one top hat (shell and density), the mean density of the seed, and the nested top hats at one and two moments with the density profile |
| `splashback_note/` | splashback and the accretion front |
| `halting_settling/` | Part I: why the shells do not halt by themselves (force balance, angular momentum, star formation and supernovae, harmonic motion) and test particles in flattened and triaxial potentials; Part II: what the settling into a core requires (P18 as a rearranged singular isothermal sphere, distribution functions, energy distribution) |
| `seed_disc/` | Part I: the disk that the seed's own angular momentum would make; Part II: how the gas settles into it, with inflow paths on logarithmic spirals |
| `u_origin/` | the factor *u* of P18: the critically damped equation and its regular family, the disk representation *u* = 1 − μ″, first-order mass conservation and the second-order excess, the anisotropy P18 requires; the disk in the collapse, the mass budget, and two burst experiments that do not produce P18; subfolder `u_oscillator/`: the earlier, more detailed note on the differential equation and the bursts in the self-similar shells, with run files |

## Data

The rotation curves are from SPARC (Lelli, McGaugh & Schombert 2016, AJ 152, 157; http://astroweb.cwru.edu/SPARC/); please cite that paper when using them.

## How to cite

See `CITATION.cff` or the Zenodo record (DOI badge on the repository page).

## Licence

Code: MIT licence (see `LICENSE`). Text, figures and derived tables: CC BY 4.0.
