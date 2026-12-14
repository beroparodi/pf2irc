"""Fig. 7, lower panel: the stacked lensing speeds of isolated late-type galaxies in physical units, with each model
fitted to them (one free speed or mass per bin; Sec. VII E).

    python3 fig_lensing.py      -> fig_lens.png, fig_lens_out.txt

Data: Table 1 of Mistele et al. (2024), late types, four bins of baryonic mass (lensing_stacks.py: radii rescaled from
H0 = 73 to 70); error bars: statistical and systematic errors in quadrature, as published. Models, each fitted to
each bin over 50 kpc - 1 Mpc with the covariance between radii (lensing_stacks.read): our curve with the seed used up at the epoch LCDM assembly
gives these disks, the later LCDM infall and the surroundings of an average halo, as for the LCDM halo
(outer_curve.ours_surroundings; orange, solid); a flat line (gray, dotted); the LCDM halo with its infall
region and the surroundings of an average halo (DK14 with outer term, 0.2 dex mass scatter, z = 0; lensing_lcdm.py;
blue, dashed). Colors as in Figs. 6 and 7 (left panel). All panels share one velocity axis from zero, so that the
scatter is not magnified. Each panel is labeled with its bin of baryonic mass, log10(M_b/Msun) = [9.0, 10.5, 10.8, 11.1,
11.5], as published (Mistele et al. 2024, Sec. 2; masses for their H0 = 73, which would add 0.04 dex for H0 = 70).
"""
import io, contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
with contextlib.redirect_stdout(io.StringIO()):
    from lensing_stacks import read, fit, SHAPES, err
    from lensing_lcdm import fit_lcdm, vc_stack

plt.rcParams.update({"font.size": 8.5, "savefig.bbox": "tight", "figure.dpi": 150})
C_OURS, C_CDM, C_FLAT = "#eb6834", "#2a78d6", "0.45"
OURS = "seed used up at the LCDM epoch, with surroundings"
BINS = ["9.0\u201310.5", "10.5\u201310.8", "10.8\u201311.1", "11.1\u201311.5"]   # Mistele et al. (2024), Sec. 2
d = read()
fig, axs = plt.subplots(2, 2, figsize=(3.45, 3.0), sharex=True, sharey=True)
Rm = np.geomspace(45, 1150, 200)
out = ["bin: fitted v (ours) [km/s], v (flat), log M200c (DK14 with outer term); chi2 ours / flat / DK14"]
for b in range(1, 5):
    a = axs.flat[b - 1]
    R, Vd, s = d[("LTG", b)]
    vo, co = fit(R, Vd, s, SHAPES[OURS]); vf, cf = fit(R, Vd, s, SHAPES["flat"])
    lg, cl = fit_lcdm(R, Vd, s, 0.0, True, 0.2)
    a.axvspan(300, 1150, color="0.95", lw=0, zorder=0)
    a.errorbar(R, Vd, yerr=err(s), fmt="o", ms=2.6, color="0.15", ecolor="0.35", elinewidth=0.7, capsize=0, zorder=6,
               label="lensing stacks")
    a.plot(Rm, vo*SHAPES[OURS](Rm, vo), color=C_OURS, lw=1.5, zorder=4, label="this model, with surroundings")
    a.plot(Rm, vc_stack(Rm, lg, 0.0, True, 0.2), color=C_CDM, lw=1.2, ls="--", zorder=3,
           label=r"$\Lambda$CDM halo, with surroundings")
    a.plot(Rm, np.full_like(Rm, vf), color=C_FLAT, lw=1.0, ls=":", zorder=2, label="flat line")
    out.append(f"bin {b}: {vo:.1f}, {vf:.1f}, {lg:.2f}; chi2 {co:.1f} / {cf:.1f} / {cl:.1f} ({len(R)} radii)")
    a.set_xscale("log"); a.set_xlim(45, 1150); a.set_ylim(0, 330)
    a.text(0.04, 0.06, r"$\log(M_{\rm b}/M_\odot)$ = " + BINS[b - 1], transform=a.transAxes, fontsize=6.4,
           color="0.3", ha="left", va="bottom")
    a.set_xticks([100, 300, 1000]); a.set_xticklabels(["100", "300", "1000"])
    a.tick_params(labelsize=7)
    a.grid(True, which="major", color="0.9", lw=0.6); a.set_axisbelow(True)
for a in axs[1]: a.set_xlabel("radius $R$ [kpc]", fontsize=7.5)
for a in axs[:, 0]: a.set_ylabel(r"$v_c$ [km s$^{-1}$]", fontsize=7.5)
h, l = axs.flat[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=6.4, loc="upper center", ncol=2, handlelength=1.9, columnspacing=0.8,
           labelspacing=0.2, bbox_to_anchor=(0.53, 1.06))
fig.tight_layout(h_pad=0.4, w_pad=0.6)
fig.savefig("fig_lens.png", dpi=300)
open("fig_lens_out.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
