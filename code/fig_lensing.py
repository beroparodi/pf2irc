"""Fig. 7, lower panel: the stacked lensing speeds of isolated late-type galaxies in physical units, with each model
fitted to them (one free speed or mass per bin; Sec. VII E).

    python3 fig_lensing.py      -> fig_lens.png, fig_lens_out.txt

Data: Table 1 of Mistele et al. (2024), late types, four bins of baryonic mass (lensing_stacks.py: radii rescaled from
H0 = 73 to 70, statistical and systematic errors in quadrature, shown as published, without the correlation between
radii). Models, each fitted to each bin over 50 kpc - 1 Mpc: our curve with the seed used up at the epoch LCDM assembly
gives these disks and the later LCDM infall (orange, solid); a flat line (gray, dotted); the LCDM halo with its infall
region and the surroundings of an average halo (DK14 with outer term, 0.2 dex mass scatter, z = 0; lensing_lcdm.py;
blue, dashed). Colors as in Figs. 6 and 7 (upper panel).
"""
import io, contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
with contextlib.redirect_stdout(io.StringIO()):
    from lensing_stacks import read, fit, SHAPES
    from lensing_lcdm import fit_lcdm, vc_stack

plt.rcParams.update({"font.size": 8.5, "savefig.bbox": "tight", "figure.dpi": 150})
C_OURS, C_CDM, C_FLAT = "#eb6834", "#2a78d6", "0.45"
OURS = "seed used up at the LCDM epoch, later accretion"
d = read()
fig, axs = plt.subplots(2, 2, figsize=(3.45, 3.0), sharex=True)
Rm = np.geomspace(45, 1150, 200)
out = ["bin: fitted v (ours) [km/s], v (flat), log M200c (DK14 with outer term); chi2 ours / flat / DK14"]
for b in range(1, 5):
    a = axs.flat[b - 1]
    R, Vd, s = d[("LTG", b)]
    vo, co = fit(R, Vd, s, SHAPES[OURS]); vf, cf = fit(R, Vd, s, SHAPES["flat"])
    lg, cl = fit_lcdm(R, Vd, s, 0.0, True, 0.2)
    a.axvspan(300, 1150, color="0.95", lw=0, zorder=0)
    a.errorbar(R, Vd, yerr=s, fmt="o", ms=2.6, color="0.15", ecolor="0.35", elinewidth=0.7, capsize=0, zorder=6,
               label="lensing stacks")
    a.plot(Rm, vo*SHAPES[OURS](Rm, vo), color=C_OURS, lw=1.5, zorder=4, label="this model")
    a.plot(Rm, vc_stack(Rm, lg, 0.0, True, 0.2), color=C_CDM, lw=1.2, ls="--", zorder=3,
           label=r"$\Lambda$CDM halo with infall region")
    a.plot(Rm, np.full_like(Rm, vf), color=C_FLAT, lw=1.0, ls=":", zorder=2, label="flat line")
    out.append(f"bin {b}: {vo:.1f}, {vf:.1f}, {lg:.2f}; chi2 {co:.1f} / {cf:.1f} / {cl:.1f} ({len(R)} radii)")
    a.set_xscale("log"); a.set_xlim(45, 1150); a.set_ylim(vf - 105, vf + 75)
    a.text(0.04, 0.05, f"mass bin {b}", transform=a.transAxes, fontsize=6.4, color="0.3", ha="left", va="bottom")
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
