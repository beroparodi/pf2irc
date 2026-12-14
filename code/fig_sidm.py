"""Figures of Sec. VII: our clock (fig_sidm.png) and outer curve (fig_outer.png) against CDM and SIDM halos.

    python3 fig_sidm.py      -> fig_sidm.png (left panel), fig_outer.png (right panel)

Left: v/r_c at fixed P18 speed v = 73 km/s against redshift: our model for galaxies still growing at z (median
spin, band: spins of 16-84%, nominal choices of Table 1; dashed: a flat-topped seed center of fixed mass holding 1% of
the mass inside the front at z = 0.5, paper Sec. III B), and CDM/SIDM halos seen at z (sidm_compare.py; dark
matter only, halo age 0.75 t(z)), and CDM with feedback cores (coreNFW, corenfw_track.py; line: core of Read et al.
2016 in disks whose size scales with the halo; band: the four choices of core and size evolution). The black open circle marks the median of the 79 SPARC dwarfs today; the dotted line
reads it on our curve, at the median end of growth z_end; the square marks the median of CDM halos with each
galaxy's own baryons today (sidm_baryons_out.txt). Arrows: published lower limits at z >~ 1 (paper, Sec. VII D),
written to fig_sidm_limits_out.txt; open blue circles: dark-matter-only CDM halos at the halo speeds of the four lensed disks.
Right: circular speed in units of v against radius for v = 73 km/s: our model (inner curve P18 for growth ended at
z = 0.6; flat to the front; beyond it the two bounds of outer_curve.py) and the CDM/SIDM halo of the same inner v
(NFW outside the SIDM core; the SIDM 3 cm^2/g curve inside), and the same CDM halo with its infall region and
the surroundings of an average halo (Diemer & Kravtsov 2014, lensing_lcdm.py). Gray band: radii reached by the SPARC curves of our
dwarfs with v = 55-95 km/s (up to the 84th percentile of their last radius; ticks: each galaxy's last radius), written to
fig_outer_out.txt. The lensing stacks are shown in physical units in the lower panel of Fig. 7 (fig_lensing.py). Palette checked with the dataviz validator, except
the brown of the feedback cores (#9a6a2f), added later and told apart by its long dashes and band.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import recipe
from sidm_compare import q_at, halo_p18, nfw_from_V200, vcirc, sidm_params, tc_gyr, tz
from outer_curve import ours_continuing, ours_ended, ours_seed_lcdm, nfw_curve
from corenfw_track import q_at as q_cnfw

plt.rcParams.update({"font.size": 8.5, "savefig.bbox": "tight", "figure.dpi": 150})
C_OURS, C_CDM, C_S1, C_S3, C_VD, C_FB = "#eb6834", "#2a78d6", "#1baf7a", "#6250d6", "#e87ba4", "#9a6a2f"
V = 73.0
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))

# left: the clock
zs = np.array([0.0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3])   # z = 0-3: the range the test needs
ours = np.array([V/recipe.grow(V, 0.035, max(z, 1e-3))[0] for z in zs])
lo = np.array([V/recipe.grow(V, 0.035*np.exp(0.5), max(z, 1e-3))[0] for z in zs])
hi = np.array([V/recipe.grow(V, 0.035*np.exp(-0.5), max(z, 1e-3))[0] for z in zs])
a = ax[0]
a.fill_between(zs, lo, hi, color=C_OURS, alpha=0.15, lw=0)
a.plot(zs, ours, color=C_OURS, lw=2, label="this model (still growing)")
# the same with a flat-topped seed center of fixed mass M0 (paper, Sec. III B): its energy deficit, 0.4 M0/M of the
# binding energy, acts like a gain eps = 0.4 f in the core equation, with f = M0/M growing back in time as M ~ R_b;
# normalized to f = 1% at z = 0.5
def rc_flat_top(z, f05=0.01, lam=0.035):
    def front(zz):
        t = recipe.t_of_z(zz); l0 = recipe.L3*t**2/recipe.K**2
        Rb = V*t/(recipe.K*(1 + recipe.CL*l0)); return Rb, recipe.L3*Rb**2/V**2
    Rb05, _ = front(0.5); Rb, ell = front(z)
    return Rb/recipe.y_of(lam, ell, 0.4*f05*Rb05/Rb)
flat = np.array([V/rc_flat_top(max(z, 1e-3)) for z in zs])
a.plot(zs, flat, color=C_OURS, lw=1.2, ls=(0, (4, 2)), label="flat-topped seed center")
for lab, sig, col, ls in (("CDM", 0.0, C_CDM, "-"), (r"SIDM 1 cm$^2$/g", 1.0, C_S1, "--"),
                          (r"SIDM 3 cm$^2$/g", 3.0, C_S3, "-."), ("SIDM, $v$-dependent", "vd", C_VD, ":")):
    q = [q_at(z, sig) for z in zs]
    a.plot(zs, q, color=col, lw=1.6, ls=ls, label=lab)
# CDM with feedback cores (coreNFW): band over the four choices, line for Read+16 with sizes scaling with the halo
fb = {(c, sz): np.array([q_cnfw(z, c, sz)[0] for z in zs]) for c in ("full", "read16") for sz in ("scale", "fixed")}
fb_lo = np.min(list(fb.values()), axis=0); fb_hi = np.max(list(fb.values()), axis=0)
a.fill_between(zs, fb_lo, fb_hi, color=C_FB, alpha=0.18, lw=0)
a.plot(zs, fb[("read16", "scale")], color=C_FB, lw=1.6, ls=(0, (7, 2)), label="CDM + feedback cores")
# the SPARC median today, read on the clock: still-growing galaxies had this v/r_c at z_end (the median end of growth)
from scipy.optimize import brentq
import re
MED = 28.7
z_end = brentq(lambda z: V/recipe.grow(V, 0.035, z)[0] - MED, 0.05, 2.0)
a.plot([0, z_end], [MED, MED], ls=":", color="0.35", lw=1.0, zorder=4)
a.plot([z_end], [MED], "o", ms=3.5, color=C_OURS, zorder=6)
a.plot([0], [MED], "o", ms=6, mfc="white", mec="0.15", mew=1.2, zorder=5)
a.annotate("SPARC median today", (0, MED), (0.18, 11.0), fontsize=7, color="0.25",
           arrowprops=dict(arrowstyle="-", color="0.5", lw=0.7, relpos=(0.1, 1.0)))
a.annotate("end of core growth, $z\\approx%.2f$" % z_end, (z_end, MED), (1.0, 15.5), fontsize=6.5,
           color="0.25", va="center", arrowprops=dict(arrowstyle="-", color="0.5", lw=0.7, relpos=(0, 0.5)))
# CDM with each galaxy's own baryons today (median over the sample, sidm_baryons_out.txt)
cdm_b = float(re.search(r"CDM\s+N=\d+: median v/r_c\s+([\d.]+)", open("sidm_baryons_out.txt").read()).group(1))
a.plot([0], [cdm_b], "s", ms=5, color=C_CDM, mec="white", mew=0.8, zorder=5)
a.text(0.08, cdm_b, "CDM with baryons", fontsize=6.5, color="0.25", va="center", zorder=7,
       bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
# published lower limits at z >~ 1 (paper, Sec. VII D); for any density falling outward v/r_c = sqrt(pi G rho(0))
# (i) lensed disks at z ~ 1, Burkert fits (Salucci et al. 2007, MNRAS 382, 652): central dark-matter density rho_0,
#     a lower limit on the total; table values in 1e-23 g/cm^3
G = 4.30091e-6; GCC = 3.0857e21**3/1.989e33*1e-23          # 1e-23 g/cm^3 in Msun/kpc^3
sal = [(0.912, 1.4), (1.056, 0.37), (1.034, 0.64), (1.116, 3.2)]
# (ii) massive disks at z = 1.47 and 2.24 (Lelli et al. 2023, A&A 672, A106): CO rotation speed V at the innermost
#     fitted radius R (arcsec x kpc/arcsec); v/r_c >= (sqrt 3/2) V/R; the lower of the two CO lines is used
lel = [(1.47, 332.0, 0.33*8.68), (2.24, 230.0, 0.28*8.45)]
LIM = [(z, np.sqrt(np.pi*G*r*GCC), "0.45") for z, r in sal] + [(z, 0.5*np.sqrt(3)*V_/R_, "0.1") for z, V_, R_ in lel]
# dark-matter-only CDM halos at the halo speeds of the four lensed disks (Salucci et al. 2007, Table 1: v_0h = 151,
# 104, 166, 101 km/s), instead of v = 73 km/s (referee minor 11): open blue circles
SAL_V = [151.0, 104.0, 166.0, 101.0]
SAL_CDM = [q_at(z, 0.0, vq=vh) for (z, _), vh in zip(sal, SAL_V)]
for (z, _), qc in zip(sal, SAL_CDM):
    a.plot([z], [qc], marker="o", ms=3.6, mfc="white", mec=C_CDM, mew=1.1, ls="none", zorder=8)
for z, q, c in LIM:
    a.plot([z], [q], marker="_", ms=7, mew=1.6, color=c, zorder=9)          # above the blue open circles
    a.annotate("", xy=(z, q*1.28), xytext=(z, q), zorder=9,
               arrowprops=dict(arrowstyle="-|>", color=c, lw=1.0, mutation_scale=6, shrinkA=0, shrinkB=0))
a.text(0.83, 78, "lensed disks,\ndark matter", fontsize=6.2, color="0.4", ha="right", va="center", linespacing=1.0)
a.text(2.02, 158, "massive disks, total", fontsize=6.2, color="0.1", ha="center", va="center")
open("fig_sidm_limits_out.txt", "w").write("".join("z = %.3f  v/r_c >= %.0f\n" % (z, q) for z, q, c in LIM)
    + "".join("lensed disk at z = %.3f, halo speed %.0f km/s: dark-matter-only CDM halo v/r_c = %.1f\n" % (z, vh, qc)
              for (z, _), vh, qc in zip(sal, SAL_V, SAL_CDM)))
a.set_yscale("log"); a.set_xlim(-0.06, 3.06); a.set_ylim(9, 500)
a.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
a.set_xlabel("redshift $z$"); a.set_ylabel(r"$v/r_c$ at $v=73\,$km s$^{-1}$ [km s$^{-1}$ kpc$^{-1}$]")
a.set_yticks([10, 20, 50, 100, 200]); a.set_yticklabels(["10", "20", "50", "100", "200"])
a.grid(True, which="major", color="0.9", lw=0.6); a.set_axisbelow(True)
a.legend(frameon=False, fontsize=6.2, loc="upper left", handlelength=1.8, labelspacing=0.25, ncol=2, columnspacing=0.6)

# right: the outer curve
R = np.geomspace(0.3, 600, 320)
rc06 = recipe.grow(V, 0.035, 0.6)[0]
inner = recipe.irc(R, V, rc06)/V
c1, Rb6 = ours_seed_lcdm(R, V, 0.6)
c2, _ = ours_ended(R, V)
b = ax[1]
# both: the seed used up at z = 0.6, which fixes the core and the seed's front; solid: afterward less bound matter
# adds the LCDM 35% of the mass by today outside the seed's front (Sec. VII E); dashed: nothing after the seed
b.plot(R, np.where(R <= Rb6, inner, c1*inner), color=C_OURS, lw=2, label=r"this model, later $\Lambda$CDM infall")
b.plot(R, np.where(R <= Rb6, inner, c2*inner), color=C_OURS, lw=1.4, ls="--",
       label="this model, nothing after the seed")
# CDM/SIDM halo with the same inner P18 speed
Vg = np.geomspace(20, 160, 30)
vp = np.array([halo_p18(x, 0.0, 0.0)[0] for x in Vg])
V200 = np.interp(V, vp, Vg)
vn, rs = nfw_curve(R, V200)
b.plot(R, vn/V, color=C_CDM, lw=1.6, label="CDM halo (NFW), same inner $v$")
# the same CDM halo with its infall region and the surroundings of an average halo (Diemer & Kravtsov 2014;
# lensing_lcdm.py, one halo, z = 0)
import io as _io, contextlib as _cx
with _cx.redirect_stdout(_io.StringIO()):
    from lensing_lcdm import vc_stack as _vcs
_lgM = np.log10(V200**2*(V200/(10*0.07))/G)
b.plot(R, _vcs(R, _lgM, 0.0, True, 0.0)/V, color=C_CDM, lw=1.3, ls="--", label=r"same, with infall region")
rhos0, rs0, _ = nfw_from_V200(V200, 0.0)
tau = 0.75*tz(0.0)/tc_gyr(rhos0, rs0, 3.0)
rhos, rs_, rc_ = sidm_params(rhos0, rs0, min(tau, 1.0))
Rin = R[R < 3*rs0]
b.plot(Rin, vcirc(Rin, rhos, rs_, rc_)/V, color=C_S3, lw=1.4, ls="-.", label=r"SIDM 3 cm$^2$/g (inside)")
# where the observations of such dwarfs end: last measured radius of the SPARC curves with v = 55-95 km/s
import csv, os
RL = []
for f_ in csv.DictReader(open(os.path.join("sparc_data", "sparc79_fits.csv"))):
    if 55 <= float(f_["v"]) <= 95:
        RL.append(np.loadtxt(os.path.join("sparc_data", "rotmod", f_["name"] + "_rotmod.dat"), ndmin=2)[:, 0].max())
RL = np.array(RL); RLmed, RL16, RL84 = np.percentile(RL, [50, 16, 84])
b.axvspan(0.3, RL84, color="0.93", lw=0, zorder=0)
for r_ in RL:                                    # one tick per galaxy: its last measured radius
    b.plot([r_, r_], [0, 0.045], color="0.45", lw=0.6)
b.text(0.36, 1.18, "observed dwarfs", fontsize=6.5, color="0.35", ha="left", va="top")
open("fig_outer_out.txt", "w").write(
    "Last measured radius of the SPARC curves of the %d dwarfs with v = 55-95 km/s (Fig. 7, gray band and ticks):\n"
    "median %.1f kpc, 16-84%% %.1f-%.1f kpc, farthest %.1f kpc\n" % (len(RL), RLmed, RL16, RL84, RL.max()))
b.axvline(Rb6, color="0.75", lw=0.7, ls=":")
b.text(Rb6*0.93, 1.18, "front of the seed", fontsize=6.5, color="0.35", ha="right", va="top")
b.set_xscale("log"); b.set_xlim(0.3, 600); b.set_ylim(0, 1.25)
b.set_xlabel("radius $R$ [kpc]"); b.set_ylabel(r"$v_c/v$")
b.set_xticks([1, 10, 100]); b.set_xticklabels(["1", "10", "100"])
b.grid(True, which="major", color="0.9", lw=0.6); b.set_axisbelow(True)
b.legend(frameon=False, fontsize=6.6, loc="lower center", bbox_to_anchor=(0.625, 0.03), handlelength=1.7, labelspacing=0.3)
fig.tight_layout(w_pad=1.5)
# the two panels are separate figures in the paper: the clock against halos (Fig. 6, Sec. VII C-D) and the outer
# curve (Fig. 7, Sec. VII E); each is cut from the common canvas so that both keep the same size and fonts
fig.canvas.draw(); rend = fig.canvas.get_renderer()
for a_, name in ((ax[0], "fig_sidm.png"), (ax[1], "fig_outer.png")):
    bb = a_.get_tightbbox(rend).transformed(fig.dpi_scale_trans.inverted()).padded(0.04)
    fig.savefig(name, dpi=300, bbox_inches=bb)
print("fig_sidm.png and fig_outer.png written; front of the seed (z=0.6): %.0f kpc; r_c(z=0.6) = %.2f kpc" % (Rb6, rc06))
print("SPARC median %.1f read at z_end = %.2f; CDM with baryons today: %.1f" % (MED, z_end, cdm_b))
print("feedback cores at z = 0 and 2: %.1f-%.1f and %.1f-%.1f" % (fb_lo[0], fb_hi[0], fb_lo[8], fb_hi[8]))
print("flat-topped seed center (f = 1%% at z = 0.5): v/r_c = %.1f, %.1f, %.1f at z = 0, 0.5, 2; rise 0.5 -> 2: %.2f (singular seed: %.2f)"
      % (flat[0], flat[2], flat[8], flat[8]/flat[2], ours[8]/ours[2]))
