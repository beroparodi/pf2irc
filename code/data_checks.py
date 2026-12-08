"""Checks of the data asked for by the referee (minor points 29 and 30; Sec. VI A-B).

    python3 data_checks.py      -> data_checks_out.txt

(29) Poorly constrained fits: galaxies whose fitted v has a relative error above 0.3. Medians of v/r_c and of the
     central surface density Sigma = rho(0) r_c = v^2/(pi G r_c), and the maximum-likelihood slope b of the paper
     (robustness.ml_y: intrinsic scatter in log r_c, fit errors with their covariance, distance and inclination
     errors), with and without them.
(13) Halo models with baryons leave out the galaxies for which no halo mass reproduces v: the observed median v/r_c
     on the galaxies each model keeps (sidm_baryons_pred.csv, corenfw_baryons_pred.csv).
(33) Fits with the SPARC errors alone, without the floor of 3% and 1 km/s: slope b and intrinsic scatter.
(30) Beam smearing and distance: an H I beam of fixed angular size covers more of the core in distant galaxies and
     in small cores, which would enlarge r_c and lower v/r_c. SPARC gives no beam sizes, so we test log(v/r_c) against
     the distance D (Parodi 2018, Table B1) and against the angular core radius r_c/D (Spearman rank correlations),
     and refit b without the galaxies with the smallest angular cores.
"""
import sys, csv, os
import numpy as np
from scipy.stats import spearmanr
sys.argv = [sys.argv[0], "0"]
import robustness as R

out = []
def rep(s): print(s); out.append(s)
G = 4.30091e-3                                         # pc (km/s)^2 / Msun
v, rc = R.A_("v"), R.A_("rc"); slv = R.A_("slv")       # slv: error of ln v
q = v/rc; Sig = v**2/(np.pi*G*rc*1e3)                  # km/s/kpc; Msun/pc^2
names = R.A_("name")
xc = R.lv - np.median(R.lv)

def slope(sel):
    p = R.ml_y(xc[sel], R.lrc[sel], R.sx_sys[sel], R.sy_sys[sel], R.cxy_fit[sel])
    e = R.boot(lambda *a: R.ml_y(*a)[1], xc[sel], R.lrc[sel], R.sx_sys[sel], R.sy_sys[sel], R.cxy_fit[sel], nb=300)
    return p[1], e

rep("(29) fits with a relative error of v above 0.3")
bad = slv > 0.3
rep("galaxies: " + ", ".join(f"{n} (v = {a:.0f} +- {a*s:.0f})" for n, a, s in zip(names[bad], v[bad], slv[bad])))
for lab, sel in (("all 79", np.ones_like(bad)), (f"without these {bad.sum()}", ~bad)):
    b, e = slope(sel)
    rep(f"{lab:22s}: median v/r_c = {np.median(q[sel]):.1f} km/s/kpc, median Sigma = {np.median(Sig[sel]):.0f} Msun/pc^2, "
        f"ML slope b = {b:.2f} +- {e:.2f} (N = {sel.sum()})")

rep("\n(30) distance and angular core size")
D = R.Dg                                               # Mpc, Parodi (2018) Table B1, same order as the fits
th = 206.265*rc/D                                      # arcsec (r_c in kpc, D in Mpc)
lq = np.log10(q)
for lab, x in (("distance D", np.log10(D)), ("angular core radius r_c/D", np.log10(th))):
    r_, p_ = spearmanr(x, lq)
    rep(f"log(v/r_c) against {lab}: Spearman r = {r_:+.2f} (p = {p_:.3f})")
rep(f"distance: median {np.median(D):.1f} Mpc (16-84% {np.percentile(D, 16):.1f}-{np.percentile(D, 84):.1f}); "
    f"angular core radius: median {np.median(th):.0f} arcsec (16-84% {np.percentile(th, 16):.0f}-{np.percentile(th, 84):.0f})")
near = D < np.median(D)
rep(f"median v/r_c: nearer half {np.median(q[near]):.1f}, farther half {np.median(q[~near]):.1f} km/s/kpc")
for cut in (15.0, 30.0):
    sel = th >= cut
    b, e = slope(sel)
    rep(f"without the {(~sel).sum()} galaxies with r_c/D < {cut:.0f} arcsec: median v/r_c = {np.median(q[sel]):.1f}, "
        f"ML slope b = {b:.2f} +- {e:.2f} (N = {sel.sum()})")
rep("\n(33) fits with the SPARC errors alone (no floor)")
F = [R.fit(g["R"], g["V"], g["e0"]) for g in R.GAL]
lv0 = np.log10([f[0] for f in F]); lr0 = np.log10([f[1] for f in F])
sx0 = np.minimum(np.sqrt((np.array([f[2] for f in F])/R.L10)**2 + R.eVi**2), 0.5)
sy0 = np.minimum(np.sqrt((np.array([f[3] for f in F])/R.L10)**2 + R.sD**2), 0.5)
cx0 = np.array([f[4] for f in F])*np.minimum(np.array([f[2] for f in F])/R.L10, 0.5)*np.minimum(np.array([f[3] for f in F])/R.L10, 0.5)
x0 = lv0 - np.median(lv0)
p0 = R.ml_y(x0, lr0, sx0, sy0, cx0)
e0 = R.boot(lambda *a: R.ml_y(*a)[1], x0, lr0, sx0, sy0, cx0, nb=300)
rep(f"ML slope b = {p0[1]:.2f} +- {e0:.2f}, intrinsic scatter {np.exp(p0[2]):.2f} dex; median v/r_c = "
    f"{np.median(10**(lv0 - lr0)):.1f} km/s/kpc (with the floor: b = 0.95 +- 0.19, 0.26 dex, 28.7)")
rep("\n(13) observed median v/r_c on the galaxies each halo model keeps")
for fn in ("sidm_baryons_pred.csv", "corenfw_baryons_pred.csv"):
    rows = list(csv.DictReader(open(fn)))
    obs = np.array([float(r["vrc_obs"]) for r in rows])
    for k in [k for k in rows[0] if k not in ("name", "v_obs", "vrc_obs", "Reff") and not k.endswith("_DM")]:
        p = np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows]); ok = np.isfinite(p)
        rep(f"{k:14s} N = {ok.sum()}: predicted median {np.median(p[ok]):.1f}, observed median on the same galaxies "
            f"{np.median(obs[ok]):.1f} (all 79: {np.median(obs):.1f})")
open("data_checks_out.txt", "w").write("\n".join(out) + "\n")
